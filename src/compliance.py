"""LABGUARD AI — Occlusion-Aware PPE Association & Concern Evaluation Engine.

CRITICAL DESIGN PRINCIPLE:
    Absence of a detected PPE bounding box is NEVER definitive proof of a safety
    violation. Objects may be occluded (by benches, glassware, fume-hood sashes,
    other people), blurry, too small, outside the camera frame, or missed by the
    detector. This module produces conservative *potential PPE concern* indicators
    along with explicit visibility/occlusion warnings.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Detection:
    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]  # (x1, y1, x2, y2) pixels

    @property
    def width(self) -> float:
        return max(0.0, self.bbox_xyxy[2] - self.bbox_xyxy[0])

    @property
    def height(self) -> float:
        return max(0.0, self.bbox_xyxy[3] - self.bbox_xyxy[1])

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox_xyxy
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


@dataclass
class PPECheckItem:
    item: str
    status: str  # "DETECTED" | "POTENTIAL_CONCERN" | "UNOBSERVABLE_OCCLUDED" | "OUT_OF_VIEW"
    message: str
    matched_confidence: float | None = None


@dataclass
class PersonAssessment:
    person_index: int
    person_bbox: tuple[float, float, float, float]
    person_confidence: float
    checks: list[PPECheckItem] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def has_potential_concern(self) -> bool:
        return any(c.status == "POTENTIAL_CONCERN" for c in self.checks)


def intersection_area(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def containment_ratio(inner: Detection, outer: Detection) -> float:
    """Fraction of `inner` box area lying inside `outer` box."""
    if inner.area <= 0.0:
        return 0.0
    return intersection_area(inner.bbox_xyxy, outer.bbox_xyxy) / inner.area


def center_inside(inner: Detection, outer: Detection) -> bool:
    cx, cy = inner.center
    x1, y1, x2, y2 = outer.bbox_xyxy
    return x1 <= cx <= x2 and y1 <= cy <= y2


def touches_frame_edge(bbox: tuple[float, float, float, float], img_w: int, img_h: int, margin_px: float = 6.0) -> bool:
    x1, y1, x2, y2 = bbox
    return x1 <= margin_px or y1 <= margin_px or x2 >= img_w - margin_px or y2 >= img_h - margin_px


def _match_items_to_region(
    candidates: list[Detection],
    region: Detection,
    min_containment: float = 0.25,
) -> list[Detection]:
    return [
        c
        for c in candidates
        if center_inside(c, region) or containment_ratio(c, region) >= min_containment
    ]


def assess_ppe_concerns(
    detections: list[Detection],
    img_w: int,
    img_h: int,
    *,
    require_eye_protection: bool = True,
    require_gloves: bool = True,
    require_face_mask: bool = False,
    require_protective_coat: bool = True,
    require_closed_shoes: bool = False,
) -> dict[str, Any]:
    """Evaluates potential PPE concerns per detected person with visibility safeguards."""
    by_cls: dict[str, list[Detection]] = {}
    for d in detections:
        by_cls.setdefault(d.class_name, []).append(d)

    persons = sorted(by_cls.get("person", []), key=lambda d: -d.confidence)
    faces = by_cls.get("face", [])
    heads = by_cls.get("head", [])
    hands = by_cls.get("hands", [])
    feet = by_cls.get("foot", [])
    glasses = by_cls.get("glasses", [])
    face_guards = by_cls.get("face-guard", [])
    face_masks = by_cls.get("face-mask", [])
    gloves = by_cls.get("gloves", [])
    med_suits = by_cls.get("medical-suit", [])
    safety_suits = by_cls.get("safety-suit", [])
    shoes = by_cls.get("shoes", [])

    global_warnings: list[str] = []
    if not persons:
        if detections:
            global_warnings.append(
                "No 'person' box was detected, though other PPE/body-part objects were found. "
                "Per-person association is skipped; inspect detections directly."
            )
        else:
            global_warnings.append(
                "No persons or PPE items were detected at the current confidence threshold."
            )

    assessments: list[PersonAssessment] = []
    for idx, person in enumerate(persons, start=1):
        pa = PersonAssessment(
            person_index=idx,
            person_bbox=person.bbox_xyxy,
            person_confidence=person.confidence,
        )
        p_edge = touches_frame_edge(person.bbox_xyxy, img_w, img_h)
        if p_edge:
            pa.warnings.append(
                "Person box touches the image border — body parts or PPE may be cropped out of frame."
            )
        if person.area < 0.02 * (img_w * img_h):
            pa.warnings.append(
                "Person occupies <2% of the image area — small PPE (glasses, mask, gloves) may be missed due to resolution."
            )

        p_faces = _match_items_to_region(faces, person)
        p_heads = _match_items_to_region(heads, person)
        p_hands = _match_items_to_region(hands, person)
        p_feet = _match_items_to_region(feet, person)

        p_eye_ppe = _match_items_to_region(glasses + face_guards, person)
        p_masks = _match_items_to_region(face_masks, person)
        p_gloves = _match_items_to_region(gloves, person)
        p_coats = _match_items_to_region(med_suits + safety_suits, person)
        p_shoes = _match_items_to_region(shoes, person)

        # 1. Eye / face protection
        if require_eye_protection:
            if p_eye_ppe:
                best = max(p_eye_ppe, key=lambda d: d.confidence)
                pa.checks.append(
                    PPECheckItem(
                        item="Eye Protection (glasses / face-guard)",
                        status="DETECTED",
                        message=f"Detected `{best.class_name}` ({best.confidence:.0%}). Note: model cannot distinguish prescription glasses from rated safety goggles.",
                        matched_confidence=best.confidence,
                    )
                )
            elif p_faces:
                pa.checks.append(
                    PPECheckItem(
                        item="Eye Protection (glasses / face-guard)",
                        status="POTENTIAL_CONCERN",
                        message="Face is visible, but no glasses/face-guard was detected. Manual review recommended (transparent/small eyewear may be missed).",
                    )
                )
            else:
                pa.checks.append(
                    PPECheckItem(
                        item="Eye Protection (glasses / face-guard)",
                        status="OUT_OF_VIEW" if p_edge else "UNOBSERVABLE_OCCLUDED",
                        message="Face is not clearly visible (turned away, occluded, or cropped). Cannot evaluate eye protection.",
                    )
                )

        # 2. Respiratory / mask
        if require_face_mask:
            if p_masks or _match_items_to_region(face_guards, person):
                best = max(p_masks + _match_items_to_region(face_guards, person), key=lambda d: d.confidence)
                pa.checks.append(
                    PPECheckItem(
                        item="Face Mask / Respirator",
                        status="DETECTED",
                        message=f"Detected `{best.class_name}` ({best.confidence:.0%}).",
                        matched_confidence=best.confidence,
                    )
                )
            elif p_faces:
                pa.checks.append(
                    PPECheckItem(
                        item="Face Mask / Respirator",
                        status="POTENTIAL_CONCERN",
                        message="Face is visible, but no face-mask was detected. Verify manually.",
                    )
                )
            else:
                pa.checks.append(
                    PPECheckItem(
                        item="Face Mask / Respirator",
                        status="OUT_OF_VIEW" if p_edge else "UNOBSERVABLE_OCCLUDED",
                        message="Face is occluded or outside camera view. Cannot evaluate mask usage.",
                    )
                )

        # 3. Hand protection
        if require_gloves:
            if p_gloves:
                best = max(p_gloves, key=lambda d: d.confidence)
                pa.checks.append(
                    PPECheckItem(
                        item="Hand Protection (gloves)",
                        status="DETECTED",
                        message=f"Detected `{best.class_name}` ({best.confidence:.0%}).",
                        matched_confidence=best.confidence,
                    )
                )
            elif p_hands:
                pa.checks.append(
                    PPECheckItem(
                        item="Hand Protection (gloves)",
                        status="POTENTIAL_CONCERN",
                        message="Bare hand region detected without matching gloves. Verify visually (transparent/skin-tone gloves may be missed).",
                    )
                )
            else:
                pa.checks.append(
                    PPECheckItem(
                        item="Hand Protection (gloves)",
                        status="OUT_OF_VIEW" if p_edge else "UNOBSERVABLE_OCCLUDED",
                        message="Hands are occluded (e.g., behind bench/equipment) or outside view. Cannot evaluate gloves.",
                    )
                )

        # 4. Protective coat / suit
        if require_protective_coat:
            if p_coats:
                best = max(p_coats, key=lambda d: d.confidence)
                pa.checks.append(
                    PPECheckItem(
                        item="Protective Coat / Suit (medical-suit / safety-suit)",
                        status="DETECTED",
                        message=f"Detected `{best.class_name}` ({best.confidence:.0%}).",
                        matched_confidence=best.confidence,
                    )
                )
            elif person.bbox_xyxy[3] >= img_h - 6.0 and not p_heads:
                pa.checks.append(
                    PPECheckItem(
                        item="Protective Coat / Suit (medical-suit / safety-suit)",
                        status="OUT_OF_VIEW",
                        message="Torso is partially cropped/obscured. Cannot reliably assess protective suit.",
                    )
                )
            else:
                pa.checks.append(
                    PPECheckItem(
                        item="Protective Coat / Suit (medical-suit / safety-suit)",
                        status="POTENTIAL_CONCERN",
                        message="No `medical-suit`/`safety-suit` detected. Note: SH17 contains very few labeled examples (`157`/`240`), so false negatives are expected.",
                    )
                )

        # 5. Closed footwear
        if require_closed_shoes:
            if p_shoes:
                best = max(p_shoes, key=lambda d: d.confidence)
                pa.checks.append(
                    PPECheckItem(
                        item="Closed Footwear (shoes)",
                        status="DETECTED",
                        message=f"Detected `{best.class_name}` ({best.confidence:.0%}).",
                        matched_confidence=best.confidence,
                    )
                )
            elif p_feet:
                pa.checks.append(
                    PPECheckItem(
                        item="Closed Footwear (shoes)",
                        status="POTENTIAL_CONCERN",
                        message="Exposed `foot` detected without `shoes`. Verify footwear manually.",
                    )
                )
            else:
                pa.checks.append(
                    PPECheckItem(
                        item="Closed Footwear (shoes)",
                        status="OUT_OF_VIEW" if person.bbox_xyxy[3] >= img_h - 8.0 else "UNOBSERVABLE_OCCLUDED",
                        message="Lower body/feet are outside the camera view or occluded behind a bench.",
                    )
                )

        assessments.append(pa)

    return {
        "person_count": len(persons),
        "persons_with_potential_concerns": sum(1 for a in assessments if a.has_potential_concern),
        "assessments": assessments,
        "global_warnings": global_warnings,
        "disclaimer": (
            "Prototype decision-support indicator only — NOT a certified safety compliance system. "
            "Undetected PPE does NOT prove a safety violation due to occlusion, camera angle, "
            "resolution limits, and SH17 class imbalance."
        ),
    }
