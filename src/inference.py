"""LABGUARD AI — Reusable YOLO Inference & Annotation Utilities.

Loads trained weights (default: `models/best.pt`), runs image or video frame
inference, returns structured `Detection` objects for `src/compliance.py`, and
renders clean annotated RGB images.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.compliance import Detection

CLASS_COLORS: dict[str, tuple[int, int, int]] = {
    "person": (66, 135, 245),
    "head": (155, 89, 182),
    "face": (52, 152, 219),
    "hands": (243, 156, 18),
    "ear": (149, 165, 166),
    "foot": (127, 140, 141),
    "glasses": (46, 204, 113),
    "face-guard": (26, 188, 156),
    "face-mask": (22, 160, 133),
    "gloves": (39, 174, 96),
    "medical-suit": (0, 200, 150),
    "safety-suit": (0, 150, 136),
    "shoes": (52, 73, 94),
    "ear-mufs": (230, 126, 34),
    "helmet": (241, 196, 15),
    "safety-vest": (231, 76, 60),
    "tool": (192, 57, 43),
}

DEFAULT_WEIGHTS = Path("models/best.pt")


def load_model(weights_path: str | Path = DEFAULT_WEIGHTS):
    from ultralytics import YOLO

    wp = Path(weights_path)
    if not wp.exists():
        raise FileNotFoundError(
            f"Model weights not found at '{wp}'. Train the baseline first with `python src/train.py`."
        )
    return YOLO(str(wp))


def predict_image(
    model: Any,
    pil_image: Image.Image,
    conf: float = 0.25,
    iou: float = 0.45,
    imgsz: int = 416,
    allowed_classes: set[str] | None = None,
) -> tuple[list[Detection], dict[str, Any]]:
    rgb = pil_image.convert("RGB")
    results = model.predict(
        source=rgb,
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        device="cpu" if not _has_cuda() else 0,
        verbose=False,
    )
    r = results[0]
    names = r.names
    dets: list[Detection] = []
    if r.boxes is not None and len(r.boxes) > 0:
        xyxy_arr = r.boxes.xyxy.cpu().numpy()
        conf_arr = r.boxes.conf.cpu().numpy()
        cls_arr = r.boxes.cls.cpu().numpy().astype(int)
        for box, score, cid in zip(xyxy_arr, conf_arr, cls_arr):
            cname = str(names.get(int(cid), cid))
            if allowed_classes is not None and cname not in allowed_classes:
                continue
            dets.append(
                Detection(
                    class_id=int(cid),
                    class_name=cname,
                    confidence=float(score),
                    bbox_xyxy=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                )
            )
    meta = {
        "image_width": rgb.width,
        "image_height": rgb.height,
        "speed_ms": dict(r.speed) if hasattr(r, "speed") and r.speed else {},
        "total_detections": len(dets),
    }
    return dets, meta


def _has_cuda() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except ImportError:
        return False


def _load_font(size: int = 13) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for p in (
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\arial.ttf",
    ):
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                pass
    return ImageFont.load_default()


def draw_detections(
    pil_image: Image.Image,
    detections: list[Detection],
    show_confidence: bool = True,
) -> Image.Image:
    annotated = pil_image.convert("RGB").copy()
    draw = ImageDraw.Draw(annotated)
    thickness = max(2, int(round(min(annotated.size) / 260)))
    font = _load_font(max(12, int(round(min(annotated.size) / 48))))

    for d in detections:
        color = CLASS_COLORS.get(d.class_name, (255, 87, 34))
        x1, y1, x2, y2 = d.bbox_xyxy
        draw.rectangle([x1, y1, x2, y2], outline=color, width=thickness)
        label = f"{d.class_name} {d.confidence:.2f}" if show_confidence else d.class_name
        tb = draw.textbbox((0, 0), label, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        ty = max(0.0, y1 - th - 4)
        draw.rectangle([x1, ty, x1 + tw + 6, ty + th + 4], fill=color)
        draw.text((x1 + 3, ty + 2), label, fill=(255, 255, 255), font=font)
    return annotated


def annotate_video_file(
    model: Any,
    input_path: str | Path,
    output_path: str | Path,
    *,
    conf: float = 0.25,
    iou: float = 0.45,
    imgsz: int = 416,
    frame_stride: int = 3,
    max_frames: int = 300,
    allowed_classes: set[str] | None = None,
    progress_callback: Any = None,
) -> dict[str, Any]:
    """Runs frame-by-frame detection on an uploaded video and writes an MP4 summary."""
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    total_src_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
    out_fps = max(1.0, fps / max(1, frame_stride))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, out_fps, (w, h))

    frame_records: list[dict[str, Any]] = []
    class_totals: dict[str, int] = {}
    sample_annotated: list[Image.Image] = []
    src_idx = 0
    processed = 0

    try:
        while processed < max_frames:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            if src_idx % max(1, frame_stride) != 0:
                src_idx += 1
                continue
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            pil_in = Image.fromarray(frame_rgb)
            dets, _ = predict_image(
                model,
                pil_in,
                conf=conf,
                iou=iou,
                imgsz=imgsz,
                allowed_classes=allowed_classes,
            )
            pil_out = draw_detections(pil_in, dets)
            writer.write(cv2.cvtColor(np.array(pil_out), cv2.COLOR_RGB2BGR))

            counts: dict[str, int] = {}
            for d in dets:
                counts[d.class_name] = counts.get(d.class_name, 0) + 1
                class_totals[d.class_name] = class_totals.get(d.class_name, 0) + 1
            frame_records.append(
                {
                    "frame_index": src_idx,
                    "timestamp_sec": round(src_idx / fps, 2) if fps else 0.0,
                    "detections": len(dets),
                    "counts": counts,
                }
            )
            if len(sample_annotated) < 6 and (processed == 0 or processed % max(1, max_frames // 20) == 0):
                sample_annotated.append(pil_out)

            processed += 1
            src_idx += 1
            if progress_callback is not None:
                est = min(max_frames, max(1, total_src_frames // max(1, frame_stride))) if total_src_frames else max_frames
                progress_callback(min(1.0, processed / est))
    finally:
        cap.release()
        writer.release()

    return {
        "source_fps": round(fps, 2),
        "output_fps": round(out_fps, 2),
        "source_total_frames": total_src_frames,
        "processed_frames": processed,
        "resolution": f"{w}x{h}",
        "class_totals": dict(sorted(class_totals.items(), key=lambda kv: -kv[1])),
        "frame_records": frame_records,
        "sample_frames": sample_annotated,
    }
