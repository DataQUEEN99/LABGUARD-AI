"""LABGUARD AI — Automated Validation & Application Test Suite."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest
from PIL import Image

from src.compliance import Detection, assess_ppe_concerns
from src.convert_coco_to_yolo import (
    CANONICAL_NAMES,
    ROBOFLOW_NAME_TO_CANONICAL_ID,
    coco_bbox_to_yolo,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
YOLO_DIR = PROJECT_ROOT / "data" / "processed" / "sh17_yolo"
CONV_REPORT = PROJECT_ROOT / "reports" / "conversion_report.json"
WEIGHTS_PATH = PROJECT_ROOT / "models" / "best.pt"


def test_verified_class_mapping_is_bijection() -> None:
    assert len(ROBOFLOW_NAME_TO_CANONICAL_ID) == 17
    assert set(ROBOFLOW_NAME_TO_CANONICAL_ID.values()) == set(range(17))
    # Spot-check confirmed critical mappings
    assert CANONICAL_NAMES[ROBOFLOW_NAME_TO_CANONICAL_ID["0"]] == "person"
    assert CANONICAL_NAMES[ROBOFLOW_NAME_TO_CANONICAL_ID["2"]] == "helmet"
    assert CANONICAL_NAMES[ROBOFLOW_NAME_TO_CANONICAL_ID["3"]] == "hands"
    assert CANONICAL_NAMES[ROBOFLOW_NAME_TO_CANONICAL_ID["5"]] == "medical-suit"
    assert CANONICAL_NAMES[ROBOFLOW_NAME_TO_CANONICAL_ID["6"]] == "shoes"
    assert CANONICAL_NAMES[ROBOFLOW_NAME_TO_CANONICAL_ID["11"]] == "face-guard"
    assert CANONICAL_NAMES[ROBOFLOW_NAME_TO_CANONICAL_ID["14"]] == "tool"


def test_coco_bbox_to_yolo_normalization() -> None:
    xc, yc, w, h = coco_bbox_to_yolo([100.0, 200.0, 120.0, 80.0], 640.0, 640.0)
    assert abs(xc - 160.0 / 640.0) < 1e-9
    assert abs(yc - 240.0 / 640.0) < 1e-9
    assert abs(w - 120.0 / 640.0) < 1e-9
    assert abs(h - 80.0 / 640.0) < 1e-9


def test_processed_dataset_structure_and_report() -> None:
    assert (YOLO_DIR / "data.yaml").exists()
    assert CONV_REPORT.exists()
    rep = json.loads(CONV_REPORT.read_text(encoding="utf-8"))
    assert rep["totals"]["images_copied"] == 8099
    assert rep["totals"]["labels_written"] == 8099
    assert rep["totals"]["instances_written"] == 75993
    assert rep["totals"]["invalid_boxes"] == 0
    assert rep["totals"]["image_label_mismatches"] == 0


def test_yolo_labels_valid_on_sample_per_split() -> None:
    for split in ("train", "valid", "test"):
        img_dir = YOLO_DIR / split / "images"
        lbl_dir = YOLO_DIR / split / "labels"
        imgs = sorted(img_dir.glob("*.jpg"))
        lbls = sorted(lbl_dir.glob("*.txt"))
        assert len(imgs) == len(lbls) > 0
        assert {p.stem for p in imgs} == {p.stem for p in lbls}
        for lp in lbls[:100]:
            for ln in lp.read_text(encoding="utf-8").splitlines():
                parts = ln.strip().split()
                assert len(parts) == 5
                cid = int(parts[0])
                xc, yc, w, h = map(float, parts[1:])
                assert 0 <= cid <= 16
                assert 0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0
                assert 0.0 < w <= 1.0 and 0.0 < h <= 1.0


def test_compliance_engine_occlusion_and_detection() -> None:
    # Person with face & glasses, hands occluded (no hands box), touches bottom border
    dets = [
        Detection(0, "person", 0.92, (100, 50, 300, 639)),
        Detection(3, "face", 0.88, (160, 70, 230, 150)),
        Detection(8, "glasses", 0.80, (165, 95, 225, 120)),
    ]
    res = assess_ppe_concerns(
        dets,
        640,
        640,
        require_eye_protection=True,
        require_gloves=True,
        require_protective_coat=True,
        require_closed_shoes=True,
    )
    assert res["person_count"] == 1
    checks = {c.item: c.status for c in res["assessments"][0].checks}
    assert checks["Eye Protection (glasses / face-guard)"] == "DETECTED"
    assert checks["Hand Protection (gloves)"] in {"UNOBSERVABLE_OCCLUDED", "OUT_OF_VIEW"}
    assert checks["Closed Footwear (shoes)"] == "OUT_OF_VIEW"


def test_compliance_engine_no_person_warning() -> None:
    dets = [Detection(9, "gloves", 0.70, (10, 10, 80, 80))]
    res = assess_ppe_concerns(dets, 640, 640)
    assert res["person_count"] == 0
    assert len(res["global_warnings"]) >= 1


def test_streamlit_app_parses_cleanly() -> None:
    app_path = PROJECT_ROOT / "app" / "app.py"
    src = app_path.read_text(encoding="utf-8")
    ast.parse(src, filename=str(app_path))


def test_model_inference_smoke() -> None:
    if not WEIGHTS_PATH.exists():
        pytest.skip("models/best.pt not trained yet")
    from src.inference import draw_detections, load_model, predict_image

    test_img_path = next((YOLO_DIR / "test" / "images").glob("*.jpg"))
    pil_img = Image.open(test_img_path).convert("RGB")
    model = load_model(WEIGHTS_PATH)
    dets, meta = predict_image(model, pil_img, conf=0.25, imgsz=320)
    out = draw_detections(pil_img, dets)
    assert out.size == pil_img.size
    assert meta["image_width"] == 640 and meta["image_height"] == 640
