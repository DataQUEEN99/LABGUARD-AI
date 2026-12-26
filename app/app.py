"""LABGUARD AI — Streamlit Application for Automated PPE Detection & Safety Monitoring.

Research prototype only — NOT a certified safety compliance system.
Never treats an undetected PPE item as definitive proof of a safety violation.
"""

from __future__ import annotations

import io
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.compliance import assess_ppe_concerns
from src.inference import annotate_video_file, draw_detections, load_model, predict_image

st.set_page_config(
    page_title="LABGUARD AI — PPE Detection & Lab Safety",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle polished styling
st.markdown(
    """
    <style>
    .disclaimer-box {
        background: #fff8e6;
        border-left: 5px solid #f59e0b;
        padding: 0.75rem 1rem;
        border-radius: 6px;
        margin-bottom: 1rem;
        color: #5c3b00;
        font-size: 0.92rem;
    }
    .hero-card {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 100%);
        color: #f8fafc;
        padding: 1.5rem 1.75rem;
        border-radius: 12px;
        margin-bottom: 1.25rem;
    }
    .hero-card h1 { color: #f8fafc; margin-bottom: 0.25rem; }
    .hero-card p { color: #cbd5e1; margin-bottom: 0; font-size: 1.02rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

WEIGHTS_PATH = PROJECT_ROOT / "models" / "best.pt"
TRAIN_META_PATH = PROJECT_ROOT / "models" / "training_metadata.json"
EVAL_SUMMARY_PATH = PROJECT_ROOT / "reports" / "evaluation" / "test_eval_summary.json"
EVAL_CSV_PATH = PROJECT_ROOT / "reports" / "evaluation" / "test_eval_per_class.csv"
CLASS_CSV_PATH = PROJECT_ROOT / "reports" / "class_distribution.csv"
CONV_REPORT_PATH = PROJECT_ROOT / "reports" / "conversion_report.json"

ALL_SH17_CLASSES = [
    "person", "ear", "ear-mufs", "face", "face-guard", "face-mask", "foot",
    "tool", "glasses", "gloves", "helmet", "hands", "head", "medical-suit",
    "shoes", "safety-suit", "safety-vest",
]

STATUS_BADGE = {
    "DETECTED": "🟢 **DETECTED**",
    "POTENTIAL_CONCERN": "🟠 **POTENTIAL CONCERN — REVIEW**",
    "UNOBSERVABLE_OCCLUDED": "⚪ **UNOBSERVABLE / OCCLUDED**",
    "OUT_OF_VIEW": "🔵 **OUT OF CAMERA VIEW**",
}


def render_disclaimer() -> None:
    st.markdown(
        """
        <div class="disclaimer-box">
        <strong>⚠️ Research Prototype Disclaimer:</strong> LABGUARD AI is an academic/engineering prototype
        and <strong>NOT a certified laboratory safety compliance system</strong>. An undetected object does
        <strong>NOT</strong> constitute definitive proof of a safety violation — PPE may be occluded, small,
        blurry, transparent, outside camera view, or missed due to SH17 class imbalance and domain shift.
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="Loading YOLOv8n weights...")
def get_model(path_str: str):
    return load_model(path_str)


def load_json_if_exists(path: Path) -> dict[str, Any] | None:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def image_to_png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def detections_to_df(dets: list[Any]) -> pd.DataFrame:
    rows = []
    for i, d in enumerate(dets, start=1):
        x1, y1, x2, y2 = d.bbox_xyxy
        rows.append(
            {
                "#": i,
                "class_id": d.class_id,
                "class_name": d.class_name,
                "confidence": round(d.confidence, 4),
                "x1": round(x1, 1),
                "y1": round(y1, 1),
                "x2": round(x2, 1),
                "y2": round(y2, 1),
                "width_px": round(d.width, 1),
                "height_px": round(d.height, 1),
            }
        )
    return pd.DataFrame(rows)


def sidebar_controls() -> tuple[str, float, float, int, dict[str, bool], list[str]]:
    st.sidebar.title("🛡️ LABGUARD AI")
    page = st.sidebar.radio(
        "Navigation",
        [
            "Home & Overview",
            "Image PPE Detection",
            "Video PPE Analysis",
            "Model & Evaluation",
            "Dataset & Limitations",
        ],
    )
    st.sidebar.markdown("---")
    st.sidebar.subheader("Inference Settings")
    conf = st.sidebar.slider("Confidence threshold", 0.05, 0.90, 0.25, 0.05)
    iou = st.sidebar.slider("NMS IoU threshold", 0.10, 0.90, 0.45, 0.05)
    imgsz = st.sidebar.selectbox("Inference size (px)", [320, 416, 640], index=0)
    selected_classes = st.sidebar.multiselect(
        "Class filter (empty = all 17)",
        options=ALL_SH17_CLASSES,
        default=[],
    )

    st.sidebar.markdown("---")
    st.sidebar.subheader("Lab Policy Checks")
    policy = {
        "require_eye_protection": st.sidebar.checkbox("Eye protection (glasses / face-guard)", value=True),
        "require_gloves": st.sidebar.checkbox("Hand protection (gloves)", value=True),
        "require_protective_coat": st.sidebar.checkbox("Protective coat / suit", value=True),
        "require_face_mask": st.sidebar.checkbox("Face mask / respirator", value=False),
        "require_closed_shoes": st.sidebar.checkbox("Closed footwear (shoes)", value=False),
    }
    return page, conf, iou, imgsz, policy, selected_classes


def page_home() -> None:
    st.markdown(
        """
        <div class="hero-card">
            <h1>🛡️ LABGUARD AI</h1>
            <p>Intelligent Computer Vision System for Automated PPE Detection and Laboratory Safety Monitoring</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    render_disclaimer()

    eval_data = load_json_if_exists(EVAL_SUMMARY_PATH)
    conv_data = load_json_if_exists(CONV_REPORT_PATH)
    train_meta = load_json_if_exists(TRAIN_META_PATH)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("SH17 Verified Images", f"{conv_data['totals']['images_copied']:,}" if conv_data else "8,099")
    c2.metric("YOLO Object Instances", f"{conv_data['totals']['instances_written']:,}" if conv_data else "75,993")
    c3.metric("Classes (Verified)", "17")
    if eval_data:
        c4.metric(
            f"Test mAP50 ({eval_data.get('split', 'test')})",
            f"{eval_data['overall']['map50']:.3f}",
        )
    else:
        c4.metric("Model Weights", "Ready" if WEIGHTS_PATH.exists() else "Not trained yet")

    st.markdown("### System Architecture & Safety Logic")
    left, right = st.columns(2)
    with left:
        st.markdown(
            """
            1. **Verified Data Pipeline:** Source COCO JSONs under `data/raw/SH17/` (read-only) converted to normalized YOLO format in `data/processed/sh17_yolo/` using the **visually confirmed** lexicographic class-ID correction.
            2. **Object Detection Backbone:** Pretrained lightweight **YOLOv8n** (`models/best.pt`), trained strictly on `train`, model-selected on `valid`, and evaluated on untouched `test`.
            3. **Occlusion-Aware Spatial Reasoning:** Matches detected PPE items (`glasses`, `face-guard`, `face-mask`, `gloves`, `medical-suit`, `safety-suit`, `shoes`) to `person`/`face`/`hands`/`foot` anchors before flagging **potential concerns**.
            """
        )
    with right:
        st.markdown(
            """
            **Distinguishing Detection vs. Compliance:**
            - 🟢 **DETECTED** — matching PPE bounding box localized on the person.
            - 🟠 **POTENTIAL CONCERN** — anchor body part is visible (e.g., face or bare hands), no matching PPE detected; **requires human review**.
            - ⚪ **UNOBSERVABLE / OCCLUDED** — anchor body part is hidden behind benchtops, equipment, or turned away.
            - 🔵 **OUT OF CAMERA VIEW** — person box touches the frame boundary so missing items cannot be judged.
            """
        )

    if train_meta:
        st.info(
            f"Active baseline checkpoint: `{train_meta.get('base_weights')}` | "
            f"device=`{train_meta.get('device')}` | epochs=`{train_meta.get('epochs')}` | "
            f"imgsz=`{train_meta.get('imgsz')}` | subset_mode=`{train_meta.get('subset_mode')}`"
        )
    elif not WEIGHTS_PATH.exists():
        st.warning("No trained weights found at `models/best.pt`. Run `python src/train.py` first.")


def page_image(conf: float, iou: float, imgsz: int, policy: dict[str, bool], selected_classes: list[str]) -> None:
    st.header("📷 Image Upload & PPE Detection")
    render_disclaimer()

    if not WEIGHTS_PATH.exists():
        st.error("Model weights `models/best.pt` not found. Please run `python src/train.py` first.")
        return

    uploaded = st.file_uploader("Upload a laboratory or workplace image", type=["jpg", "jpeg", "png", "webp", "bmp"])
    sample_option = st.checkbox("Or test on a held-out SH17 test sample image", value=uploaded is None)

    pil_img: Image.Image | None = None
    source_name = "sample.jpg"
    if uploaded is not None:
        pil_img = Image.open(uploaded).convert("RGB")
        source_name = Path(uploaded.name).stem
    elif sample_option:
        test_dir = PROJECT_ROOT / "data" / "processed" / "sh17_yolo" / "test" / "images"
        candidates = sorted(test_dir.glob("*.jpg")) if test_dir.exists() else []
        if candidates:
            pick = st.selectbox("Select test image", options=candidates[:40], format_func=lambda p: p.name)
            pil_img = Image.open(pick).convert("RGB")
            source_name = pick.stem
        else:
            st.warning("No sample test images found in `data/processed/sh17_yolo/test/images/`.")

    if pil_img is None:
        return

    model = get_model(str(WEIGHTS_PATH))
    allowed = set(selected_classes) if selected_classes else None
    with st.spinner("Running inference..."):
        dets, meta = predict_image(model, pil_img, conf=conf, iou=iou, imgsz=imgsz, allowed_classes=allowed)
        annotated = draw_detections(pil_img, dets, show_confidence=True)
        assessment = assess_ppe_concerns(dets, pil_img.width, pil_img.height, **policy)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Original Image")
        st.image(pil_img, width="stretch")
    with col2:
        st.subheader("Annotated Detections")
        st.image(annotated, width="stretch")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Detections", len(dets))
    m2.metric("Persons Detected", assessment["person_count"])
    m3.metric("Persons w/ Potential Concerns", assessment["persons_with_potential_concerns"])
    inf_ms = meta["speed_ms"].get("inference", 0.0)
    m4.metric("Inference Time", f"{inf_ms:.1f} ms")

    for gw in assessment["global_warnings"]:
        st.warning(gw)

    st.subheader("Potential PPE Concern Assessment (Per Person)")
    for pa in assessment["assessments"]:
        title = (
            f"Person #{pa.person_index} (conf {pa.person_confidence:.0%}) — "
            f"{'Potential concern — review recommended' if pa.has_potential_concern else 'No flagged concern on visible checks'}"
        )
        with st.expander(title, expanded=True):
            for w in pa.warnings:
                st.warning(f"Visibility note: {w}")
            for chk in pa.checks:
                st.markdown(f"- {STATUS_BADGE.get(chk.status, chk.status)} **{chk.item}:** {chk.message}")

    st.subheader("Detection Table & Summary")
    df = detections_to_df(dets)
    if not df.empty:
        left, right = st.columns([2, 1])
        with left:
            st.dataframe(df, width="stretch", hide_index=True)
        with right:
            counts = Counter(d.class_name for d in dets)
            cdf = pd.DataFrame(counts.most_common(), columns=["class_name", "count"]).set_index("class_name")
            st.bar_chart(cdf)
    else:
        st.info("No objects detected above the selected confidence threshold.")

    st.subheader("Download Results")
    report_payload = {
        "source_image": source_name,
        "image_size": f"{pil_img.width}x{pil_img.height}",
        "settings": {"conf": conf, "iou": iou, "imgsz": imgsz, "class_filter": selected_classes or "ALL"},
        "detections": df.to_dict(orient="records"),
        "person_assessments": [
            {
                "person_index": pa.person_index,
                "person_confidence": round(pa.person_confidence, 4),
                "has_potential_concern": pa.has_potential_concern,
                "warnings": pa.warnings,
                "checks": [chk.__dict__ for chk in pa.checks],
            }
            for pa in assessment["assessments"]
        ],
        "disclaimer": assessment["disclaimer"],
    }
    d1, d2, d3 = st.columns(3)
    d1.download_button(
        "⬇️ Download Annotated PNG",
        data=image_to_png_bytes(annotated),
        file_name=f"labguard_{source_name}_annotated.png",
        mime="image/png",
    )
    d2.download_button(
        "⬇️ Download JSON Report",
        data=json.dumps(report_payload, indent=2),
        file_name=f"labguard_{source_name}_report.json",
        mime="application/json",
    )
    d3.download_button(
        "⬇️ Download CSV Detections",
        data=df.to_csv(index=False) if not df.empty else "class_id,class_name,confidence\n",
        file_name=f"labguard_{source_name}_detections.csv",
        mime="text/csv",
    )


def page_video(conf: float, iou: float, imgsz: int, selected_classes: list[str]) -> None:
    st.header("🎬 Video Upload & Frame-by-Frame Detection")
    render_disclaimer()

    if not WEIGHTS_PATH.exists():
        st.error("Model weights `models/best.pt` not found. Please run `python src/train.py` first.")
        return

    uploaded_vid = st.file_uploader("Upload a short MP4 / AVI / MOV video", type=["mp4", "avi", "mov", "mkv"])
    c1, c2 = st.columns(2)
    stride = c1.slider("Process every Nth frame", 1, 15, 5)
    max_frames = c2.slider("Maximum processed frames", 10, 300, 60, 10)

    if uploaded_vid is None:
        st.info("Upload a video clip to run frame-by-frame PPE detection. Higher frame stride runs faster on CPU.")
        return

    if st.button("▶️ Run Video Detection", type="primary"):
        model = get_model(str(WEIGHTS_PATH))
        allowed = set(selected_classes) if selected_classes else None
        suffix = Path(uploaded_vid.name).suffix or ".mp4"
        with tempfile.TemporaryDirectory() as tmpdir:
            in_path = Path(tmpdir) / f"input{suffix}"
            out_path = Path(tmpdir) / "annotated.mp4"
            in_path.write_bytes(uploaded_vid.getvalue())

            prog = st.progress(0.0, text="Processing video frames...")
            summary = annotate_video_file(
                model,
                in_path,
                out_path,
                conf=conf,
                iou=iou,
                imgsz=imgsz,
                frame_stride=stride,
                max_frames=max_frames,
                allowed_classes=allowed,
                progress_callback=lambda p: prog.progress(p, text=f"Processing frames ({int(p*100)}%)..."),
            )
            prog.empty()
            out_bytes = out_path.read_bytes() if out_path.exists() else b""

        st.success(f"Processed {summary['processed_frames']} frames ({summary['resolution']} @ {summary['source_fps']} src fps).")
        st.subheader("Sample Annotated Frames")
        if summary["sample_frames"]:
            cols = st.columns(min(3, len(summary["sample_frames"])))
            for idx, frm in enumerate(summary["sample_frames"]):
                cols[idx % len(cols)].image(frm, width="stretch")

        st.subheader("Detections Over Time")
        fr_df = pd.DataFrame(
            [
                {"timestamp_sec": r["timestamp_sec"], "detections": r["detections"]}
                for r in summary["frame_records"]
            ]
        )
        if not fr_df.empty:
            st.line_chart(fr_df.set_index("timestamp_sec"))
        if summary["class_totals"]:
            st.bar_chart(pd.DataFrame(list(summary["class_totals"].items()), columns=["class_name", "total"]).set_index("class_name"))

        d1, d2 = st.columns(2)
        if out_bytes:
            d1.download_button(
                "⬇️ Download Annotated Video (MP4)",
                data=out_bytes,
                file_name=f"labguard_{Path(uploaded_vid.name).stem}_annotated.mp4",
                mime="video/mp4",
            )
        json_out = {k: v for k, v in summary.items() if k != "sample_frames"}
        d2.download_button(
            "⬇️ Download Video Report (JSON)",
            data=json.dumps(json_out, indent=2),
            file_name=f"labguard_{Path(uploaded_vid.name).stem}_report.json",
            mime="application/json",
        )


def page_model_eval() -> None:
    st.header("📊 Model Information & Held-Out Test Evaluation")
    render_disclaimer()

    train_meta = load_json_if_exists(TRAIN_META_PATH)
    eval_data = load_json_if_exists(EVAL_SUMMARY_PATH)

    if train_meta:
        st.subheader("Training Configuration")
        st.json(train_meta)
    else:
        st.warning("No training metadata found at `models/training_metadata.json`.")

    if eval_data:
        st.subheader(f"Held-Out Evaluation Metrics (`{eval_data.get('split', 'test')}` split)")
        ov = eval_data["overall"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Precision", f"{ov['precision']:.4f}")
        c2.metric("Recall", f"{ov['recall']:.4f}")
        c3.metric("mAP@50", f"{ov['map50']:.4f}")
        c4.metric("mAP@50-95", f"{ov['map50_95']:.4f}")

        if EVAL_CSV_PATH.exists():
            st.subheader("Per-Class Performance")
            pdf = pd.read_csv(EVAL_CSV_PATH)
            st.dataframe(pdf, width="stretch", hide_index=True)

        eval_dir = Path(eval_data.get("save_dir", ""))
        if eval_dir.exists():
            st.subheader("Evaluation Plots")
            for stem in ["confusion_matrix", "confusion_matrix_normalized", "BoxPR_curve", "BoxF1_curve", "BoxP_curve", "BoxR_curve"]:
                for ext in (".png", ".svg"):
                    pp = eval_dir / f"{stem}{ext}"
                    if pp.exists():
                        st.image(str(pp), caption=pp.name, width="stretch")
                        break
    else:
        st.info("Held-out test evaluation summary not generated yet. Run `python src/evaluate.py`.")


def page_dataset() -> None:
    st.header("📁 Dataset Verification & Known Limitations")
    render_disclaimer()

    conv = load_json_if_exists(CONV_REPORT_PATH)
    if conv:
        st.subheader("COCO → YOLO Conversion Verification")
        t = conv["totals"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Images Copied", f"{t['images_copied']:,}")
        c2.metric("Labels Written", f"{t['labels_written']:,}")
        c3.metric("Instances Written", f"{t['instances_written']:,}")
        c4.metric("Invalid / Mismatches", f"{t['invalid_boxes']} / {t['image_label_mismatches']}")

    if CLASS_CSV_PATH.exists():
        st.subheader("Verified SH17 Class Distribution & Mapping")
        cdf = pd.read_csv(CLASS_CSV_PATH)
        st.dataframe(cdf, width="stretch", hide_index=True)

    st.subheader("Key Limitations to Keep in Mind")
    st.markdown(
        """
        - **Class-ID correction applied:** Roboflow's HF export sorted `sh17.yaml` IDs lexicographically as strings. All 17 mappings were **visually confirmed** in `reports/visual_checks/`.
        - **Severe class imbalance:** Body-part anchors (`hands`, `person`, `head`, `face`, `ear`) make up `76.74%` of all instances, while lab-critical `face-guard` (`134`) and `medical-suit` (`157`) are each `<0.25%`.
        - **Small objects:** `52.34%` (`39,774`) of bounding boxes occupy `<1%` of the image area, making them hard to detect at low resolution.
        - **Pre-stretched `640×640` images:** Source Pexels images were stretched to `640×640` by Roboflow, distorting aspect ratios slightly.
        - **Domain gap:** SH17 is primarily industrial/construction photography rather than overhead CCTV lab scenes.
        - **License:** Upstream SH17 is released under **CC BY-NC-SA 4.0** + Pexels terms (stricter than Roboflow's `CC BY 4.0` notice).
        """
    )


def main() -> None:
    page, conf, iou, imgsz, policy, selected_classes = sidebar_controls()
    if page == "Home & Overview":
        page_home()
    elif page == "Image PPE Detection":
        page_image(conf, iou, imgsz, policy, selected_classes)
    elif page == "Video PPE Analysis":
        page_video(conf, iou, imgsz, selected_classes)
    elif page == "Model & Evaluation":
        page_model_eval()
    else:
        page_dataset()


if __name__ == "__main__":
    main()
