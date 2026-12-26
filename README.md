# 🛡️ LABGUARD AI

**Intelligent Computer Vision System for Automated PPE Detection and Laboratory Safety Monitoring**

> **⚠️ Prototype Disclaimer:** LABGUARD AI is a research and engineering prototype — **NOT** a certified safety compliance system. Undetected PPE does **not** prove a safety violation (items may be occluded, small, blurry, out of view, or missed due to class imbalance and domain shift).

---

## Project Structure

```text
LABGUARD_AI/
├── app/
│   └── app.py                  # Streamlit web application (5 views)
├── data/
│   ├── raw/                    # Untouched source data (SH17 HF COCO + SH17 GitHub repo)
│   ├── processed/
│   │   ├── sh17_yolo/          # Verified 17-class YOLO dataset (8,099 imgs, 75,993 inst)
│   │   └── sh17_lab_subset.yaml# Separate 9-class lab-safety subset config
│   └── external/               # Reserved for laboratory-domain images
├── models/
│   ├── best.pt                 # Trained YOLOv8n baseline weights (6.47 MB)
│   ├── last.pt
│   └── training_metadata.json
├── notebooks/                  # Reserved for Colab/Kaggle GPU training notebooks
├── reports/
│   ├── dataset_audit.md        # Verified on-disk SH17 COCO audit
│   ├── class_distribution.csv  # 17 visually confirmed class mappings & split counts
│   ├── dataset_file_inventory.csv
│   ├── visual_verification.md  # Full pixel-decode + contact-sheet findings
│   ├── visual_checks/          # Annotated split samples & per-class verification sheets
│   ├── conversion_report.json  # COCO -> YOLO conversion & validation stats
│   ├── DATASET_DOCS.md
│   ├── MODEL_EVALUATION.md     # Held-out test evaluation & limitations
│   ├── training/               # Ultralytics training curves & logs
│   └── evaluation/             # Held-out test metrics, CSV & SVG plots
├── src/
│   ├── dataset_audit.py        # Read-only dataset discovery & audit script
│   ├── visual_check.py         # Full Pillow pixel-decode & class contact-sheet script
│   ├── convert_coco_to_yolo.py # Reproducible COCO -> YOLO converter (verified ID fix)
│   ├── compliance.py           # Occlusion-aware PPE spatial association engine
│   ├── inference.py            # Reusable image/video YOLO inference & annotation
│   ├── train.py                # Reproducible YOLOv8n training script
│   └── evaluate.py             # Held-out evaluation script
├── tests/
│   └── test_labguard.py        # Automated dataset, compliance, app & inference tests
├── requirements.txt
└── .gitignore
```

---

## Verified Dataset Summary (`SH17`)

- **Source:** `fathansanum/SH-17-Dataset` (`data/raw/SH17/`, read-only) + upstream reference repo `SH17dataset-master` (read-only).
- **Pixel decode:** **`8,099 / 8,099` OK**, `0` corrupted, `0` SHA-256 duplicates, `0` cross-split leakage (`RGB`, `640×640`).
- **Converted YOLO dataset:** `5,670` train / `1,619` valid / `810` test = **`8,099` images, `8,099` labels, `75,993` instances, `0` invalid boxes, `0` mismatches**.
- **Critical fix applied:** Roboflow's HF export sorted `sh17.yaml` IDs lexicographically as strings (`"0","1","10",...,"16","2",...,"9"`). All **17/17 mappings** were empirically verified via visual contact sheets in `reports/visual_checks/` and applied cleanly during COCO → YOLO conversion in `data/processed/sh17_yolo/`.

See [`reports/DATASET_DOCS.md`](reports/DATASET_DOCS.md) and [`reports/dataset_audit.md`](reports/dataset_audit.md).

---

## Baseline Model Results (Untouched `test` Split: `810` imgs / `7,752` inst)

Trained on **CPU-only** hardware (AMD Ryzen 3 5300U, 7.33 GB RAM) as an initial baseline (`yolov8n.pt`, `6` epochs, `imgsz=320`, `batch=8`, stratified `500` train / `200` val subset prioritizing rare PPE classes):

| Precision | Recall | mAP@50 | mAP@50-95 | CPU Inference |
|---:|---:|---:|---:|---:|
| `0.3711` | `0.2161` | `0.2155` | `0.1219` | `38.4 ms/img` |

Top anchor classes: `person` (`0.761`), `head` (`0.688`), `face` (`0.631`), `hands` (`0.469`). Full per-class breakdown, limitations, and GPU full-dataset training commands are in [`reports/MODEL_EVALUATION.md`](reports/MODEL_EVALUATION.md).

---

## Model Weights

Trained checkpoints (`models/best.pt`, `models/last.pt`, and base `yolov8n.pt`) are excluded from Git by default via `.gitignore` (even though `models/best.pt` is only `6.17 MB`, well under GitHub's 50 MB warning / 100 MB limit).

To obtain or regenerate the weights after cloning:
- **Base pretrained weights (`yolov8n.pt`):** Downloaded automatically by Ultralytics on first run of `src/train.py`.
- **Reproduce the CPU baseline (`models/best.pt`):**
  ```powershell
  .\.venv\Scripts\python.exe src\train.py --model yolov8n.pt --epochs 6 --imgsz 320 --batch 8 --train-limit 500 --val-limit 200 --workers 0 --name yolov8n_sh17_baseline
  ```
- **Train full GPU model:**
  ```powershell
  python src/train.py --model yolov8n.pt --epochs 100 --imgsz 640 --batch 16 --workers 4 --name yolov8n_sh17_full
  ```
- **Optional distribution:** Attach `models/best.pt` to a GitHub Release asset for one-click download without retraining.

---

## Setup & Usage

```powershell
# 1. Activate the project virtual environment
.\.venv\Scripts\Activate.ps1

# 2. (If setting up fresh on CPU-only machine)
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 3. Reproduce audit, visual checks & COCO -> YOLO conversion
.\.venv\Scripts\python.exe src\dataset_audit.py --raw-root data/raw --reports-dir reports
.\.venv\Scripts\python.exe src\visual_check.py
.\.venv\Scripts\python.exe src\convert_coco_to_yolo.py --overwrite

# 4. Run full tests
.\.venv\Scripts\python.exe -m pytest -v

# 5. Launch the Streamlit application
.\.venv\Scripts\streamlit.exe run app\app.py --server.port 8501
```

Open **`http://localhost:8501`** in your browser.
