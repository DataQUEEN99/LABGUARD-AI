# LABGUARD AI — Baseline Model Evaluation Report

- **Evaluated (UTC):** `2026-12-26T07:01:04+00:00`
- **Architecture:** Ultralytics **YOLOv8n** (`3,136,595` parameters fused, `8.7 GFLOPs`, pretrained `yolov8n.pt`)
- **Weights Saved:** [`models/best.pt`](../models/best.pt) (`6,469,802` bytes) & [`models/last.pt`](../models/last.pt)
- **Training Run Directory:** `reports/training/yolov8n_sh17_baseline/`
- **Evaluation Directory:** `reports/evaluation/test_eval/` (`confusion_matrix.svg`, `confusion_matrix_normalized.svg`, `BoxPR_curve.svg`, `BoxF1_curve.svg`, `val_batch*_pred.jpg`)

## 1. Hardware & Training Configuration (CPU-Constrained Initial Baseline)

Because this workstation has **no CUDA GPU** (AMD Ryzen 3 5300U, 4 cores / 8 threads, `7.33 GB` RAM with `~0.66 GB` free), the initial baseline was trained on a **reproducible, rare-class-prioritized stratified subset** rather than running an impractical multi-day full-dataset CPU job:

| Setting | Value |
|---|---|
| Device | `cpu` (`torch 2.16.0+cpu`, `amp=False`) |
| Train split used | `500` stratified images (rare PPE classes prioritized, from `5,670` total) |
| Validation split used | `200` stratified images (model selection only, from `1,619` total) |
| **Test split touched during training?** | **NO (`False`)** |
| Epochs / Batch / ImgSz | `6` epochs / `batch=8` / `imgsz=320` |
| Seed / Workers | `42` / `0` |
| Training Duration | **`798.1 s`** (`13.3 min`) |

## 2. Final Evaluation on Untouched Full `test` Split (`810` images / `7,752` instances)

| Metric | Value |
|---|---:|
| **Precision (mP)** | **`0.3711`** |
| **Recall (mR)** | **`0.2161`** |
| **mAP@50** | **`0.2155`** |
| **mAP@50-95** | **`0.1219`** |
| Inference speed (CPU, `320×320`) | `1.1 ms` pre / **`38.4 ms` infer** / `4.8 ms` post (`~22.6 FPS` end-to-end) |

### Per-Class Performance (`reports/evaluation/test_eval_per_class.csv`)

| ID | Class Name | Test Images | Test Instances | Precision | Recall | mAP@50 | mAP@50-95 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | `person` | 772 | 1,536 | 0.6946 | 0.7520 | **0.7609** | 0.5393 |
| 1 | `ear` | 471 | 753 | 0.8359 | 0.0676 | 0.1480 | 0.0693 |
| 2 | `ear-mufs` | 15 | 17 | 0.0000 | 0.0000 | 0.0019 | 0.0007 |
| 3 | `face` | 538 | 855 | 0.7319 | 0.5673 | **0.6308** | 0.3271 |
| 4 | `face-guard` | 9 | 9 | 1.0000 | 0.0000 | 0.0632 | 0.0297 |
| 5 | `face-mask` | 48 | 85 | 0.4282 | 0.1647 | 0.1631 | 0.0923 |
| 6 | `foot` | 36 | 71 | 0.0000 | 0.0000 | 0.0132 | 0.0038 |
| 7 | `tool` | 228 | 440 | 0.2165 | 0.0250 | 0.0355 | 0.0155 |
| 8 | `glasses` | 138 | 174 | 0.0000 | 0.0000 | 0.0075 | 0.0018 |
| 9 | `gloves` | 133 | 294 | 0.2362 | 0.0695 | 0.0788 | 0.0434 |
| 10 | `helmet` | 42 | 82 | 0.2763 | 0.3171 | 0.2330 | 0.1065 |
| 11 | `hands` | 640 | 1,555 | 0.5280 | 0.4778 | **0.4691** | 0.2212 |
| 12 | `head` | 639 | 1,328 | 0.7263 | 0.6736 | **0.6878** | 0.4514 |
| 13 | `medical-suit` | 11 | 15 | 0.0637 | 0.2667 | 0.0484 | 0.0272 |
| 14 | `shoes` | 148 | 442 | 0.3825 | 0.2262 | 0.1952 | 0.0790 |
| 15 | `safety-suit` | 16 | 36 | 0.0000 | 0.0000 | 0.0457 | 0.0228 |
| 16 | `safety-vest` | 23 | 60 | 0.1893 | 0.0667 | 0.0807 | 0.0420 |

## 3. Analysis of Limitations

1. **Class imbalance & tiny test support:** Body-part anchors dominate (`person` `0.761`, `head` `0.688`, `face` `0.631`, `hands` `0.469`). Lab-critical rare classes have very few examples even in the full test split (`face-guard`: `9`, `medical-suit`: `15`, `ear-mufs`: `17`, `safety-suit`: `36`).
2. **Small-object loss at `imgsz=320`:** `52.34%` of SH17 boxes cover `<1%` of image area. Downscaling `640×640` → `320×320` destroys thin eyewear frames and distant ears/gloves (`glasses` `mAP50=0.0075`, `ear` recall `0.0676`).
3. **Training budget:** Only `500` train images for `6` epochs on CPU — far below convergence for fine-grained PPE detection (compare upstream SH17 YOLOv8n full-dataset benchmark: `mAP50=0.580` at `640px`).
4. **Annotation noise & domain gap:** Missing lab-coat labels (seen in `split_test_01.png`), mixed semantics (`glasses` = prescription + safety goggles; `face-guard` = shields + respirators + welding helmets), and industrial stock photos vs. lab CCTV.

## 4. Command to Train Full Production Model on GPU (Colab / Kaggle / CUDA)

```bash
python src/train.py --model yolov8n.pt --epochs 100 --imgsz 640 --batch 16 --workers 4 --name yolov8n_sh17_full
python src/evaluate.py --weights models/best.pt --data data/processed/sh17_yolo/data.yaml --split test --imgsz 640 --batch 16 --name test_eval_full
```
*(Consider fine-tuning on `data/processed/sh17_lab_subset.yaml` + annotated lab-domain images under `data/external/` for deployment.)*
