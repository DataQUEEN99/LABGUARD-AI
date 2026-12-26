# LABGUARD AI — SH17 Dataset Audit Report (Verified On-Disk COCO Results)

- **Audit Timestamp (UTC):** `2026-12-26T06:16:13+00:00`
- **Workspace:** `C:\Users\khush\Desktop\LABGUARD_AI`
- **Audited Root:** `data/raw/` (read-only; no files modified, moved, renamed, or deleted)
- **Audit Script:** [`src/dataset_audit.py`](../src/dataset_audit.py) (Python `3.12.10`, Pillow installed: `False`)
- **Dataset Status:** **VERIFIED ON DISK — `8,099` images / `75,993` COCO bounding-box instances**

> [!CAUTION]
> **CRITICAL CLASS-ID PERMUTATION DETECTED:** In the downloaded Hugging Face / Roboflow COCO export (`fathansanum/SH-17-Dataset`), category names `"0"`–`"16"` **do NOT match `sh17.yaml` numeric IDs `0`–`16`** — 15 of the 17 classes are permuted because the exporter sorted IDs **lexicographically as strings** (`"0", "1", "10", "11", "12", "13", "14", "15", "16", "2", ..., "9"`). Section 4 documents the exact corrected mapping verified against `data_distribution.svg` to within `0.1%` across all 17 classes. **Visual spot-check with Pillow is still pending user approval before any COCO→YOLO conversion or training.**

## 1. Discovered Sources & Directory Structure

- **Downloaded COCO Dataset (`fathansanum/SH-17-Dataset`):** `data/raw/SH17/` — `8,105` files (`426,544,464` bytes = `406.78 MiB` / `426.54 MB`).
  - HF download cache metadata (`data/raw/SH17/.cache/`): `8,108` files (`4,041,501` bytes) — excluded from inventory CSV.
- **Upstream GitHub Repo (untouched):** `data/raw/SH17dataset-master/SH17dataset-master/` — `10` files (`5,944,720` bytes).

```text
data/raw/
├── SH17/                                     (8,105 files, 406.78 MiB, excl. .cache)
│   ├── .gitattributes
│   └── SH17-dataset-1/
│       ├── README.dataset.txt                (Roboflow export, License: CC BY 4.0)
│       ├── README.roboflow.txt               (8,099 images, COCO, 640x640 Stretch)
│       ├── train/                            (5,670 .jpg + _annotations.coco.json)
│       ├── valid/                            (1,619 .jpg + _annotations.coco.json)
│       └── test/                             (810 .jpg + _annotations.coco.json)
└── SH17dataset-master/SH17dataset-master/    (10 repo files — untouched)
    ├── README.md, requirements.txt, sh17.yaml
    ├── data/ (download_from_pexels.py, list_of_all_urls.csv, update_train_test_files.py)
    └── extras/ (helper_scripts/prepare_list_of_urls.py, readme/{data_distribution.svg, samples.gif})
```

## 2. Verified Dataset Statistics (Split-by-Split COCO Audit)

| Split | Images (Disk) | JSON Records | Annotation File | Object Instances | Avg/Img (Min–Max) | Resolution | Corrupt / 0-Byte | Missing / Unlisted | Empty Imgs / Orphans | Invalid / OOB Boxes |
|---|---:|---:|---|---:|---|---|---:|---:|---:|---:|
| **`train`** | 5,670 | 5,670 | `_annotations.coco.json` (7,260,352 B) | 53,237 | 9.389 (1–154) | 640×640 (5,670) | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| **`valid`** | 1,619 | 1,619 | `_annotations.coco.json` (2,034,720 B) | 15,004 | 9.267 (1–140) | 640×640 (1,619) | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| **`test`** | 810 | 810 | `_annotations.coco.json` (1,038,977 B) | 7,752 | 9.57 (1–143) | 640×640 (810) | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| **Total** | **8,099** | **8,099** | **3 COCO JSON files** | **75,993** | **9.383** | **640×640 (100%)** | **0 / 0** | **0 / 0** | **0 / 0** | **0 / 0** |

- **Image format breakdown:** `{'.jpg': 8099}`
- **Split ratio (images):** `train` `70.01%` / `valid` `19.99%` / `test` `10.00%`
- **Exact SHA-256 duplicate dataset images:** `0` (`0` cross-split leakage pairs)
- **Duplicate dataset filenames:** `0`
- **Exact SHA-256 duplicates across all `data/raw/` files:** `0`
- **Image dimension mismatches (disk vs. JSON):** `0`
- **Categories consistent across all 3 splits:** `True`
- **Image integrity check method:** Stdlib JPEG SOI/SOF/EOI marker & segment validation (`Pillow` is **not** installed; full pixel decode will run once approved).
- **Comparison vs. upstream SH17 `README.md`:** `8,099` images (**exact match**), `75,993` instances vs. README's `75,994` (`-1` instance difference).

## 3. Annotation Format & Bounding-Box Area Analysis

- **Format on disk:** **COCO JSON** (`_annotations.coco.json` in each split directory).
- **Bounding-box coordinate format:** `[x_min, y_min, width, height]` in **absolute pixels** relative to `640×640` (NOT normalized).
- **Image ↔ annotation matching:** Exact 1:1 match via `images[].file_name` and `annotations[].image_id` (`0` missing, `0` unlisted, `0` orphan).
- **Relative box area buckets (fraction of `640×640` image area):**
  - `< 1% (tiny/small)`: **`39,774`** (52.34%)
  - `1% – 5% (medium-small)`: **`19,249`** (25.33%)
  - `≥ 5% (medium/large)`: **`16,970`** (22.33%)
- **Comparison vs. upstream README:** README cites `39,764` boxes `<1%` and `59,025` boxes `<5%` (`19,261` in `1%–5%`). Slight deltas reflect the Roboflow `640×640` resize/rounding and `-1` instance.

## 4. Class Distribution & Corrected Class-ID Mapping

The COCO JSONs contain `18` category entries: `category_id=0` (`safety-objects`) is an **unused supercategory placeholder (`0` instances)**, and `category_id=1..17` carry string names `"0"`–`"16"` produced by **lexicographic sorting** of `sh17.yaml` IDs (`"0","1","10","11","12","13","14","15","16","2",...,"9"`).

| COCO ID | COCO Name | Naive `sh17.yaml` Name *(WRONG for 15/17!)* | Corrected `sh17.yaml` ID | Corrected Class Name | Train | Valid | Test | Total | Images | Share % | Upstream SVG % | Imbalance Status | LABGUARD AI Relevance |
|---:|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| 0 | `safety-objects` | — | — | *(supercategory)* | 0 | 0 | 0 | **0** | 0 | 0.00% | — | `unused_supercategory` | Placeholder |
| 1 | `0` | `person` | 0 | `person` | 9,477 | 2,789 | 1,536 | **13,802** | 7,617 | 18.16% | 18.2% | `majority_gte_10pct` | Core (Subject) |
| 2 | `1` | `ear` | 1 | `ear` | 5,450 | 1,527 | 753 | **7,730** | 4,884 | 10.17% | 10.2% | `majority_gte_10pct` | Low (Body Anchor) |
| 3 | `2` | `ear-mufs` | 10 | `helmet` | 673 | 172 | 82 | **927** | 466 | 1.22% | 1.2% | `moderate` | Low (Non-Standard Lab) |
| 4 | `3` | `face` | 11 | `hands` | 11,131 | 3,163 | 1,555 | **15,849** | 6,455 | 20.86% | 20.9% | `majority_gte_10pct` | Core (Body Anchor) |
| 5 | `4` | `face-guard` | 12 | `head` | 8,266 | 2,391 | 1,328 | **11,985** | 6,495 | 15.77% | 15.8% | `majority_gte_10pct` | Core (Body Anchor) |
| 6 | `5` | `face-mask` | 13 | `medical-suit` | 118 | 24 | 15 | **157** | 114 | 0.21% | 0.2% | `severe_minority_lt_0.5pct` | High (Lab PPE) |
| 7 | `6` | `foot` | 14 | `shoes` | 3,247 | 871 | 442 | **4,560** | 1,570 | 6.00% | 6.0% | `moderate` | Medium (Lab PPE) |
| 8 | `7` | `tool` | 15 | `safety-suit` | 150 | 54 | 36 | **240** | 141 | 0.32% | 0.3% | `severe_minority_lt_0.5pct` | Medium (Context-Dependent) |
| 9 | `8` | `glasses` | 16 | `safety-vest` | 344 | 126 | 60 | **530** | 213 | 0.70% | 0.7% | `minority_lt_1pct` | Low (Non-Standard Lab) |
| 10 | `9` | `gloves` | 2 | `ear-mufs` | 243 | 58 | 17 | **318** | 223 | 0.42% | 0.4% | `severe_minority_lt_0.5pct` | Low (Context-Dependent) |
| 11 | `10` | `helmet` | 3 | `face` | 6,271 | 1,824 | 855 | **8,950** | 5,646 | 11.78% | 11.8% | `majority_gte_10pct` | Core (Body Anchor) |
| 12 | `11` | `hands` | 4 | `face-guard` | 98 | 27 | 9 | **134** | 127 | 0.18% | 0.2% | `severe_minority_lt_0.5pct` | High (Lab PPE) |
| 13 | `12` | `head` | 5 | `face-mask` | 478 | 107 | 85 | **670** | 395 | 0.88% | 0.9% | `minority_lt_1pct` | High (Lab PPE) |
| 14 | `13` | `medical-suit` | 6 | `foot` | 530 | 158 | 71 | **759** | 347 | 1.00% | 1.0% | `moderate` | Medium (Body Anchor) |
| 15 | `14` | `shoes` | 7 | `tool` | 3,396 | 811 | 440 | **4,647** | 2,257 | 6.12% | 6.1% | `moderate` | Not Relevant (Industrial) |
| 16 | `15` | `safety-suit` | 8 | `glasses` | 1,422 | 349 | 174 | **1,945** | 1,588 | 2.56% | 2.6% | `moderate` | High (Lab PPE) |
| 17 | `16` | `safety-vest` | 9 | `gloves` | 1,943 | 553 | 294 | **2,790** | 1,321 | 3.67% | 3.7% | `moderate` | High (Lab PPE) |

> [!WARNING]
> **Empirical visual verification is still required** — especially for the two ~0.2% classes (`COCO 6` / `"5"` → `medical-suit` at `157` instances vs. `COCO 12` / `"11"` → `face-guard` at `134` instances) and the two ~6.0% classes (`shoes` vs. `tool`). Never begin model training until visual spot-checks confirm this mapping.

## 5. Discrepancies, Risks & Quality Issues

1. **Roboflow lexicographic class-ID permutation (CRITICAL):** 15 of 17 class IDs (`"2"`–`"16"`) are scrambled relative to `sh17.yaml`. Must be remapped in a derived dataset inside `data/processed/` after visual verification — never alter `data/raw/SH17/`.
2. **Unused supercategory (`category_id=0`, `safety-objects`):** Contains `0` annotations; must be dropped during conversion.
3. **Pre-applied `640×640` Stretch resize:** `README.roboflow.txt` confirms Roboflow stripped EXIF orientation and **stretched** all original Pexels images (1920×1002 to 8192×5462) to `640×640`. Aspect-ratio distortion and loss of high-res detail can hurt tiny PPE detection (`glasses`, `face-mask`, `ear-mufs`, distant `gloves`).
4. **Severe class imbalance:** Top 5 body-part classes (`hands` 20.86%, `person` 18.16%, `head` 15.77%, `face` 11.78%, `ear` 10.17%) comprise **76.74%** of all instances, while lab-critical `face-guard` (`134`, 0.18%), `medical-suit` (`157`, 0.21%), `safety-suit` (`240`, 0.32%), `ear-mufs` (`318`, 0.42%), `safety-vest` (`530`, 0.70%), and `face-mask` (`670`, 0.88%) are all `<1%`.
5. **Instance count delta (`-1`):** `75,993` instances on disk vs. `75,994` claimed in upstream `README.md`.
6. **License discrepancy:** Roboflow `README.dataset.txt` states **`CC BY 4.0`**, whereas upstream SH17 GitHub `README.md` specifies **`CC BY-NC-SA 4.0`** + Pexels terms. Follow the stricter upstream license.
7. **Upstream `sh17.yaml` & script discrepancies (unchanged):** `sh17.yaml` retains `/path/to/...` placeholders and references `val_files.txt` (vs. `README.md`'s `test_files.txt`); `README.md` lists classes `1`–`17` in a different order and spelling (`Earmuffs`/`Face-mask-medical`/`Tools`).
8. **Pixel-level decode check pending:** `Pillow` is not installed yet; awaiting user permission before installing in a project `.venv` and generating `reports/visual_checks/`.

## 6. Suitability for LABGUARD AI & Preprocessing Plan (Post-Approval)

- **Core anchors (4):** `person` (`13,802`), `hands` (`15,849`), `head` (`11,985`), `face` (`8,950`).
- **High-priority lab PPE (5):** `gloves` (`2,790`), `glasses` (`1,945`), `face-mask` (`670`), `medical-suit` (`157`, lab-coat proxy), `face-guard` (`134`).
- **Medium / context-dependent (3):** `shoes` (`4,560`), `foot` (`759`), `safety-suit` (`240`).
- **Low / non-relevant for standard labs (5):** `tool` (`4,647`), `helmet` (`927`), `safety-vest` (`530`), `ear-mufs` (`318`), `ear` (`7,730`).
- **Laboratory domain images needed:** Yes — `medical-suit` (`157`) and `face-guard` (`134`) are extremely scarce, and `glasses`/`gloves`/`shoes` reflect industrial/construction stock photos rather than splash goggles, nitrile gloves, lab coats, and overhead lab CCTV.
- **Recommended next steps (after approval):** (1) Install `Pillow` in `.venv` and run visual spot-checks across `train`/`valid`/`test` → `reports/visual_checks/`; (2) confirm the exact `sh17.yaml` permutation visually; (3) convert COCO → YOLO cleanly into `data/processed/` (never modifying `data/raw/`), dropping unused `category_id=0`; (4) check near-duplicate perceptual hashes across splits before training; (5) add lab-specific external data for `medical-suit`, `face-guard`, `face-mask`, and safety goggles.

### Reference: Upstream URL Manifest (`list_of_all_urls.csv`)
- `data/raw/SH17dataset-master/SH17dataset-master/data/list_of_all_urls.csv`: `8,099` URLs (`8,099` unique, `8,099` unique filenames), domains `{'images.pexels.com': 8099}`, extensions `{'.jpeg': 8077, '.png': 18, '.jpg': 4}`.

## 7. Deliverables & Reproducibility

1. [`src/dataset_audit.py`](../src/dataset_audit.py) — reproducible, read-only audit script.
2. [`reports/dataset_audit.md`](dataset_audit.md) — this verified report.
3. [`reports/class_distribution.csv`](class_distribution.csv) — verified per-split counts, naive vs. corrected class mapping, and imbalance metrics.
4. [`reports/dataset_file_inventory.csv`](dataset_file_inventory.csv) — complete inventory of all `8,115` files (`SH17/` + `SH17dataset-master/`, excl. `.cache/`).

```powershell
python src/dataset_audit.py --raw-root data/raw --reports-dir reports
```

---
**Status:** Task 1 complete. **Task 2 (visual spot-check) is paused awaiting your permission to install `Pillow` inside a project virtual environment (`.venv`).** No COCO→YOLO conversion, file modification, or model training has been performed.
