# LABGUARD AI — Dataset Documentation (`SH17`)

## Source Provenance
- **Downloaded dataset:** `fathansanum/SH-17-Dataset` (Hugging Face Hub, Roboflow COCO export `SH17-dataset-1`) saved read-only at `data/raw/SH17/`.
- **Upstream reference repository:** `SH17dataset-master` saved read-only at `data/raw/SH17dataset-master/SH17dataset-master/` (contains `sh17.yaml`, `README.md`, `data_distribution.svg`, `list_of_all_urls.csv`).
- **License note:** Upstream SH17 specifies **CC BY-NC-SA 4.0** + Pexels terms (stricter than the Roboflow export's `CC BY 4.0` notice). Use accordingly.

## Verified Split Breakdown (`data/processed/sh17_yolo/`)
| Split | Images | Label Files | Object Instances |
|---|---:|---:|---:|
| `train` | 5,670 | 5,670 | 53,237 |
| `valid` | 1,619 | 1,619 | 15,004 |
| `test` | 810 | 810 | 7,752 |
| **Total** | **8,099** | **8,099** | **75,993** |

All 8,099 images passed full Pillow pixel decoding (`RGB`, `640×640`, `0` corrupt, `0` SHA-256 duplicates, `0` cross-split leakage).

## Confirmed Class-ID Correction (Roboflow COCO → Canonical `sh17.yaml`)
The Roboflow exporter sorted `sh17.yaml` class IDs lexicographically as strings (`"0","1","10","11","12","13","14","15","16","2",...,"9"`). [`src/convert_coco_to_yolo.py`](../src/convert_coco_to_yolo.py) applies the visually confirmed inverse mapping (`17/17` confirmed in `reports/visual_checks/`), while dropping unused supercategory `COCO 0` (`safety-objects`, `0` instances).

See [`reports/class_distribution.csv`](class_distribution.csv) for exact per-split instance counts and [`reports/visual_verification.md`](visual_verification.md) for visual verification notes.

## Full Dataset vs. Proposed Lab Subset
- **Full 17-class YOLO dataset:** `data/processed/sh17_yolo/data.yaml` (preserved intact).
- **Proposed 9-class lab-safety subset config:** `data/processed/sh17_lab_subset.yaml` (documentation/future fine-tuning config retaining `person`, `face`, `face-guard`, `face-mask`, `glasses`, `gloves`, `hands`, `head`, `medical-suit`).
