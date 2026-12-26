# LABGUARD AI — Phase 1 Visual Verification Summary

- **Dataset Audited:** `data/raw/SH17/SH17-dataset-1/` (`fathansanum/SH-17-Dataset`)
- **Pixel-Decode Tool:** `Pillow 13.0.0` (installed inside `.venv/` only; global Python untouched)
- **Visual Script:** [`src/visual_check.py`](../src/visual_check.py)
- **Raw Data Integrity:** Strictly read-only — zero original images or annotations modified.

## 1. Full Pixel-Decoding Results

| Split | Images Checked | Decoded OK | Corrupted | Color Mode | Resolution | EXIF Tags Remaining |
|---|---:|---:|---:|---|---|---:|
| `train` | 5,670 | 5,670 | 0 | RGB | 640×640 | 0 |
| `valid` | 1,619 | 1,619 | 0 | RGB | 640×640 | 0 |
| `test` | 810 | 810 | 0 | RGB | 640×640 | 0 |
| **Total** | **8,099** | **8,099** | **0** | **RGB (100%)** | **640×640 (100%)** | **0** |

## 2. Visual Verification of Class Mapping (`17 / 17` Confirmed)

All 17 populated COCO categories (`id` `1`–`17`, raw names `"0"`–`"16"`) were visually inspected via contact sheets under `reports/visual_checks/` and match the exact inverse lexicographic permutation of `sh17.yaml` IDs:

- `COCO 0` (`safety-objects`): `0` instances (unused supercategory placeholder — dropped during conversion).
- `COCO 1..17`: **all `17/17` marked `visually_confirmed`** in [`reports/class_distribution.csv`](class_distribution.csv).
- Special pair checks:
  - [`verify_pair_medical_suit_vs_face_guard.png`](visual_checks/verify_pair_medical_suit_vs_face_guard.png): cleanly separates `COCO 6 ("5") → 13: medical-suit` (6/6 coats/scrubs/protective suits) from `COCO 12 ("11") → 4: face-guard` (6/6 face shields/welding helmet/respirators).
  - [`verify_pair_shoes_vs_tool.png`](visual_checks/verify_pair_shoes_vs_tool.png): cleanly separates `COCO 7 ("6") → 14: shoes` (6/6 shoes) from `COCO 15 ("14") → 7: tool` (6/6 tools).
- Remaining class sheets:
  - [`verify_classes_batch1.png`](visual_checks/verify_classes_batch1.png), [`verify_classes_batch2.png`](visual_checks/verify_classes_batch2.png), [`verify_classes_batch3.png`](visual_checks/verify_classes_batch3.png)
- Split full-frame samples: `split_train_01.png`, `split_train_02.png`, `split_valid_01.png`, `split_valid_02.png`, `split_test_01.png`, `split_test_02.png`.

## 3. Unusual Bounding Boxes & Limitations Observed

From [`visual_checks/visual_check_summary.json`](visual_checks/visual_check_summary.json) across `75,993` instances:
- Negative or zero width/height boxes: **`0`**
- Tiny boxes (`w < 4 px` or `h < 4 px`): **`1,904`** (`2.51%`, largely distant `ear` boxes)
- Extreme aspect ratio (`max(w/h, h/w) > 10`): **`144`** (`0.19%`, largely thin `tool` boxes)
- Full-frame boxes (`> 98%` image area): **`104`** (`0.14%`, close-up `person`/`medical-suit` portraits)

**Semantic & labeling limitations observed visually:**
1. **Unlabeled valid objects:** `split_test_01.png` shows a clinician wearing a white medical/lab coat that is not annotated as `medical-suit`; `split_valid_01.png` is missing a `person` box around a worker in a `safety-suit`.
2. **Broad intra-class semantics:** `glasses` mixes regular prescription eyewear and safety glasses; `face-guard` mixes face shields, welding helmets, and respirators; `ear-mufs` includes headsets and around-neck headphones; `medical-suit` includes a beekeeper suit sample.
3. **Loose mask boxes:** Some `face-mask` boxes extend up over the eyes.
4. **Pre-stretched resolution:** Roboflow's `640×640` stretch resize slightly distorts aspect ratios on non-square source photos.
5. **Severe class imbalance:** Top 5 body-part classes represent `76.74%` of all instances, while `face-guard` (`134`), `medical-suit` (`157`), `safety-suit` (`240`), `ear-mufs` (`318`), `safety-vest` (`530`), and `face-mask` (`670`) are each `<1%`.
