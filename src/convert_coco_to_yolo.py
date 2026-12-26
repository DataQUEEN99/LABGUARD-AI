"""LABGUARD AI — Reproducible COCO-to-YOLO Conversion & Validation Script.

Converts the downloaded SH17 COCO JSON dataset under
`data/raw/SH17/SH17-dataset-1/{train,valid,test}/` into a clean Ultralytics YOLO
dataset under `data/processed/sh17_yolo/` WITHOUT modifying `data/raw/`.

Applies the visually verified inverse lexicographic permutation mapping Roboflow
category names `"0".."16"` back to canonical `sh17.yaml` class IDs `0..16`, and
drops the unused supercategory placeholder (`COCO category_id=0`, `'safety-objects'`).

Also generates:
  - `data/processed/sh17_yolo/data.yaml` (full 17-class YOLO dataset config)
  - `data/processed/sh17_lab_subset.yaml` (separate documented 9-class lab-safety
    subset reference config — does NOT delete or alter the full 17-class dataset)
  - `reports/conversion_report.json` (verified conversion & validation stats)

Usage:
    python src/convert_coco_to_yolo.py
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Canonical SH17 class IDs -> names (verified against data/raw/SH17dataset-master/.../sh17.yaml)
CANONICAL_NAMES: dict[int, str] = {
    0: "person",
    1: "ear",
    2: "ear-mufs",
    3: "face",
    4: "face-guard",
    5: "face-mask",
    6: "foot",
    7: "tool",
    8: "glasses",
    9: "gloves",
    10: "helmet",
    11: "hands",
    12: "head",
    13: "medical-suit",
    14: "shoes",
    15: "safety-suit",
    16: "safety-vest",
}

# Visually confirmed inverse permutation:
# Roboflow/HF exporter sorted sh17.yaml IDs as strings:
# ["0","1","10","11","12","13","14","15","16","2","3","4","5","6","7","8","9"]
_STRING_SORTED = sorted((str(i) for i in range(17)))
ROBOFLOW_NAME_TO_CANONICAL_ID: dict[str, int] = {
    str(idx): int(orig_id) for idx, orig_id in enumerate(_STRING_SORTED)
}

SPLITS = ["train", "valid", "test"]


def coco_bbox_to_yolo(
    bbox: list[float], img_w: float, img_h: float
) -> tuple[float, float, float, float]:
    """Converts absolute COCO [x_min, y_min, w, h] to normalized YOLO [xc, yc, w, h]."""
    x, y, w, h = bbox
    xc = (x + w / 2.0) / img_w
    yc = (y + h / 2.0) / img_h
    nw = w / img_w
    nh = h / img_h
    # Clamp tiny floating-point rounding overshoot (e.g. 1.0000001 -> 1.0)
    xc = min(max(xc, 0.0), 1.0)
    yc = min(max(yc, 0.0), 1.0)
    nw = min(max(nw, 0.0), 1.0)
    nh = min(max(nh, 0.0), 1.0)
    return xc, yc, nw, nh


def convert_dataset(
    raw_dataset_dir: Path,
    out_dir: Path,
    report_path: Path,
    subset_yaml_path: Path,
    overwrite: bool = False,
) -> dict[str, Any]:
    if out_dir.exists():
        if overwrite:
            shutil.rmtree(out_dir)
        else:
            existing_imgs = list(out_dir.rglob("*.jpg"))
            if existing_imgs:
                raise FileExistsError(
                    f"Output directory {out_dir} already contains {len(existing_imgs)} images. "
                    "Pass --overwrite to regenerate."
                )

    stats: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_dir": raw_dataset_dir.as_posix(),
        "output_dir": out_dir.as_posix(),
        "mapping_used": {
            coco_raw: {"canonical_id": cid, "canonical_name": CANONICAL_NAMES[cid]}
            for coco_raw, cid in ROBOFLOW_NAME_TO_CANONICAL_ID.items()
        },
        "splits": {},
        "totals": {
            "images_copied": 0,
            "labels_written": 0,
            "instances_written": 0,
            "dropped_supercategory": 0,
            "dropped_non_positive": 0,
            "invalid_boxes": 0,
            "missing_source_images": 0,
            "image_label_mismatches": 0,
        },
        "class_counts_total": {},
    }
    global_cls_counts: Counter[int] = Counter()

    for sp in SPLITS:
        src_split = raw_dataset_dir / sp
        ann_path = src_split / "_annotations.coco.json"
        if not ann_path.exists():
            raise FileNotFoundError(f"Missing COCO annotation file: {ann_path}")

        dst_imgs = out_dir / sp / "images"
        dst_lbls = out_dir / sp / "labels"
        dst_imgs.mkdir(parents=True, exist_ok=True)
        dst_lbls.mkdir(parents=True, exist_ok=True)

        data = json.loads(ann_path.read_text(encoding="utf-8"))
        cat_id_to_raw_name = {int(c["id"]): str(c["name"]) for c in data["categories"]}
        im_map = {int(im["id"]): im for im in data["images"]}
        anns_by_im: dict[int, list[dict[str, Any]]] = {int(im["id"]): [] for im in data["images"]}
        for ann in data["annotations"]:
            anns_by_im[int(ann["image_id"])].append(ann)

        sp_copied = 0
        sp_labels = 0
        sp_inst = 0
        sp_dropped_super = 0
        sp_dropped_np = 0
        sp_invalid = 0
        sp_missing = 0
        sp_cls: Counter[int] = Counter()

        for iid, im in im_map.items():
            src_img = src_split / im["file_name"]
            if not src_img.exists():
                sp_missing += 1
                continue
            dst_img = dst_imgs / im["file_name"]
            shutil.copy2(src_img, dst_img)
            sp_copied += 1

            img_w = float(im["width"])
            img_h = float(im["height"])
            yolo_lines: list[str] = []
            for ann in anns_by_im[iid]:
                raw_name = cat_id_to_raw_name[int(ann["category_id"])]
                if raw_name == "safety-objects":
                    sp_dropped_super += 1
                    continue
                if raw_name not in ROBOFLOW_NAME_TO_CANONICAL_ID:
                    raise ValueError(f"Unexpected COCO category name '{raw_name}' in {ann_path}")
                cls_id = ROBOFLOW_NAME_TO_CANONICAL_ID[raw_name]
                xc, yc, nw, nh = coco_bbox_to_yolo(ann["bbox"], img_w, img_h)
                if nw <= 0.0 or nh <= 0.0:
                    sp_dropped_np += 1
                    continue
                if not (0 <= cls_id <= 16 and 0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < nw <= 1.0 and 0.0 < nh <= 1.0):
                    sp_invalid += 1
                    continue
                yolo_lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}")
                sp_inst += 1
                sp_cls[cls_id] += 1
                global_cls_counts[cls_id] += 1

            lbl_path = dst_lbls / (Path(im["file_name"]).stem + ".txt")
            lbl_path.write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")
            sp_labels += 1

        # Post-conversion stem verification
        img_stems = {p.stem for p in dst_imgs.iterdir() if p.is_file()}
        lbl_stems = {p.stem for p in dst_lbls.iterdir() if p.is_file()}
        mismatches = len(img_stems ^ lbl_stems)

        stats["splits"][sp] = {
            "images_copied": sp_copied,
            "labels_written": sp_labels,
            "instances_written": sp_inst,
            "dropped_supercategory": sp_dropped_super,
            "dropped_non_positive": sp_dropped_np,
            "invalid_boxes": sp_invalid,
            "missing_source_images": sp_missing,
            "image_label_mismatches": mismatches,
            "class_counts": {str(k): v for k, v in sorted(sp_cls.items())},
        }
        stats["totals"]["images_copied"] += sp_copied
        stats["totals"]["labels_written"] += sp_labels
        stats["totals"]["instances_written"] += sp_inst
        stats["totals"]["dropped_supercategory"] += sp_dropped_super
        stats["totals"]["dropped_non_positive"] += sp_dropped_np
        stats["totals"]["invalid_boxes"] += sp_invalid
        stats["totals"]["missing_source_images"] += sp_missing
        stats["totals"]["image_label_mismatches"] += mismatches

    stats["class_counts_total"] = {
        str(cid): {"name": CANONICAL_NAMES[cid], "count": global_cls_counts.get(cid, 0)}
        for cid in sorted(CANONICAL_NAMES.keys())
    }

    # Write full 17-class Ultralytics YOLO config
    data_yaml = out_dir / "data.yaml"
    yaml_lines = [
        "# LABGUARD AI — Full 17-Class SH17 Dataset (Verified Corrected Class IDs)",
        f"path: {out_dir.resolve().as_posix()}",
        "train: train/images",
        "val: valid/images",
        "test: test/images",
        "",
        "nc: 17",
        "names:",
    ]
    for cid in sorted(CANONICAL_NAMES.keys()):
        yaml_lines.append(f"  {cid}: {CANONICAL_NAMES[cid]}")
    data_yaml.write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    # Write separate lab-safety subset reference YAML (does NOT modify full dataset)
    lab_subset_lines = [
        "# LABGUARD AI — Proposed Laboratory-Relevant Subset (Documentation/Future Fine-Tuning Only)",
        "# Does NOT replace or alter the full 17-class dataset in data/processed/sh17_yolo/.",
        "# Retained classes: core body anchors + primary/context lab PPE.",
        "# Excluded: industrial tool (7), construction helmet (10), high-vis safety-vest (16),",
        "#           ear (1), ear-mufs (2), foot (6), shoes (14), safety-suit (15).",
        "# Use a label-remapping script if training a dedicated 9-class model later.",
        f"source_full_dataset: {out_dir.resolve().as_posix()}",
        "original_sh17_ids_retained: [0, 3, 4, 5, 8, 9, 11, 12, 13]",
        "nc: 9",
        "names:",
        "  0: person        # sh17 id 0  (Core subject anchor)",
        "  1: face          # sh17 id 3  (Anchor for glasses/mask/face-guard)",
        "  2: face-guard    # sh17 id 4  (High - Lab splash/face shield, 134 inst)",
        "  3: face-mask     # sh17 id 5  (High - Respiratory mask, 670 inst)",
        "  4: glasses       # sh17 id 8  (High - Eye protection, 1,945 inst)",
        "  5: gloves        # sh17 id 9  (High - Hand protection, 2,790 inst)",
        "  6: hands         # sh17 id 11 (Anchor for gloves/bare hands, 15,849 inst)",
        "  7: head          # sh17 id 12 (Anchor for headgear/facewear, 11,985 inst)",
        "  8: medical-suit  # sh17 id 13 (High - Lab coat proxy, 157 inst)",
    ]
    subset_yaml_path.parent.mkdir(parents=True, exist_ok=True)
    subset_yaml_path.write_text("\n".join(lab_subset_lines) + "\n", encoding="utf-8")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert SH17 COCO JSON to verified YOLO format.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/SH17/SH17-dataset-1"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/sh17_yolo"))
    parser.add_argument("--report", type=Path, default=Path("reports/conversion_report.json"))
    parser.add_argument("--subset-yaml", type=Path, default=Path("data/processed/sh17_lab_subset.yaml"))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    stats = convert_dataset(args.raw_dir, args.out_dir, args.report, args.subset_yaml, args.overwrite)
    t = stats["totals"]
    print(f"Conversion complete -> {args.out_dir}")
    print(f"  Images copied:          {t['images_copied']:,}")
    print(f"  Label files written:    {t['labels_written']:,}")
    print(f"  Object instances:       {t['instances_written']:,}")
    print(f"  Dropped supercategory:  {t['dropped_supercategory']}")
    print(f"  Dropped non-positive:   {t['dropped_non_positive']}")
    print(f"  Invalid boxes:          {t['invalid_boxes']}")
    print(f"  Image-label mismatches: {t['image_label_mismatches']}")
    print(f"  Report saved:           {args.report}")
    print(f"  Subset YAML saved:      {args.subset_yaml}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
