"""LABGUARD AI — Held-Out Model Evaluation Script.

Evaluates `models/best.pt` strictly on the held-out `test` split (or optional
`val` split) and records actual Precision, Recall, mAP50, mAP50-95, per-class
metrics, and confusion matrix plots under `reports/evaluation/`.
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from ultralytics import YOLO


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate trained SH17 YOLO model.")
    parser.add_argument("--weights", type=Path, default=Path("models/best.pt"))
    parser.add_argument("--data", type=Path, default=Path("data/processed/sh17_yolo/data.yaml"))
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--project", type=Path, default=Path("reports/evaluation"))
    parser.add_argument("--name", type=str, default="test_eval")
    args = parser.parse_args()

    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(str(args.weights))
    metrics = model.val(
        data=str(args.data.resolve()),
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        workers=0,
        plots=True,
        project=str(args.project.resolve()),
        name=args.name,
        exist_ok=True,
    )

    box = metrics.box
    names = model.names
    per_class: list[dict[str, Any]] = []
    cls_indices = list(box.ap_class_index) if hasattr(box, "ap_class_index") else []
    for pos, cid in enumerate(cls_indices):
        cid_int = int(cid)
        p_val = float(box.p[pos]) if pos < len(box.p) else 0.0
        r_val = float(box.r[pos]) if pos < len(box.r) else 0.0
        ap50 = float(box.ap50[pos]) if pos < len(box.ap50) else 0.0
        ap = float(box.ap[pos]) if pos < len(box.ap) else 0.0
        per_class.append(
            {
                "class_id": cid_int,
                "class_name": str(names.get(cid_int, cid_int)),
                "precision": round(p_val, 4),
                "recall": round(r_val, 4),
                "map50": round(ap50, 4),
                "map50_95": round(ap, 4),
            }
        )

    summary = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "weights": args.weights.as_posix(),
        "data_yaml": args.data.as_posix(),
        "split": args.split,
        "imgsz": args.imgsz,
        "device": str(device),
        "overall": {
            "precision": round(float(box.mp), 4),
            "recall": round(float(box.mr), 4),
            "map50": round(float(box.map50), 4),
            "map50_95": round(float(box.map), 4),
        },
        "speed_ms": dict(metrics.speed) if hasattr(metrics, "speed") and metrics.speed else {},
        "save_dir": str(metrics.save_dir),
        "per_class": per_class,
    }

    out_dir = Path(args.project)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / f"{args.name}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    csv_path = out_dir / f"{args.name}_per_class.csv"
    if per_class:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(per_class[0].keys()))
            w.writeheader()
            w.writerows(per_class)

    print(f"Evaluation ({args.split}) complete:")
    print(f"  Precision: {summary['overall']['precision']:.4f}")
    print(f"  Recall:    {summary['overall']['recall']:.4f}")
    print(f"  mAP50:     {summary['overall']['map50']:.4f}")
    print(f"  mAP50-95:  {summary['overall']['map50_95']:.4f}")
    print(f"  Saved:     {summary_path}, {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
