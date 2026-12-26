"""LABGUARD AI — Reproducible YOLOv8n Baseline Training Script.

Supports both:
  - Full SH17 dataset training (recommended on GPU / Colab / Kaggle)
  - Stratified CPU-feasible baseline training (`--fraction` < 1.0) for machines
    without CUDA GPUs, keeping `valid` for model selection and leaving `test`
    STRICTLY UNTOUCHED until `src/evaluate.py` runs final evaluation.

Saves weights, configuration, logs, and metadata under `models/` and
`reports/training/`.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import yaml
from ultralytics import YOLO


def build_stratified_subset(
    full_data_dir: Path,
    subset_dir: Path,
    train_count: int,
    val_count: int,
    seed: int = 42,
) -> Path:
    """Builds a reproducible, class-balanced subset YAML using hardlinks/copies.

    Covers rare PPE classes first (`medical-suit`, `face-guard`, `safety-suit`,
    `ear-mufs`, `safety-vest`, `face-mask`) before sampling remaining images so
    minority classes are represented in CPU-budget training!
    Never touches `test/`.
    """
    if subset_dir.exists():
        shutil.rmtree(subset_dir)
    rng = random.Random(seed)
    rare_order = [4, 13, 15, 2, 16, 5, 10, 6, 8, 9]

    def sample_split(split: str, target_n: int) -> int:
        src_imgs = full_data_dir / split / "images"
        src_lbls = full_data_dir / split / "labels"
        dst_imgs = subset_dir / split / "images"
        dst_lbls = subset_dir / split / "labels"
        dst_imgs.mkdir(parents=True, exist_ok=True)
        dst_lbls.mkdir(parents=True, exist_ok=True)

        all_lbls = sorted(src_lbls.glob("*.txt"))
        if target_n >= len(all_lbls):
            selected = all_lbls
        else:
            by_cls: dict[int, list[Path]] = defaultdict(list)
            for lp in all_lbls:
                present = set()
                for ln in lp.read_text(encoding="utf-8").splitlines():
                    p = ln.strip().split()
                    if p:
                        present.add(int(p[0]))
                for c in present:
                    by_cls[c].append(lp)

            selected_set: set[Path] = set()
            # First guarantee representation of rare classes (up to 40 each for train, 15 for val)
            per_rare_cap = 40 if split == "train" else 15
            for c in rare_order:
                cands = list(by_cls.get(c, []))
                rng.shuffle(cands)
                added = 0
                for lp in cands:
                    if lp not in selected_set:
                        selected_set.add(lp)
                        added += 1
                    if added >= per_rare_cap or len(selected_set) >= target_n:
                        break
                if len(selected_set) >= target_n:
                    break

            remaining = [lp for lp in all_lbls if lp not in selected_set]
            rng.shuffle(remaining)
            for lp in remaining:
                if len(selected_set) >= target_n:
                    break
                selected_set.add(lp)
            selected = sorted(selected_set)

        for lp in selected:
            ip = src_imgs / (lp.stem + ".jpg")
            if not ip.exists():
                continue
            shutil.copy2(ip, dst_imgs / ip.name)
            shutil.copy2(lp, dst_lbls / lp.name)
        return len(selected)

    n_tr = sample_split("train", train_count)
    n_va = sample_split("valid", val_count)

    orig_yaml = yaml.safe_load((full_data_dir / "data.yaml").read_text(encoding="utf-8"))
    sub_yaml = {
        "path": subset_dir.resolve().as_posix(),
        "train": "train/images",
        "val": "valid/images",
        "test": (full_data_dir / "test" / "images").resolve().as_posix(),
        "nc": orig_yaml["nc"],
        "names": orig_yaml["names"],
    }
    yp = subset_dir / "data.yaml"
    yp.write_text(yaml.safe_dump(sub_yaml, sort_keys=False), encoding="utf-8")
    print(f"Prepared stratified subset: train={n_tr}, valid={n_va} -> {yp}")
    return yp


def main() -> int:
    parser = argparse.ArgumentParser(description="Train YOLOv8n baseline on SH17.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed/sh17_yolo"))
    parser.add_argument("--model", type=str, default="yolov8n.pt")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--train-limit", type=int, default=0, help="0 = full train split")
    parser.add_argument("--val-limit", type=int, default=0, help="0 = full valid split")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--project", type=Path, default=Path("reports/training"))
    parser.add_argument("--name", type=str, default="yolov8n_sh17_baseline")
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    args = parser.parse_args()

    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"Training device: {device} | CUDA available: {torch.cuda.is_available()}")

    if args.train_limit > 0 or args.val_limit > 0:
        subset_dir = Path("data/processed/sh17_yolo_cpu_subset")
        tr_lim = args.train_limit if args.train_limit > 0 else 5670
        va_lim = args.val_limit if args.val_limit > 0 else 1619
        data_yaml = build_stratified_subset(args.data_dir, subset_dir, tr_lim, va_lim, seed=args.seed)
        subset_mode = True
    else:
        data_yaml = args.data_dir / "data.yaml"
        subset_mode = False

    model = YOLO(args.model)
    started = datetime.now(timezone.utc)
    results = model.train(
        data=str(data_yaml.resolve()),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        workers=args.workers,
        seed=args.seed,
        amp=False if device == "cpu" else True,
        cache=False,
        plots=True,
        save=True,
        val=True,
        project=str(args.project.resolve()),
        name=args.name,
        exist_ok=True,
        patience=10,
        mosaic=0.5,
        hsv_s=0.3,
        hsv_v=0.3,
        hsv_h=0.01,
    )
    ended = datetime.now(timezone.utc)
    save_dir = Path(results.save_dir)

    args.models_dir.mkdir(parents=True, exist_ok=True)
    best_src = save_dir / "weights" / "best.pt"
    last_src = save_dir / "weights" / "last.pt"
    if best_src.exists():
        shutil.copy2(best_src, args.models_dir / "best.pt")
    if last_src.exists():
        shutil.copy2(last_src, args.models_dir / "last.pt")

    run_meta: dict[str, Any] = {
        "started_utc": started.isoformat(timespec="seconds"),
        "ended_utc": ended.isoformat(timespec="seconds"),
        "duration_sec": round((ended - started).total_seconds(), 1),
        "device": str(device),
        "base_weights": args.model,
        "data_yaml": str(data_yaml),
        "subset_mode": subset_mode,
        "train_limit": args.train_limit,
        "val_limit": args.val_limit,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "workers": args.workers,
        "seed": args.seed,
        "save_dir": str(save_dir),
        "best_weights": str(args.models_dir / "best.pt"),
        "last_weights": str(args.models_dir / "last.pt"),
        "test_split_used_during_training": False,
    }
    meta_path = args.models_dir / "training_metadata.json"
    meta_path.write_text(json.dumps(run_meta, indent=2), encoding="utf-8")
    print(f"Training complete in {run_meta['duration_sec']}s -> {args.models_dir / 'best.pt'}")
    print(f"Metadata saved -> {meta_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
