"""LABGUARD AI — Task 2: Pixel-Decode Integrity Check & Visual Spot-Check.

Uses Pillow (installed in project `.venv/` ONLY) to:
  1. Fully pixel-decode all 8,099 dataset images under `data/raw/SH17/SH17-dataset-1/`.
  2. Flag corrupt/truncated images, mode anomalies, and unusual COCO bounding boxes.
  3. Generate representative full-image samples from `train`, `valid`, and `test`.
  4. Generate high-clarity per-class verification contact sheets covering ALL 17
     populated COCO categories (`id` 1..17), including dedicated comparison sheets
     for `COCO 6 ("5") vs COCO 12 ("11")` (`medical-suit` vs `face-guard`) and
     `COCO 7 ("6") vs COCO 15 ("14")` (`shoes` vs `tool`).

Strictly read-only with respect to `data/raw/`. Does NOT convert COCO to YOLO.
"""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

DATASET_ROOT = Path("data/raw/SH17/SH17-dataset-1")
OUT_DIR = Path("reports/visual_checks")
SPLITS = ["train", "valid", "test"]
RNG_SEED = 42

SH17_YAML_NAMES = {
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

STRING_SORTED_IDS = sorted((str(i) for i in range(17)))


def proposed_mapping(raw_name: str) -> tuple[int | None, str]:
    if not raw_name.isdigit():
        return None, "supercategory"
    idx = int(raw_name)
    corr_id = int(STRING_SORTED_IDS[idx])
    return corr_id, SH17_YAML_NAMES[corr_id]


PALETTE = [
    (255, 65, 54),
    (46, 204, 64),
    (0, 116, 217),
    (255, 133, 27),
    (177, 13, 201),
    (57, 204, 204),
    (255, 220, 0),
    (240, 18, 190),
    (1, 255, 112),
    (255, 100, 150),
    (100, 200, 255),
    (200, 255, 100),
    (255, 180, 100),
    (160, 120, 255),
    (0, 200, 150),
    (255, 90, 90),
    (120, 170, 255),
]


def load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for candidate in (
        r"C:\Windows\Fonts\consolab.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arial.ttf",
    ):
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size)
            except OSError:
                pass
    return ImageFont.load_default()


def pixel_decode_all() -> dict[str, Any]:
    results: dict[str, Any] = {
        "total_checked": 0,
        "ok": 0,
        "corrupted": [],
        "modes": Counter(),
        "sizes": Counter(),
        "exif_present": 0,
        "by_split": {},
    }
    for sp in SPLITS:
        sdir = DATASET_ROOT / sp
        imgs = sorted(p for p in sdir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        sp_ok = 0
        sp_bad = []
        for p in imgs:
            results["total_checked"] += 1
            try:
                with Image.open(p) as im:
                    im.load()  # Full pixel decode
                    results["modes"][im.mode] += 1
                    results["sizes"][f"{im.size[0]}x{im.size[1]}"] += 1
                    exif = im.getexif()
                    if exif and len(exif) > 0:
                        results["exif_present"] += 1
                results["ok"] += 1
                sp_ok += 1
            except Exception as exc:
                entry = {"file": f"{sp}/{p.name}", "error": f"{type(exc).__name__}: {exc}"}
                results["corrupted"].append(entry)
                sp_bad.append(entry)
        results["by_split"][sp] = {"checked": len(imgs), "ok": sp_ok, "corrupted": len(sp_bad)}
    results["modes"] = dict(results["modes"])
    results["sizes"] = dict(results["sizes"])
    return results


def load_annotations() -> tuple[dict[int, str], dict[str, dict[int, dict[str, Any]]], dict[int, list[dict[str, Any]]], dict[str, Any]]:
    cat_map: dict[int, str] = {}
    images_by_split: dict[str, dict[int, dict[str, Any]]] = {}
    anns_by_cat: dict[int, list[dict[str, Any]]] = defaultdict(list)
    unusual: dict[str, Any] = {
        "tiny_lt_4px": [],
        "extreme_aspect_gt_10": [],
        "full_frame_gt_98pct": [],
        "negative_or_zero_wh": [],
        "total_annotations": 0,
    }
    for sp in SPLITS:
        data = json.loads((DATASET_ROOT / sp / "_annotations.coco.json").read_text(encoding="utf-8"))
        if not cat_map:
            cat_map = {int(c["id"]): str(c["name"]) for c in data["categories"]}
        im_map: dict[int, dict[str, Any]] = {}
        for im in data["images"]:
            im_entry = dict(im)
            im_entry["split"] = sp
            im_entry["anns"] = []
            im_map[im["id"]] = im_entry
        for a in data["annotations"]:
            unusual["total_annotations"] += 1
            im = im_map[a["image_id"]]
            im["anns"].append(a)
            x, y, w, h = a["bbox"]
            cid = int(a["category_id"])
            anns_by_cat[cid].append({"split": sp, "image": im, "ann": a})
            if w <= 0 or h <= 0:
                unusual["negative_or_zero_wh"].append((sp, im["file_name"], cid, a["bbox"]))
            else:
                if w < 4 or h < 4:
                    unusual["tiny_lt_4px"].append({"split": sp, "file": im["file_name"], "coco_id": cid, "bbox": a["bbox"]})
                ar = max(w / h, h / w)
                if ar > 10.0:
                    unusual["extreme_aspect_gt_10"].append({"split": sp, "file": im["file_name"], "coco_id": cid, "bbox": a["bbox"], "aspect": round(ar, 2)})
                area_frac = (w * h) / float(im["width"] * im["height"])
                if area_frac > 0.98:
                    unusual["full_frame_gt_98pct"].append({"split": sp, "file": im["file_name"], "coco_id": cid, "bbox": a["bbox"], "area_pct": round(100 * area_frac, 2)})
        images_by_split[sp] = im_map
    return cat_map, images_by_split, anns_by_cat, unusual


def draw_split_sample(im_entry: dict[str, Any], cat_map: dict[int, str], out_path: Path) -> None:
    sp = im_entry["split"]
    src = DATASET_ROOT / sp / im_entry["file_name"]
    img = Image.open(src).convert("RGB")
    draw = ImageDraw.Draw(img)
    font = load_font(12)
    legend_font = load_font(13)

    present_cids = sorted({int(a["category_id"]) for a in im_entry["anns"]})
    for a in im_entry["anns"]:
        cid = int(a["category_id"])
        raw_name = cat_map[cid]
        _, corr_name = proposed_mapping(raw_name)
        color = PALETTE[(cid - 1) % len(PALETTE)]
        x, y, w, h = a["bbox"]
        draw.rectangle([x, y, x + w, y + h], outline=color, width=2)
        tag = f"{cid}:{raw_name}->{corr_name}"
        tb = draw.textbbox((0, 0), tag, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        ty = max(0, y - th - 2)
        draw.rectangle([x, ty, x + tw + 4, ty + th + 2], fill=color)
        draw.text((x + 2, ty + 1), tag, fill=(0, 0, 0), font=font)

    # Add header strip with metadata
    header_h = 46
    canvas = Image.new("RGB", (img.width, img.height + header_h), (24, 26, 32))
    canvas.paste(img, (0, header_h))
    cd = ImageDraw.Draw(canvas)
    title = f"SPLIT: {sp.upper()} | {im_entry['file_name'][:48]}... | {len(im_entry['anns'])} boxes"
    cd.text((8, 6), title, fill=(255, 255, 255), font=legend_font)
    sub = "Classes: " + ", ".join(f"{c}->'{cat_map[c]}'({proposed_mapping(cat_map[c])[1]})" for c in present_cids)
    cd.text((8, 25), sub[:110], fill=(200, 220, 255), font=load_font(11))
    canvas.save(out_path)


def render_crop_tile(
    item: dict[str, Any],
    cat_map: dict[int, str],
    tile_w: int = 340,
    tile_h: int = 320,
) -> Image.Image:
    sp = item["split"]
    im_entry = item["image"]
    ann = item["ann"]
    cid = int(ann["category_id"])
    raw_name = cat_map[cid]
    corr_id, corr_name = proposed_mapping(raw_name)
    x, y, w, h = ann["bbox"]

    img = Image.open(DATASET_ROOT / sp / im_entry["file_name"]).convert("RGB")
    # Generous context around target bbox for clear visual identification
    pad = max(36, int(0.85 * max(w, h)))
    cx1 = max(0, int(x - pad))
    cy1 = max(0, int(y - pad))
    cx2 = min(img.width, int(x + w + pad))
    cy2 = min(img.height, int(y + h + pad))
    crop = img.crop((cx1, cy1, cx2, cy2))

    # Resize crop to fit inside tile below header
    header_h = 44
    body_h = tile_h - header_h
    cw, ch = crop.size
    scale = min(tile_w / cw, body_h / ch)
    nw, nh = max(1, int(cw * scale)), max(1, int(ch * scale))
    crop_resized = crop.resize((nw, nh), Image.Resampling.LANCZOS)

    tile = Image.new("RGB", (tile_w, tile_h), (28, 30, 36))
    ox = (tile_w - nw) // 2
    oy = header_h + (body_h - nh) // 2
    tile.paste(crop_resized, (ox, oy))

    draw = ImageDraw.Draw(tile)
    bx1 = ox + (x - cx1) * scale
    by1 = oy + (y - cy1) * scale
    bx2 = ox + (x + w - cx1) * scale
    by2 = oy + (y + h - cy1) * scale
    draw.rectangle([bx1, by1, bx2, by2], outline=(255, 50, 50), width=3)
    draw.rectangle([bx1 - 1, by1 - 1, bx2 + 1, by2 + 1], outline=(255, 255, 0), width=1)

    f1 = load_font(13)
    f2 = load_font(11)
    draw.rectangle([0, 0, tile_w, header_h], fill=(20, 22, 28))
    draw.text((6, 4), f"COCO {cid} (\"{raw_name}\") -> {corr_id}:{corr_name}", fill=(255, 230, 80), font=f1)
    draw.text((6, 23), f"{sp} | bbox=({x:.0f},{y:.0f},{w:.0f},{h:.0f}) px", fill=(210, 220, 235), font=f2)
    draw.rectangle([0, 0, tile_w - 1, tile_h - 1], outline=(80, 85, 95), width=1)
    return tile


def pick_clear_examples(items: list[dict[str, Any]], k: int, rng: random.Random) -> list[dict[str, Any]]:
    # Prefer distinct images with clearly visible boxes (area >= 400 px^2)
    good = [it for it in items if it["ann"]["bbox"][2] * it["ann"]["bbox"][3] >= 900]
    pool = good if len(good) >= k else [it for it in items if it["ann"]["bbox"][2] * it["ann"]["bbox"][3] >= 250]
    if len(pool) < k:
        pool = items
    shuffled = list(pool)
    rng.shuffle(shuffled)
    chosen: list[dict[str, Any]] = []
    seen_files: set[str] = set()
    for it in shuffled:
        fn = it["image"]["file_name"]
        if fn in seen_files:
            continue
        seen_files.add(fn)
        chosen.append(it)
        if len(chosen) == k:
            break
    if len(chosen) < k:
        for it in shuffled:
            if it not in chosen:
                chosen.append(it)
                if len(chosen) == k:
                    break
    return chosen


def save_sheet(rows_of_tiles: list[tuple[str, list[Image.Image]]], title: str, out_path: Path) -> None:
    if not rows_of_tiles:
        return
    tile_w, tile_h = rows_of_tiles[0][1][0].size
    cols = max(len(t) for _, t in rows_of_tiles)
    top_h = 40
    row_lbl_h = 26
    sheet_w = cols * tile_w
    sheet_h = top_h + sum(row_lbl_h + tile_h for _ in rows_of_tiles)
    sheet = Image.new("RGB", (sheet_w, sheet_h), (16, 18, 22))
    draw = ImageDraw.Draw(sheet)
    draw.text((12, 10), title, fill=(255, 255, 255), font=load_font(18))

    y = top_h
    for label, tiles in rows_of_tiles:
        draw.rectangle([0, y, sheet_w, y + row_lbl_h], fill=(42, 48, 62))
        draw.text((10, y + 5), label, fill=(170, 235, 255), font=load_font(14))
        y += row_lbl_h
        for i, tile in enumerate(tiles):
            sheet.paste(tile, (i * tile_w, y))
        y += tile_h
    sheet.save(out_path)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(RNG_SEED)

    print("1) Running full pixel-decoding integrity check on all 8,099 images...")
    decode = pixel_decode_all()
    print(f"   Checked: {decode['total_checked']} | OK: {decode['ok']} | Corrupted: {len(decode['corrupted'])}")
    print(f"   Modes: {decode['modes']} | Sizes: {decode['sizes']} | EXIF remaining: {decode['exif_present']}")

    print("2) Loading original COCO annotations...")
    cat_map, images_by_split, anns_by_cat, unusual = load_annotations()

    print("3) Saving representative full-frame samples from train, valid, test...")
    split_samples_info: dict[str, list[dict[str, Any]]] = {}
    for sp in SPLITS:
        # Pick 1 moderate-density (4-10 boxes) and 1 richer-density (11-22 boxes) image
        entries = list(images_by_split[sp].values())
        moderate = [e for e in entries if 4 <= len(e["anns"]) <= 10]
        rich = [e for e in entries if 11 <= len(e["anns"]) <= 22]
        picks = [rng.choice(moderate), rng.choice(rich)]
        split_samples_info[sp] = []
        for idx, entry in enumerate(picks, start=1):
            out = OUT_DIR / f"split_{sp}_{idx:02d}.png"
            draw_split_sample(entry, cat_map, out)
            split_samples_info[sp].append(
                {
                    "output_file": out.as_posix(),
                    "source_file": f"{sp}/{entry['file_name']}",
                    "num_boxes": len(entry["anns"]),
                }
            )

    print("4) Generating per-class contact sheets for ALL 17 populated COCO categories...")
    sampled_manifest: dict[str, list[str]] = {}

    def build_group_sheet(cids: list[int], k: int, title: str, filename: str, tw: int = 330, th: int = 300) -> None:
        rows = []
        for cid in cids:
            raw_name = cat_map[cid]
            corr_id, corr_name = proposed_mapping(raw_name)
            picks = pick_clear_examples(anns_by_cat[cid], k, rng)
            sampled_manifest[f"COCO_{cid}_raw_{raw_name}"] = [
                f"{p['split']}/{p['image']['file_name']}" for p in picks
            ]
            tiles = [render_crop_tile(p, cat_map, tile_w=tw, tile_h=th) for p in picks]
            lbl = f"COCO id={cid} | raw name=\"{raw_name}\" | proposed sh17.yaml={corr_id}:'{corr_name}' | total={len(anns_by_cat[cid]):,} instances"
            rows.append((lbl, tiles))
        save_sheet(rows, title, OUT_DIR / filename)

    # Dedicated close-up pair sheets (6 examples each!)
    build_group_sheet(
        [6, 12],
        k=6,
        title="PAIR CHECK: COCO 6 ('5' -> medical-suit?) vs COCO 12 ('11' -> face-guard?)",
        filename="verify_pair_medical_suit_vs_face_guard.png",
        tw=290,
        th=290,
    )
    build_group_sheet(
        [7, 15],
        k=6,
        title="PAIR CHECK: COCO 7 ('6' -> shoes?) vs COCO 15 ('14' -> tool?)",
        filename="verify_pair_shoes_vs_tool.png",
        tw=290,
        th=290,
    )
    # Remaining 13 classes across 3 clean sheets (4 examples each)
    build_group_sheet([1, 2, 3, 4, 5], 4, "CLASS CHECK BATCH 1: COCO 1..5 ('0'..'4')", "verify_classes_batch1.png")
    build_group_sheet([8, 9, 10, 11], 4, "CLASS CHECK BATCH 2: COCO 8..11 ('7'..'10')", "verify_classes_batch2.png")
    build_group_sheet([13, 14, 16, 17], 4, "CLASS CHECK BATCH 3: COCO 13, 14, 16, 17 ('12','13','15','16')", "verify_classes_batch3.png")

    summary = {
        "pixel_decode": decode,
        "unusual_bboxes_counts": {
            "total_annotations": unusual["total_annotations"],
            "negative_or_zero_wh": len(unusual["negative_or_zero_wh"]),
            "tiny_lt_4px": len(unusual["tiny_lt_4px"]),
            "extreme_aspect_gt_10": len(unusual["extreme_aspect_gt_10"]),
            "full_frame_gt_98pct": len(unusual["full_frame_gt_98pct"]),
        },
        "unusual_bboxes_samples": {
            "tiny_lt_4px": unusual["tiny_lt_4px"][:10],
            "extreme_aspect_gt_10": unusual["extreme_aspect_gt_10"][:10],
            "full_frame_gt_98pct": unusual["full_frame_gt_98pct"][:10],
        },
        "split_samples": split_samples_info,
        "sampled_class_files": sampled_manifest,
    }
    (OUT_DIR / "visual_check_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"5) Done! Outputs saved under {OUT_DIR}")
    print("   Unusual bbox summary:", summary["unusual_bboxes_counts"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
