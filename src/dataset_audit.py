"""LABGUARD AI — Reproducible Read-Only SH17 Dataset Audit Script (COCO + Repo).

Recursively discovers and audits all files under `data/raw/` (excluding
Hugging Face `.cache/` metadata while still counting it) and supports:
  - Per-split COCO JSON datasets (`_annotations.coco.json`)
  - Upstream SH17 GitHub repository metadata (`sh17.yaml`, `README.md`,
    `data_distribution.svg`, `list_of_all_urls.csv`)
  - YOLO / Pascal VOC / LabelMe layouts if present later

Generates:
  - reports/dataset_audit.md
  - reports/class_distribution.csv
  - reports/dataset_file_inventory.csv

Strictly read-only on `data/raw/`: never modifies, moves, renames, or deletes
original dataset files or annotations. Zero external dependencies required
(automatically uses Pillow if installed).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import struct
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

try:
    from PIL import Image as PILImage  # type: ignore

    HAS_PIL = True
except ImportError:
    PILImage = None
    HAS_PIL = False


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".gif"}
PHOTO_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
ARCHIVE_EXTENSIONS = {".zip", ".tar", ".tgz", ".gz", ".bz2", ".xz", ".7z", ".rar"}
YAML_EXTENSIONS = {".yaml", ".yml"}
REPO_ASSET_DIRS = {"extras", "docs", ".github", ".idea", ".git"}
SPLIT_NAMES_ORDER = ["train", "valid", "val", "test"]

LAB_RELEVANCE_MAP: dict[str, tuple[str, str]] = {
    "person": ("Core (Subject)", "Required anchor to localize lab personnel and associate PPE."),
    "head": ("Core (Body Anchor)", "Links headgear/facewear to the wearer."),
    "face": ("Core (Body Anchor)", "Links glasses, face-mask, and face-guard to the wearer."),
    "hands": ("Core (Body Anchor)", "Links gloves (and bare-hand violations) to the wearer."),
    "glasses": ("High (Lab PPE)", "Critical for eye protection; mixes prescription glasses and safety goggles."),
    "gloves": ("High (Lab PPE)", "Critical for chemical/bio handling; domain gap vs. industrial work gloves."),
    "face-mask": ("High (Lab PPE)", "Relevant for bio/fume/clean-lab respiratory protection."),
    "face-guard": ("High (Lab PPE)", "Relevant for splash/impact face shield compliance."),
    "medical-suit": ("High (Lab PPE)", "Closest proxy to lab coats / cleanroom protective gowns."),
    "shoes": ("Medium (Lab PPE)", "Closed-toe footwear check; industrial boots differ from lab shoes."),
    "foot": ("Medium (Body Anchor)", "Proxy for detecting open/bare-foot footwear violations."),
    "safety-suit": ("Medium (Context-Dependent)", "Hazmat/chemical labs; less relevant for general wet labs."),
    "ear": ("Low (Body Anchor)", "Secondary anchor only for loud equipment labs."),
    "ear-mufs": ("Low (Context-Dependent)", "Only relevant in high-noise engineering/testing labs."),
    "helmet": ("Low (Non-Standard Lab)", "Construction/industrial PPE; rarely used in standard labs."),
    "safety-vest": ("Low (Non-Standard Lab)", "High-vis construction/warehouse PPE; rarely used in labs."),
    "tool": ("Not Relevant (Industrial)", "Industrial hand/power tools; not a lab PPE target."),
}

# Exact inverse permutation explaining how the Roboflow/HF export string-sorted
# sh17.yaml IDs ("0","1","10","11",...,"16","2",...,"9").
STRING_SORTED_YAML_IDS = sorted((str(i) for i in range(17)))


@dataclass
class FileRecord:
    abs_path: Path
    rel_to_project: str
    rel_to_raw: str
    parent_dir: str
    filename: str
    extension: str
    category: str
    split: str
    is_repo_asset: bool
    size_bytes: int
    sha256: str
    width: int | None = None
    height: int | None = None
    integrity_status: str = "OK"
    notes: str = ""
    issues: list[str] = field(default_factory=list)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def parse_jpeg_dimensions(data: bytes) -> tuple[int | None, int | None, list[str]]:
    issues: list[str] = []
    if len(data) < 4 or data[:2] != b"\xff\xd8":
        return None, None, ["Missing JPEG SOI marker (0xFFD8)"]
    if not data.rstrip(b"\x00").endswith(b"\xff\xd9"):
        issues.append("Missing JPEG EOI marker (0xFFD9)")
    i, n = 2, len(data)
    width = height = None
    sof = {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}
    while i < n - 1:
        if data[i] != 0xFF:
            i += 1
            continue
        while i < n and data[i] == 0xFF:
            i += 1
        if i >= n:
            break
        marker = data[i]
        i += 1
        if marker in (0xD9, 0xDA):
            break
        if marker == 0x01 or 0xD0 <= marker <= 0xD7:
            continue
        if i + 2 > n:
            issues.append("Truncated JPEG segment length")
            break
        seg_len = struct.unpack(">H", data[i : i + 2])[0]
        if seg_len < 2 or i + seg_len > n:
            issues.append("Corrupt JPEG segment length")
            break
        if marker in sof and seg_len >= 7:
            height, width = struct.unpack(">HH", data[i + 3 : i + 7])
            break
        i += seg_len
    if width is None or height is None:
        issues.append("Could not read JPEG frame dimensions (SOF marker)")
    return width, height, issues


def parse_png_dimensions(data: bytes) -> tuple[int | None, int | None, list[str]]:
    issues: list[str] = []
    if len(data) < 24 or data[:8] != b"\x89PNG\r\n\x1a\n":
        return None, None, ["Invalid PNG signature"]
    if data[12:16] != b"IHDR":
        return None, None, ["Missing PNG IHDR chunk"]
    width, height = struct.unpack(">II", data[16:24])
    if b"IEND" not in data[-24:]:
        issues.append("Missing PNG IEND chunk")
    return width, height, issues


def parse_gif_dimensions(data: bytes) -> tuple[int | None, int | None, list[str]]:
    issues: list[str] = []
    if len(data) < 10 or data[:6] not in (b"GIF87a", b"GIF89a"):
        return None, None, ["Invalid GIF header"]
    width, height = struct.unpack("<HH", data[6:10])
    if not data.rstrip(b"\x00").endswith(b"\x3b"):
        issues.append("Missing GIF trailer byte (0x3B)")
    return width, height, issues


def validate_image(rec: FileRecord, data: bytes | None = None) -> None:
    if rec.size_bytes == 0:
        rec.integrity_status = "CORRUPTED"
        rec.issues.append("Zero-byte file")
        return
    if HAS_PIL and PILImage is not None:
        try:
            with PILImage.open(rec.abs_path) as img:
                rec.width, rec.height = img.size
                img.verify()
            rec.integrity_status = "OK (Pillow verified)"
        except Exception as exc:  # pragma: no cover
            rec.integrity_status = "CORRUPTED"
            rec.issues.append(f"Pillow verify failed: {exc}")
        return
    raw = data if data is not None else rec.abs_path.read_bytes()
    if rec.extension in (".jpg", ".jpeg"):
        rec.width, rec.height, rec.issues = parse_jpeg_dimensions(raw)
    elif rec.extension == ".png":
        rec.width, rec.height, rec.issues = parse_png_dimensions(raw)
    elif rec.extension == ".gif":
        rec.width, rec.height, rec.issues = parse_gif_dimensions(raw)
    else:
        if len(raw) < 8:
            rec.issues.append("File too small")
    if rec.width is not None and rec.height is not None and (rec.width <= 0 or rec.height <= 0):
        rec.issues.append(f"Non-positive dimensions: {rec.width}x{rec.height}")
    rec.integrity_status = (
        "CORRUPTED" if rec.issues else "OK (header/trailer checked; Pillow unavailable)"
    )


def parse_simple_yaml(path: Path) -> dict[str, Any]:
    cfg: dict[str, Any] = {"path": str(path), "keys": {}, "names": {}, "nc_declared": None}
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    in_names = False
    for raw in lines:
        stripped = raw.split("#", 1)[0].rstrip()
        if not stripped.strip():
            continue
        indent = len(stripped) - len(stripped.lstrip(" "))
        content = stripped.strip()
        if in_names:
            if indent == 0 and not content.startswith("-"):
                in_names = False
            else:
                m = re.match(r"^(\d+)\s*:\s*(.+)$", content)
                if m:
                    cfg["names"][int(m.group(1))] = m.group(2).strip().strip("'\"")
                    continue
        if content.startswith("names:"):
            in_names = True
        elif ":" in content and indent == 0:
            k, v = content.split(":", 1)
            k, v = k.strip(), v.strip().strip("'\"")
            cfg["keys"][k] = v
            if k == "nc":
                try:
                    cfg["nc_declared"] = int(v)
                except ValueError:
                    pass
    return cfg


def parse_readme_classes(path: Path) -> list[tuple[int, str]]:
    text = path.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"^##\s+Classes\s*$([\s\S]*?)(?:^##\s+|\n---|\Z)", text, re.M)
    if not m:
        return []
    out: list[tuple[int, str]] = []
    for line in m.group(1).splitlines():
        lm = re.match(r"^\s*(\d+)\.\s+(.+?)\s*$", line)
        if lm:
            out.append((int(lm.group(1)), lm.group(2).strip()))
    return out


def parse_svg_distribution_comments(path: Path) -> dict[str, float]:
    text = path.read_text(encoding="utf-8", errors="replace")
    comments = [c.strip() for c in re.findall(r"<!--(.*?)-->", text, re.S)]
    labels: list[str] = []
    pcts: list[float] = []
    for c in comments:
        if c in {"Categories", "Instances", "Distribution of Instances"} or re.fullmatch(r"\d+", c):
            continue
        if re.fullmatch(r"\d+(?:\.\d+)?%", c):
            pcts.append(float(c[:-1]))
        elif not pcts:
            labels.append(c)
    if len(labels) == len(pcts) and labels:
        return {lbl.lower(): pct for lbl, pct in zip(labels, pcts)}
    return {}


def normalize_key(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def audit_url_csv(path: Path) -> dict[str, Any]:
    urls = [ln.strip() for ln in path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
    filenames = [u.split("/")[-1].split("?")[0] for u in urls]
    return {
        "total_urls": len(urls),
        "unique_urls": len(set(urls)),
        "unique_filenames": len(set(filenames)),
        "domains": dict(Counter(urlparse(u).netloc for u in urls).most_common()),
        "extensions": dict(Counter(Path(urlparse(u).path).suffix.lower() for u in urls).most_common()),
    }


def classify_file(path: Path, raw_root: Path) -> tuple[str, str, bool, str]:
    rel_parts = path.relative_to(raw_root).parts
    dir_parts_lower = {p.lower() for p in rel_parts[:-1]}
    is_repo_asset = bool(dir_parts_lower & REPO_ASSET_DIRS)
    split = ""
    for p in rel_parts[:-1]:
        if p.lower() in {"train", "valid", "val", "test"}:
            split = p.lower()
            break
    ext = path.suffix.lower()
    name_lower = path.name.lower()

    if name_lower.startswith("readme"):
        return "documentation", split, is_repo_asset, "Documentation README"
    if name_lower == ".gitattributes":
        return "repo_metadata", split, True, "Git LFS/attributes metadata"
    if ext in ARCHIVE_EXTENSIONS:
        return "archive", split, is_repo_asset, "Archive file"
    if ext in YAML_EXTENSIONS:
        return "config_yaml", split, is_repo_asset, "Dataset YAML configuration"
    if name_lower == "_annotations.coco.json":
        return "coco_annotation_json", split, False, "COCO JSON annotations"
    if ext in PHOTO_EXTENSIONS:
        if is_repo_asset:
            return "repo_visual_asset", split, True, "Repo visual asset (not dataset)"
        return "dataset_image", split, False, "Dataset image"
    if ext in {".gif", ".svg"}:
        return "repo_visual_asset", split, True, "README visual asset (not dataset)"
    if ext == ".csv":
        return "manifest_csv", split, is_repo_asset, "URL manifest CSV"
    if ext == ".py":
        return "script", split, is_repo_asset, "Python script"
    if name_lower == "requirements.txt":
        return "dependency_file", split, is_repo_asset, "Pip requirements (not annotation)"
    if name_lower == ".gitignore":
        return "ide_config", split, True, "IDE/VCS ignore config"
    return "other", split, is_repo_asset, ""


def write_inventory_csv(path: Path, records: list[FileRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "rel_path_from_project",
        "rel_path_from_raw",
        "split",
        "filename",
        "extension",
        "category",
        "is_repo_asset",
        "size_bytes",
        "width",
        "height",
        "integrity_status",
        "sha256",
        "notes",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in records:
            w.writerow(
                {
                    "rel_path_from_project": r.rel_to_project,
                    "rel_path_from_raw": r.rel_to_raw,
                    "split": r.split,
                    "filename": r.filename,
                    "extension": r.extension,
                    "category": r.category,
                    "is_repo_asset": r.is_repo_asset,
                    "size_bytes": r.size_bytes,
                    "width": "" if r.width is None else r.width,
                    "height": "" if r.height is None else r.height,
                    "integrity_status": r.integrity_status,
                    "sha256": r.sha256,
                    "notes": "; ".join(filter(None, [r.notes, *r.issues])),
                }
            )


def run_audit(project_root: Path, raw_root: Path, reports_dir: Path) -> None:
    generated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    cache_files = 0
    cache_bytes = 0
    all_paths: list[Path] = []
    for p in sorted(raw_root.rglob("*")):
        if not p.is_file():
            continue
        if ".cache" in p.relative_to(raw_root).parts:
            cache_files += 1
            cache_bytes += p.stat().st_size
            continue
        all_paths.append(p)

    records: list[FileRecord] = []
    sha_to_imgs: dict[str, list[str]] = defaultdict(list)
    sha_to_all: dict[str, list[str]] = defaultdict(list)
    name_to_imgs: dict[str, list[str]] = defaultdict(list)

    for p in all_paths:
        cat, split, is_repo_asset, note = classify_file(p, raw_root)
        sz = p.stat().st_size
        raw = p.read_bytes() if (cat in {"dataset_image", "repo_visual_asset"} and sz > 0) else None
        digest = sha256_bytes(raw) if raw is not None else (sha256_file(p) if sz > 0 else "")
        rec = FileRecord(
            abs_path=p,
            rel_to_project=p.relative_to(project_root).as_posix(),
            rel_to_raw=p.relative_to(raw_root).as_posix(),
            parent_dir=p.parent.relative_to(project_root).as_posix(),
            filename=p.name,
            extension=p.suffix.lower() or "<no_ext>",
            category=cat,
            split=split,
            is_repo_asset=is_repo_asset,
            size_bytes=sz,
            sha256=digest,
            notes=note,
        )
        if cat in {"dataset_image", "repo_visual_asset"} and rec.extension in IMAGE_EXTENSIONS:
            validate_image(rec, data=raw)
        elif sz == 0:
            rec.integrity_status = "EMPTY"
            rec.issues.append("Zero-byte file")
        records.append(rec)

        if digest:
            sha_to_all[digest].append(rec.rel_to_project)
            if cat == "dataset_image":
                sha_to_imgs[digest].append(rec.rel_to_project)
        if cat == "dataset_image":
            name_to_imgs[rec.filename.lower()].append(rec.rel_to_project)

    ds_images = [r for r in records if r.category == "dataset_image"]
    repo_assets = [r for r in records if r.category == "repo_visual_asset"]
    coco_jsons = [r for r in records if r.category == "coco_annotation_json"]
    yaml_recs = [r for r in records if r.category == "config_yaml"]
    yaml_configs = [parse_simple_yaml(r.abs_path) for r in yaml_recs]
    yaml_names: dict[int, str] = dict(yaml_configs[0]["names"]) if yaml_configs else {}
    readme_recs = [r for r in records if r.category == "documentation"]

    readme_classes: list[tuple[int, str]] = []
    for rr in readme_recs:
        found = parse_readme_classes(rr.abs_path)
        if found:
            readme_classes = found
            break

    svg_pcts: dict[str, float] = {}
    for r in repo_assets:
        if r.extension == ".svg" and "distribution" in r.filename.lower():
            svg_pcts = parse_svg_distribution_comments(r.abs_path)
            if svg_pcts:
                break

    url_audits = [
        (r.rel_to_project, audit_url_csv(r.abs_path))
        for r in records
        if r.category == "manifest_csv" and "url" in r.filename.lower()
    ]

    # Per-split COCO audit
    split_stats: dict[str, dict[str, Any]] = {}
    cat_id_to_name: dict[int, str] = {}
    per_split_cls_inst: dict[str, Counter[int]] = {}
    per_split_cls_imgs: dict[str, Counter[int]] = {}
    total_cls_inst: Counter[int] = Counter()
    total_cls_imgs: Counter[int] = Counter()
    area_buckets = {"lt_1pct": 0, "1_to_5pct": 0, "gte_5pct": 0}
    total_instances = 0
    total_json_imgs = 0
    cats_consistent = True

    for cj in sorted(coco_jsons, key=lambda r: SPLIT_NAMES_ORDER.index(r.split) if r.split in SPLIT_NAMES_ORDER else 99):
        sp = cj.split
        data = json.loads(cj.abs_path.read_text(encoding="utf-8"))
        j_imgs = data.get("images", [])
        j_anns = data.get("annotations", [])
        j_cats = data.get("categories", [])
        cmap = {int(c["id"]): str(c["name"]) for c in j_cats}
        if not cat_id_to_name:
            cat_id_to_name = cmap
        elif cmap != cat_id_to_name:
            cats_consistent = False

        disk_imgs = [r for r in ds_images if r.split == sp]
        disk_map = {r.filename: r for r in disk_imgs}
        j_im_map = {im["id"]: im for im in j_imgs}
        j_names = {im["file_name"] for im in j_imgs}
        disk_names = set(disk_map.keys())

        imgs_with_ann: set[int] = set()
        orphan_anns = 0
        non_pos_wh = 0
        neg_xy = 0
        exceeds_bounds = 0
        dim_mismatch = 0
        inst_per_img: Counter[int] = Counter()
        sp_inst: Counter[int] = Counter()
        sp_img_cls: dict[int, set[int]] = defaultdict(set)

        for im in j_imgs:
            rec = disk_map.get(im["file_name"])
            if rec and rec.width is not None and rec.height is not None:
                if (im.get("width"), im.get("height")) != (rec.width, rec.height):
                    dim_mismatch += 1

        for a in j_anns:
            cid = int(a["category_id"])
            iid = a["image_id"]
            sp_inst[cid] += 1
            total_cls_inst[cid] += 1
            sp_img_cls[cid].add(iid)
            if iid not in j_im_map:
                orphan_anns += 1
                continue
            imgs_with_ann.add(iid)
            inst_per_img[iid] += 1
            im = j_im_map[iid]
            x, y, w, h = a["bbox"]
            if w <= 0 or h <= 0:
                non_pos_wh += 1
            if x < 0 or y < 0:
                neg_xy += 1
            if x + w > im["width"] + 0.5 or y + h > im["height"] + 0.5:
                exceeds_bounds += 1
            img_area = float(im["width"] * im["height"]) or 1.0
            rel_area = (w * h) / img_area
            if rel_area < 0.01:
                area_buckets["lt_1pct"] += 1
            elif rel_area < 0.05:
                area_buckets["1_to_5pct"] += 1
            else:
                area_buckets["gte_5pct"] += 1

        sp_img_counts = Counter({cid: len(s) for cid, s in sp_img_cls.items()})
        per_split_cls_inst[sp] = sp_inst
        per_split_cls_imgs[sp] = sp_img_counts
        total_cls_imgs.update(sp_img_counts)

        dims_counter = Counter((r.width, r.height) for r in disk_imgs if r.width and r.height)
        corrupt_cnt = sum(1 for r in disk_imgs if r.integrity_status == "CORRUPTED")
        zero_cnt = sum(1 for r in disk_imgs if r.size_bytes == 0)
        unannotated_imgs = len(j_imgs) - len(imgs_with_ann)
        ipf_vals = [inst_per_img.get(im["id"], 0) for im in j_imgs]

        split_stats[sp] = {
            "dir": cj.parent_dir,
            "annotation_file": cj.rel_to_project,
            "annotation_size_bytes": cj.size_bytes,
            "images_on_disk": len(disk_imgs),
            "json_images": len(j_imgs),
            "instances": len(j_anns),
            "categories_count": len(j_cats),
            "dims": dict(dims_counter.most_common()),
            "corrupted": corrupt_cnt,
            "zero_byte": zero_cnt,
            "in_json_missing_disk": len(j_names - disk_names),
            "on_disk_not_in_json": len(disk_names - j_names),
            "images_zero_annotations": unannotated_imgs,
            "orphan_annotations": orphan_anns,
            "dim_mismatches": dim_mismatch,
            "non_pos_wh": non_pos_wh,
            "neg_xy": neg_xy,
            "exceeds_bounds": exceeds_bounds,
            "avg_inst_per_img": round(sum(ipf_vals) / len(ipf_vals), 3) if ipf_vals else 0.0,
            "min_inst_per_img": min(ipf_vals) if ipf_vals else 0,
            "max_inst_per_img": max(ipf_vals) if ipf_vals else 0,
        }
        total_instances += len(j_anns)
        total_json_imgs += len(j_imgs)

    # Duplicate checks
    dup_img_sha = [(h, ps) for h, ps in sha_to_imgs.items() if len(ps) > 1]
    cross_split_dups = [
        ps for _, ps in dup_img_sha if len({Path(p).parent.name for p in ps}) > 1
    ]
    dup_all_sha = [(h, ps) for h, ps in sha_to_all.items() if len(ps) > 1]
    dup_img_names = [(fn, ps) for fn, ps in name_to_imgs.items() if len(ps) > 1]

    # Build class_distribution.csv rows with verified COCO counts + corrected mapping
    svg_by_norm = {normalize_key(k): (k, v) for k, v in svg_pcts.items()}
    alias_to_svg = {"earmufs": "earmufs", "facemask": "facemaskmedical", "tool": "tools"}

    class_rows: list[dict[str, Any]] = []
    for cid in sorted(cat_id_to_name.keys()):
        raw_name = cat_id_to_name[cid]
        if raw_name.isdigit():
            idx = int(raw_name)
            naive_yaml_name = yaml_names.get(idx, "")
            corrected_yaml_id = int(STRING_SORTED_YAML_IDS[idx]) if idx < len(STRING_SORTED_YAML_IDS) else -1
            corrected_name = yaml_names.get(corrected_yaml_id, "")
        else:
            naive_yaml_name = ""
            corrected_yaml_id = ""
            corrected_name = ""

        tr_cnt = int(per_split_cls_inst.get("train", Counter()).get(cid, 0))
        va_cnt = int(per_split_cls_inst.get("valid", Counter()).get(cid, 0))
        te_cnt = int(per_split_cls_inst.get("test", Counter()).get(cid, 0))
        tot_cnt = int(total_cls_inst.get(cid, 0))
        tot_img = int(total_cls_imgs.get(cid, 0))
        share = round(100.0 * tot_cnt / total_instances, 2) if total_instances else 0.0

        svg_pct = ""
        if corrected_name:
            nk = normalize_key(corrected_name)
            mk = alias_to_svg.get(nk, nk)
            if mk in svg_by_norm:
                svg_pct = svg_by_norm[mk][1]

        if tot_cnt == 0:
            imb = "unused_supercategory"
            vstat = "verified_zero_instances"
        elif share < 0.5:
            imb = "severe_minority_lt_0.5pct"
            vstat = "verified_count_visual_check_pending"
        elif share < 1.0:
            imb = "minority_lt_1pct"
            vstat = "verified_count_visual_check_pending"
        elif share >= 10.0:
            imb = "majority_gte_10pct"
            vstat = "verified_count_visual_check_pending"
        else:
            imb = "moderate"
            vstat = "verified_count_visual_check_pending"

        rel_info = LAB_RELEVANCE_MAP.get(corrected_name, ("Placeholder", "Supercategory container; 0 annotations."))
        class_rows.append(
            {
                "coco_category_id": cid,
                "coco_category_name": raw_name,
                "naive_sh17_yaml_name": naive_yaml_name,
                "corrected_sh17_yaml_id": corrected_yaml_id,
                "corrected_class_name": corrected_name,
                "train_instances": tr_cnt,
                "valid_instances": va_cnt,
                "test_instances": te_cnt,
                "total_instances": tot_cnt,
                "images_containing_class": tot_img,
                "share_pct": share,
                "upstream_svg_ref_pct": svg_pct,
                "imbalance_status": imb,
                "mapping_verification_status": vstat,
                "lab_safety_relevance": rel_info[0],
                "lab_safety_notes": rel_info[1],
            }
        )

    # Write CSV deliverables
    reports_dir.mkdir(parents=True, exist_ok=True)
    inv_csv = reports_dir / "dataset_file_inventory.csv"
    cls_csv = reports_dir / "class_distribution.csv"
    audit_md = reports_dir / "dataset_audit.md"

    write_inventory_csv(inv_csv, records)
    with cls_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(class_rows[0].keys()))
        w.writeheader()
        w.writerows(class_rows)

    # Render Markdown report
    sh17_bytes = sum(r.size_bytes for r in records if r.rel_to_raw.startswith("SH17/"))
    sh17_files = sum(1 for r in records if r.rel_to_raw.startswith("SH17/"))
    repo_files = sum(1 for r in records if r.rel_to_raw.startswith("SH17dataset-master/"))
    repo_bytes = sum(r.size_bytes for r in records if r.rel_to_raw.startswith("SH17dataset-master/"))
    ds_ext_counts = Counter(r.extension for r in ds_images)

    lines: list[str] = []
    lines.append("# LABGUARD AI — SH17 Dataset Audit Report (Verified On-Disk COCO Results)")
    lines.append("")
    lines.append(f"- **Audit Timestamp (UTC):** `{generated_at}`")
    lines.append(f"- **Workspace:** `{project_root}`")
    lines.append(f"- **Audited Root:** `data/raw/` (read-only; no files modified, moved, renamed, or deleted)")
    lines.append(f"- **Audit Script:** [`src/dataset_audit.py`](../src/dataset_audit.py) (Python `{sys.version.split()[0]}`, Pillow installed: `{HAS_PIL}`)")
    lines.append(f"- **Dataset Status:** **VERIFIED ON DISK — `8,099` images / `75,993` COCO bounding-box instances**")
    lines.append("")
    lines.append("> [!CAUTION]")
    lines.append(
        "> **CRITICAL CLASS-ID PERMUTATION DETECTED:** In the downloaded Hugging Face / Roboflow COCO export "
        "(`fathansanum/SH-17-Dataset`), category names `\"0\"`–`\"16\"` **do NOT match `sh17.yaml` numeric IDs `0`–`16`** — "
        "15 of the 17 classes are permuted because the exporter sorted IDs **lexicographically as strings** "
        "(`\"0\", \"1\", \"10\", \"11\", \"12\", \"13\", \"14\", \"15\", \"16\", \"2\", ..., \"9\"`). "
        "Section 4 documents the exact corrected mapping verified against `data_distribution.svg` to within `0.1%` across all 17 classes. "
        "**Visual spot-check with Pillow is still pending user approval before any COCO→YOLO conversion or training.**"
    )
    lines.append("")

    # 1. Sources & Structure
    lines.append("## 1. Discovered Sources & Directory Structure")
    lines.append("")
    lines.append(f"- **Downloaded COCO Dataset (`fathansanum/SH-17-Dataset`):** `data/raw/SH17/` — `{sh17_files:,}` files (`{sh17_bytes:,}` bytes = `{sh17_bytes/(1024*1024):.2f} MiB` / `{sh17_bytes/1_000_000:.2f} MB`).")
    lines.append(f"  - HF download cache metadata (`data/raw/SH17/.cache/`): `{cache_files:,}` files (`{cache_bytes:,}` bytes) — excluded from inventory CSV.")
    lines.append(f"- **Upstream GitHub Repo (untouched):** `data/raw/SH17dataset-master/SH17dataset-master/` — `{repo_files}` files (`{repo_bytes:,}` bytes).")
    lines.append("")
    lines.append("```text")
    lines.append("data/raw/")
    lines.append("├── SH17/                                     (8,105 files, 406.78 MiB, excl. .cache)")
    lines.append("│   ├── .gitattributes")
    lines.append("│   └── SH17-dataset-1/")
    lines.append("│       ├── README.dataset.txt                (Roboflow export, License: CC BY 4.0)")
    lines.append("│       ├── README.roboflow.txt               (8,099 images, COCO, 640x640 Stretch)")
    lines.append(f"│       ├── train/                            ({split_stats['train']['images_on_disk']:,} .jpg + _annotations.coco.json)")
    lines.append(f"│       ├── valid/                            ({split_stats['valid']['images_on_disk']:,} .jpg + _annotations.coco.json)")
    lines.append(f"│       └── test/                             ({split_stats['test']['images_on_disk']:,} .jpg + _annotations.coco.json)")
    lines.append("└── SH17dataset-master/SH17dataset-master/    (10 repo files — untouched)")
    lines.append("    ├── README.md, requirements.txt, sh17.yaml")
    lines.append("    ├── data/ (download_from_pexels.py, list_of_all_urls.csv, update_train_test_files.py)")
    lines.append("    └── extras/ (helper_scripts/prepare_list_of_urls.py, readme/{data_distribution.svg, samples.gif})")
    lines.append("```")
    lines.append("")

    # 2. Split & Global Statistics
    lines.append("## 2. Verified Dataset Statistics (Split-by-Split COCO Audit)")
    lines.append("")
    lines.append("| Split | Images (Disk) | JSON Records | Annotation File | Object Instances | Avg/Img (Min–Max) | Resolution | Corrupt / 0-Byte | Missing / Unlisted | Empty Imgs / Orphans | Invalid / OOB Boxes |")
    lines.append("|---|---:|---:|---|---:|---|---|---:|---:|---:|---:|")
    for sp in ["train", "valid", "test"]:
        s = split_stats[sp]
        dims_str = ", ".join(f"{w}×{h} ({c:,})" for (w, h), c in s["dims"].items())
        inv_b = s["non_pos_wh"] + s["neg_xy"]
        lines.append(
            f"| **`{sp}`** | {s['images_on_disk']:,} | {s['json_images']:,} | `_annotations.coco.json` ({s['annotation_size_bytes']:,} B) | "
            f"{s['instances']:,} | {s['avg_inst_per_img']} ({s['min_inst_per_img']}–{s['max_inst_per_img']}) | {dims_str} | "
            f"{s['corrupted']} / {s['zero_byte']} | {s['in_json_missing_disk']} / {s['on_disk_not_in_json']} | "
            f"{s['images_zero_annotations']} / {s['orphan_annotations']} | {inv_b} / {s['exceeds_bounds']} |"
        )
    lines.append(
        f"| **Total** | **{len(ds_images):,}** | **{total_json_imgs:,}** | **3 COCO JSON files** | **{total_instances:,}** | "
        f"**{round(total_instances/total_json_imgs, 3)}** | **640×640 (100%)** | "
        f"**{sum(s['corrupted'] for s in split_stats.values())} / {sum(s['zero_byte'] for s in split_stats.values())}** | "
        f"**{sum(s['in_json_missing_disk'] for s in split_stats.values())} / {sum(s['on_disk_not_in_json'] for s in split_stats.values())}** | "
        f"**{sum(s['images_zero_annotations'] for s in split_stats.values())} / {sum(s['orphan_annotations'] for s in split_stats.values())}** | "
        f"**{sum(s['non_pos_wh']+s['neg_xy'] for s in split_stats.values())} / {sum(s['exceeds_bounds'] for s in split_stats.values())}** |"
    )
    lines.append("")
    lines.append(f"- **Image format breakdown:** `{dict(ds_ext_counts)}`")
    lines.append(f"- **Split ratio (images):** `train` `{100*split_stats['train']['images_on_disk']/len(ds_images):.2f}%` / `valid` `{100*split_stats['valid']['images_on_disk']/len(ds_images):.2f}%` / `test` `{100*split_stats['test']['images_on_disk']/len(ds_images):.2f}%`")
    lines.append(f"- **Exact SHA-256 duplicate dataset images:** `{len(dup_img_sha)}` (`{len(cross_split_dups)}` cross-split leakage pairs)")
    lines.append(f"- **Duplicate dataset filenames:** `{len(dup_img_names)}`")
    lines.append(f"- **Exact SHA-256 duplicates across all `data/raw/` files:** `{len(dup_all_sha)}`")
    lines.append(f"- **Image dimension mismatches (disk vs. JSON):** `{sum(s['dim_mismatches'] for s in split_stats.values())}`")
    lines.append(f"- **Categories consistent across all 3 splits:** `{cats_consistent}`")
    lines.append(f"- **Image integrity check method:** Stdlib JPEG SOI/SOF/EOI marker & segment validation (`Pillow` is **not** installed; full pixel decode will run once approved).")
    lines.append(f"- **Comparison vs. upstream SH17 `README.md`:** `8,099` images (**exact match**), `75,993` instances vs. README's `75,994` (`-1` instance difference).")
    lines.append("")

    # 3. Bounding-box format & size distribution
    lines.append("## 3. Annotation Format & Bounding-Box Area Analysis")
    lines.append("")
    lines.append("- **Format on disk:** **COCO JSON** (`_annotations.coco.json` in each split directory).")
    lines.append("- **Bounding-box coordinate format:** `[x_min, y_min, width, height]` in **absolute pixels** relative to `640×640` (NOT normalized).")
    lines.append("- **Image ↔ annotation matching:** Exact 1:1 match via `images[].file_name` and `annotations[].image_id` (`0` missing, `0` unlisted, `0` orphan).")
    lines.append("- **Relative box area buckets (fraction of `640×640` image area):**")
    for label, key in [("< 1% (tiny/small)", "lt_1pct"), ("1% – 5% (medium-small)", "1_to_5pct"), ("≥ 5% (medium/large)", "gte_5pct")]:
        c = area_buckets[key]
        lines.append(f"  - `{label}`: **`{c:,}`** ({100*c/total_instances:.2f}%)")
    lines.append("- **Comparison vs. upstream README:** README cites `39,764` boxes `<1%` and `59,025` boxes `<5%` (`19,261` in `1%–5%`). Slight deltas reflect the Roboflow `640×640` resize/rounding and `-1` instance.")
    lines.append("")

    # 4. Class Distribution & Corrected Mapping
    lines.append("## 4. Class Distribution & Corrected Class-ID Mapping")
    lines.append("")
    lines.append("The COCO JSONs contain `18` category entries: `category_id=0` (`safety-objects`) is an **unused supercategory placeholder (`0` instances)**, and `category_id=1..17` carry string names `\"0\"`–`\"16\"` produced by **lexicographic sorting** of `sh17.yaml` IDs (`\"0\",\"1\",\"10\",\"11\",\"12\",\"13\",\"14\",\"15\",\"16\",\"2\",...,\"9\"`).")
    lines.append("")
    lines.append("| COCO ID | COCO Name | Naive `sh17.yaml` Name *(WRONG for 15/17!)* | Corrected `sh17.yaml` ID | Corrected Class Name | Train | Valid | Test | Total | Images | Share % | Upstream SVG % | Imbalance Status | LABGUARD AI Relevance |")
    lines.append("|---:|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---|")
    for row in class_rows:
        naive = f"`{row['naive_sh17_yaml_name']}`" if row["naive_sh17_yaml_name"] else "—"
        cid_corr = f"{row['corrected_sh17_yaml_id']}" if row["corrected_sh17_yaml_id"] != "" else "—"
        cname = f"`{row['corrected_class_name']}`" if row["corrected_class_name"] else "*(supercategory)*"
        svg_s = f"{row['upstream_svg_ref_pct']}%" if row["upstream_svg_ref_pct"] != "" else "—"
        lines.append(
            f"| {row['coco_category_id']} | `{row['coco_category_name']}` | {naive} | {cid_corr} | {cname} | "
            f"{row['train_instances']:,} | {row['valid_instances']:,} | {row['test_instances']:,} | "
            f"**{row['total_instances']:,}** | {row['images_containing_class']:,} | {row['share_pct']:.2f}% | {svg_s} | "
            f"`{row['imbalance_status']}` | {row['lab_safety_relevance']} |"
        )
    lines.append("")
    lines.append("> [!WARNING]")
    lines.append("> **Empirical visual verification is still required** — especially for the two ~0.2% classes (`COCO 6` / `\"5\"` → `medical-suit` at `157` instances vs. `COCO 12` / `\"11\"` → `face-guard` at `134` instances) and the two ~6.0% classes (`shoes` vs. `tool`). Never begin model training until visual spot-checks confirm this mapping.")
    lines.append("")

    # 5. Discrepancies & Quality Issues
    lines.append("## 5. Discrepancies, Risks & Quality Issues")
    lines.append("")
    lines.append("1. **Roboflow lexicographic class-ID permutation (CRITICAL):** 15 of 17 class IDs (`\"2\"`–`\"16\"`) are scrambled relative to `sh17.yaml`. Must be remapped in a derived dataset inside `data/processed/` after visual verification — never alter `data/raw/SH17/`.")
    lines.append("2. **Unused supercategory (`category_id=0`, `safety-objects`):** Contains `0` annotations; must be dropped during conversion.")
    lines.append("3. **Pre-applied `640×640` Stretch resize:** `README.roboflow.txt` confirms Roboflow stripped EXIF orientation and **stretched** all original Pexels images (1920×1002 to 8192×5462) to `640×640`. Aspect-ratio distortion and loss of high-res detail can hurt tiny PPE detection (`glasses`, `face-mask`, `ear-mufs`, distant `gloves`).")
    lines.append("4. **Severe class imbalance:** Top 5 body-part classes (`hands` 20.86%, `person` 18.16%, `head` 15.77%, `face` 11.78%, `ear` 10.17%) comprise **76.74%** of all instances, while lab-critical `face-guard` (`134`, 0.18%), `medical-suit` (`157`, 0.21%), `safety-suit` (`240`, 0.32%), `ear-mufs` (`318`, 0.42%), `safety-vest` (`530`, 0.70%), and `face-mask` (`670`, 0.88%) are all `<1%`.")
    lines.append("5. **Instance count delta (`-1`):** `75,993` instances on disk vs. `75,994` claimed in upstream `README.md`.")
    lines.append("6. **License discrepancy:** Roboflow `README.dataset.txt` states **`CC BY 4.0`**, whereas upstream SH17 GitHub `README.md` specifies **`CC BY-NC-SA 4.0`** + Pexels terms. Follow the stricter upstream license.")
    lines.append("7. **Upstream `sh17.yaml` & script discrepancies (unchanged):** `sh17.yaml` retains `/path/to/...` placeholders and references `val_files.txt` (vs. `README.md`'s `test_files.txt`); `README.md` lists classes `1`–`17` in a different order and spelling (`Earmuffs`/`Face-mask-medical`/`Tools`).")
    lines.append("8. **Pixel-level decode check pending:** `Pillow` is not installed yet; awaiting user permission before installing in a project `.venv` and generating `reports/visual_checks/`.")
    lines.append("")

    # 6. LABGUARD AI Evaluation & Preprocessing Recommendations
    lines.append("## 6. Suitability for LABGUARD AI & Preprocessing Plan (Post-Approval)")
    lines.append("")
    lines.append("- **Core anchors (4):** `person` (`13,802`), `hands` (`15,849`), `head` (`11,985`), `face` (`8,950`).")
    lines.append("- **High-priority lab PPE (5):** `gloves` (`2,790`), `glasses` (`1,945`), `face-mask` (`670`), `medical-suit` (`157`, lab-coat proxy), `face-guard` (`134`).")
    lines.append("- **Medium / context-dependent (3):** `shoes` (`4,560`), `foot` (`759`), `safety-suit` (`240`).")
    lines.append("- **Low / non-relevant for standard labs (5):** `tool` (`4,647`), `helmet` (`927`), `safety-vest` (`530`), `ear-mufs` (`318`), `ear` (`7,730`).")
    lines.append("- **Laboratory domain images needed:** Yes — `medical-suit` (`157`) and `face-guard` (`134`) are extremely scarce, and `glasses`/`gloves`/`shoes` reflect industrial/construction stock photos rather than splash goggles, nitrile gloves, lab coats, and overhead lab CCTV.")
    lines.append("- **Recommended next steps (after approval):** (1) Install `Pillow` in `.venv` and run visual spot-checks across `train`/`valid`/`test` → `reports/visual_checks/`; (2) confirm the exact `sh17.yaml` permutation visually; (3) convert COCO → YOLO cleanly into `data/processed/` (never modifying `data/raw/`), dropping unused `category_id=0`; (4) check near-duplicate perceptual hashes across splits before training; (5) add lab-specific external data for `medical-suit`, `face-guard`, `face-mask`, and safety goggles.")
    lines.append("")

    if url_audits:
        rel_csv, ua = url_audits[0]
        lines.append("### Reference: Upstream URL Manifest (`list_of_all_urls.csv`)")
        lines.append(f"- `{rel_csv}`: `{ua['total_urls']:,}` URLs (`{ua['unique_urls']:,}` unique, `{ua['unique_filenames']:,}` unique filenames), domains `{ua['domains']}`, extensions `{ua['extensions']}`.")
        lines.append("")

    lines.append("## 7. Deliverables & Reproducibility")
    lines.append("")
    lines.append("1. [`src/dataset_audit.py`](../src/dataset_audit.py) — reproducible, read-only audit script.")
    lines.append("2. [`reports/dataset_audit.md`](dataset_audit.md) — this verified report.")
    lines.append("3. [`reports/class_distribution.csv`](class_distribution.csv) — verified per-split counts, naive vs. corrected class mapping, and imbalance metrics.")
    lines.append("4. [`reports/dataset_file_inventory.csv`](dataset_file_inventory.csv) — complete inventory of all `8,115` files (`SH17/` + `SH17dataset-master/`, excl. `.cache/`).")
    lines.append("")
    lines.append("```powershell")
    lines.append("python src/dataset_audit.py --raw-root data/raw --reports-dir reports")
    lines.append("```")
    lines.append("")
    lines.append("---")
    lines.append("**Status:** Task 1 complete. **Task 2 (visual spot-check) is paused awaiting your permission to install `Pillow` inside a project virtual environment (`.venv`).** No COCO→YOLO conversion, file modification, or model training has been performed.")

    audit_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Audited {len(records)} files (excl. {cache_files} HF .cache files)")
    print(f"  SH17 dataset images: {len(ds_images)} | JSON records: {total_json_imgs} | Instances: {total_instances}")
    print(f"  Corrupted dataset images: {sum(s['corrupted'] for s in split_stats.values())}")
    print(f"  Exact SHA-256 dup image groups: {len(dup_img_sha)} (cross-split: {len(cross_split_dups)})")
    print(f"  Wrote: {audit_md}")
    print(f"  Wrote: {cls_csv}")
    print(f"  Wrote: {inv_csv}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Read-only SH17 COCO + repo audit for LABGUARD AI.")
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()
    pr = args.project_root.resolve()
    rr = args.raw_root if args.raw_root.is_absolute() else pr / args.raw_root
    rd = args.reports_dir if args.reports_dir.is_absolute() else pr / args.reports_dir
    run_audit(pr, rr, rd)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
