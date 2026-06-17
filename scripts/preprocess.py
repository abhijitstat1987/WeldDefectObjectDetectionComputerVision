"""
preprocess.py
=================
STEP 3 of the pipeline -- "Data Preprocessing" block of the architecture diagram.

This script is the entry point for a **SageMaker Processing Job**.

Container mount points (set automatically by SageMaker Processing)
------------------------------------------------------------------
    /opt/ml/processing/input/data    -> raw images + labels (mirrors S3 raw zone)
    /opt/ml/processing/input/config  -> data.yaml + config.yaml
    /opt/ml/processing/output/train  -> cleaned train split   (uploaded to S3)
    /opt/ml/processing/output/valid  -> cleaned valid split   (uploaded to S3)
    /opt/ml/processing/output/test   -> cleaned test split    (uploaded to S3)
    /opt/ml/processing/output/       -> data.yaml referencing the above

Operations
----------
    1. Verify every image opens (drops corrupt files).
    2. Drop samples with missing or empty labels (when --drop-empty).
    3. Optionally downscale very large images so the long side <= --target-size
       (YOLO labels are normalized so they remain valid after resize).
    4. Re-emit a clean data.yaml pointing to the processed paths.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import List, Optional

import yaml
from PIL import Image, UnidentifiedImageError

# Dual-mode imports (see scripts/train.py for rationale).
try:
    from scripts.progress import pbar
    from scripts.utils import ensure_dir, get_logger
except ImportError:                                    # noqa: BLE001
    from progress import pbar                          # type: ignore
    from utils import ensure_dir, get_logger           # type: ignore

LOG = get_logger(__name__)

# SageMaker Processing standard mount points
INPUT_BASE  = Path("/opt/ml/processing/input/data")
CONFIG_BASE = Path("/opt/ml/processing/input/config")
OUTPUT_BASE = Path("/opt/ml/processing/output")

SPLITS   = ["train", "valid", "test"]
IMG_EXTS = {".jpg", ".jpeg", ".png"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _safe_open(p: Path) -> Optional[Image.Image]:
    """Return a verified Pillow image, or None if the file is corrupt."""
    try:
        Image.open(p).verify()              # cheap header check
        return Image.open(p)                # second open returns a usable handle
    except (UnidentifiedImageError, OSError) as e:
        LOG.warning("Bad image %s: %s", p, e)
        return None


def _maybe_downscale(im: Image.Image, target_size: int) -> Image.Image:
    """Downscale `im` so the long side <= target_size. No-op if already small."""
    if not target_size or max(im.size) <= target_size:
        return im.convert("RGB")
    scale = target_size / max(im.size)
    new   = (int(im.size[0] * scale), int(im.size[1] * scale))
    return im.convert("RGB").resize(new, Image.BILINEAR)


# ---------------------------------------------------------------------------
# Core processing of a single split
# ---------------------------------------------------------------------------
def process_split(split: str, target_size: int, drop_empty: bool) -> int:
    """Validate / clean / copy one split, return count kept."""
    src_images = INPUT_BASE / split / "images"
    src_labels = INPUT_BASE / split / "labels"
    dst_images = ensure_dir(OUTPUT_BASE / split / "images")
    dst_labels = ensure_dir(OUTPUT_BASE / split / "labels")

    if not src_images.exists():
        LOG.warning("Skipping missing split: %s", src_images)
        return 0

    files = [p for p in sorted(src_images.iterdir())
             if p.suffix.lower() in IMG_EXTS]

    kept = 0
    for img_path in pbar(files, total=len(files), desc=f"preprocess {split}"):
        lbl_path = src_labels / f"{img_path.stem}.txt"
        if drop_empty and (not lbl_path.exists() or lbl_path.stat().st_size == 0):
            continue

        im = _safe_open(img_path)
        if im is None:
            continue

        out_img = dst_images / img_path.name
        _maybe_downscale(im, target_size).save(out_img, quality=95)
        if lbl_path.exists():
            shutil.copyfile(lbl_path, dst_labels / lbl_path.name)
        kept += 1

    LOG.info("[%s] kept %d samples", split, kept)
    return kept


# ---------------------------------------------------------------------------
# data.yaml emission (so the training step can read absolute paths)
# ---------------------------------------------------------------------------
def emit_data_yaml(class_names: List[str]) -> None:
    out = {
        "train": "/opt/ml/processing/output/train/images",
        "val":   "/opt/ml/processing/output/valid/images",
        "test":  "/opt/ml/processing/output/test/images",
        "nc":    len(class_names),
        "names": class_names,
    }
    target = OUTPUT_BASE / "data.yaml"
    target.write_text(yaml.safe_dump(out, sort_keys=False), encoding="utf-8")
    LOG.info("Wrote %s", target)


def _resolve_class_names() -> List[str]:
    """Prefer data.yaml provided as a config input, else fall back to defaults."""
    data_yaml = CONFIG_BASE / "data.yaml"
    if data_yaml.exists():
        cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
        return list(cfg.get("names", ["Bad Weld", "Good Weld", "Defect"]))
    return ["Bad Weld", "Good Weld", "Defect"]


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--target-size", type=int, default=0,
        help="Long-side cap for downscaling (0 = keep original).",
    )
    parser.add_argument(
        "--drop-empty", action="store_true",
        help="Drop samples that have no .txt label or an empty one.",
    )
    args = parser.parse_args()

    class_names = _resolve_class_names()

    total = sum(process_split(s, args.target_size, args.drop_empty) for s in SPLITS)
    LOG.info("Total kept across all splits: %d", total)

    emit_data_yaml(class_names)


if __name__ == "__main__":
    main()
