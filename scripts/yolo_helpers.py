"""
yolo_helpers.py
================
Pure helpers for working with YOLO-format labels and bounding boxes.

YOLO label file format (one detection per line):
    <class_id> <x_center> <y_center> <width> <height>
All coordinates are NORMALIZED to [0, 1] relative to the image size.

These helpers are deliberately framework-free (no torch / no ultralytics),
so they can run inside small Lambda functions or on a laptop.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Tuple

from PIL import Image

# A single YOLO detection as a tuple: (class_id, x_center, y_center, w, h) - all normalized
YoloBox = Tuple[int, float, float, float, float]

# A single pixel-space bounding box: (left, top, width, height)
PixelBox = Tuple[int, int, int, int]


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------
def read_image_size(img_path: Path) -> Tuple[int, int]:
    """Return (width, height) of an image without loading pixels into memory."""
    with Image.open(img_path) as im:
        return im.size  # PIL .size = (W, H)


def read_yolo_label(label_path: Path) -> List[YoloBox]:
    """
    Parse a YOLO `.txt` label file.

    - Missing files are treated as 'no objects' (returns []).
    - Empty or malformed lines are silently skipped.
    """
    if not label_path.exists():
        return []

    boxes: List[YoloBox] = []
    for raw in label_path.read_text().splitlines():
        parts = raw.strip().split()
        if len(parts) < 5:
            continue
        cls = int(float(parts[0]))
        x, y, w, h = map(float, parts[1:5])
        boxes.append((cls, x, y, w, h))
    return boxes


# ---------------------------------------------------------------------------
# Coordinate conversions
# ---------------------------------------------------------------------------
def yolo_to_pixel(box: YoloBox, img_w: int, img_h: int) -> PixelBox:
    """
    Convert a YOLO normalized (cx, cy, w, h) tuple into pixel-space
    (left, top, width, height) — the format SageMaker Ground Truth expects.
    """
    _cls, cx, cy, w, h = box
    pw = w * img_w
    ph = h * img_h
    left = max(0, int(round((cx * img_w) - pw / 2)))
    top  = max(0, int(round((cy * img_h) - ph / 2)))
    return left, top, int(round(pw)), int(round(ph))


def iter_image_files(folder: Path, exts: Iterable[str]) -> List[Path]:
    """Return a sorted list of images in `folder` whose suffix is in `exts`."""
    exts_lower = {e.lower() for e in exts}
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in exts_lower)
