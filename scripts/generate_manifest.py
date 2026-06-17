"""
generate_manifest.py
=====================
STEP 1 of the pipeline -- "Annotation" block of the architecture diagram.

What this script does
---------------------
For each split (train / valid / test) it walks the local YOLO label folder
and produces a SageMaker Ground Truth **augmented manifest** (JSON-Lines) where
each line describes one image plus its bounding boxes.

Why this format?
----------------
The augmented manifest is the standard SageMaker contract -- it is consumed
directly by:
    - SageMaker built-in Object Detection algorithm
    - SageMaker Ground Truth (so a human can correct labels later)
    - SageMaker Processing / Training jobs as a `manifest` input channel

Output (one line per image)
---------------------------
    {
      "source-ref": "s3://<bucket>/raw/train/images/<file>.jpg",
      "weld-defect": {
          "image_size":  [{"width": W, "height": H, "depth": 3}],
          "annotations": [{"class_id": 0, "left": x, "top": y, "width": w, "height": h}]
      },
      "weld-defect-metadata": {
          "objects":         [{"confidence": 1.0}],
          "class-map":       {"0": "Bad Weld", "1": "Good Weld", "2": "Defect"},
          "type":            "groundtruth/object-detection",
          "human-annotated": "yes",
          "creation-date":   "<ISO-8601 UTC>",
          "job-name":        "weld-defect"
      }
    }

Usage
-----
    python -m scripts.generate_manifest --split all
    python -m scripts.generate_manifest --split train --output-dir manifests
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict

from scripts.utils import ensure_dir, get_logger, load_config, s3_uri
from scripts.yolo_helpers import (
    iter_image_files,
    read_image_size,
    read_yolo_label,
    yolo_to_pixel,
)
from scripts.progress import pbar

LOG = get_logger(__name__)

# Stable identifier used as the manifest "job-name" and annotation key.
# The training container expects this key.
JOB_NAME = "weld-defect"


# ---------------------------------------------------------------------------
# STEP 1a - Build one manifest line from one (image, label) pair
# ---------------------------------------------------------------------------
def build_manifest_line(
    img_path: Path,
    label_path: Path,
    s3_image_uri: str,
    class_map: Dict[int, str],
) -> Dict:
    """Convert one YOLO sample to the GT augmented-manifest schema."""
    img_w, img_h = read_image_size(img_path)
    yolo_boxes   = read_yolo_label(label_path)

    annotations, objects = [], []
    for box in yolo_boxes:
        left, top, w, h = yolo_to_pixel(box, img_w, img_h)
        annotations.append(
            {"class_id": box[0], "left": left, "top": top, "width": w, "height": h}
        )
        # confidence=1.0 because labels come from human / Roboflow ground truth
        objects.append({"confidence": 1.0})

    return {
        "source-ref": s3_image_uri,
        JOB_NAME: {
            "image_size":  [{"width": img_w, "height": img_h, "depth": 3}],
            "annotations": annotations,
        },
        f"{JOB_NAME}-metadata": {
            "objects":         objects,
            "class-map":       {str(k): v for k, v in class_map.items()},
            "type":            "groundtruth/object-detection",
            "human-annotated": "yes",
            "creation-date":   datetime.now(timezone.utc).isoformat(),
            "job-name":        JOB_NAME,
        },
    }


# ---------------------------------------------------------------------------
# STEP 1b - Process one split end-to-end and write the .manifest file
# ---------------------------------------------------------------------------
def generate_for_split(split: str, cfg: dict, out_dir: Path) -> Path:
    """Walk a split folder, emit one JSONL manifest covering every image found."""
    ds         = cfg["dataset"]
    bucket     = cfg["aws"]["s3"]["bucket"]
    raw_prefix = cfg["aws"]["s3"]["prefix_raw"]
    classes    = {i: name for i, name in enumerate(ds["classes"])}

    images_dir = Path(ds["root"]) / ds[f"{split}_images"]
    labels_dir = Path(ds["root"]) / ds[f"{split}_labels"]

    if not images_dir.exists():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")

    out_file = out_dir / f"{split}.manifest"
    written = skipped = 0

    images = iter_image_files(images_dir, ds["image_ext"])

    # Stream line-by-line so memory stays flat regardless of dataset size.
    with out_file.open("w", encoding="utf-8") as f:
        for img in pbar(images, total=len(images), desc=f"manifest {split}"):
            label = labels_dir / f"{img.stem}.txt"
            try:
                s3_img = s3_uri(bucket, raw_prefix, f"{split}/images", img.name)
                line   = build_manifest_line(img, label, s3_img, classes)
                f.write(json.dumps(line) + "\n")
                written += 1
            except Exception as exc:                          # noqa: BLE001
                LOG.warning("Skipping %s: %s", img.name, exc)
                skipped += 1

    LOG.info("[%s] wrote %d records (skipped %d)  ->  %s",
             split, written, skipped, out_file)
    return out_file


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["train", "val", "test", "all"], default="all")
    parser.add_argument("--output-dir", default="manifests")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    cfg     = load_config(args.config)
    out_dir = ensure_dir(args.output_dir)
    splits  = ["train", "val", "test"] if args.split == "all" else [args.split]

    for split in splits:
        generate_for_split(split, cfg, out_dir)


if __name__ == "__main__":
    main()
