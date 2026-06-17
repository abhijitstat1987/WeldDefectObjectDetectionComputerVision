"""
upload_to_s3.py
=================
STEP 2 of the pipeline -- "Data Ingestion" block.

Uploads:
    - images and labels for every split  (train/valid/test)
    - the manifest files produced by `generate_manifest.py`
    - data.yaml

S3 layout produced
------------------
    s3://<bucket>/raw/train/images/...
    s3://<bucket>/raw/train/labels/...
    s3://<bucket>/raw/valid/...
    s3://<bucket>/raw/test/...
    s3://<bucket>/raw/data.yaml
    s3://<bucket>/manifests/train.manifest
    s3://<bucket>/manifests/val.manifest
    s3://<bucket>/manifests/test.manifest

Usage
-----
    python -m scripts.upload_to_s3                 # uploads everything
    python -m scripts.upload_to_s3 --only manifests
    python -m scripts.upload_to_s3 --only images
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, List, Tuple

from scripts.aws_helpers import ensure_bucket, s3_client, upload_files_parallel
from scripts.utils import get_logger, load_config

LOG = get_logger(__name__)


# ---------------------------------------------------------------------------
# Helpers - build (local_path, s3_key) tuples
# ---------------------------------------------------------------------------
def _iter_files(root: Path, exts: Iterable[str] | None = None) -> List[Path]:
    """Return every file under `root`, optionally filtered by suffix."""
    files = [p for p in root.rglob("*") if p.is_file()]
    if exts:
        wanted = {e.lower() for e in exts}
        files = [p for p in files if p.suffix.lower() in wanted]
    return files


def _build_split_pairs(
    local_split_dir: Path, prefix_raw: str, split_remote: str
) -> List[Tuple[Path, str]]:
    """Build upload pairs for one split (images + labels)."""
    pairs: List[Tuple[Path, str]] = []
    for sub in ("images", "labels"):
        sub_dir = local_split_dir / sub
        if not sub_dir.exists():
            continue
        for f in _iter_files(sub_dir):
            key = f"{prefix_raw.rstrip('/')}/{split_remote}/{sub}/{f.name}"
            pairs.append((f, key))
    return pairs


# ---------------------------------------------------------------------------
# Public upload steps
# ---------------------------------------------------------------------------
def upload_split(s3, bucket: str, prefix_raw: str,
                 local_split: str, split_remote: str) -> None:
    local_dir = Path(local_split)
    if not local_dir.exists():
        LOG.warning("Skipping missing split: %s", local_dir)
        return
    pairs = _build_split_pairs(local_dir, prefix_raw, split_remote)
    LOG.info("Uploading %d files for split '%s' -> s3://%s/%s%s",
             len(pairs), split_remote, bucket, prefix_raw, split_remote)
    upload_files_parallel(s3, bucket, pairs, desc=f"upload {split_remote}")


def upload_manifests(s3, bucket: str, prefix_manifest: str,
                     manifests_dir: str) -> None:
    folder = Path(manifests_dir)
    if not folder.exists():
        LOG.warning("Manifests directory not found: %s", folder)
        return
    pairs = [
        (f, f"{prefix_manifest.rstrip('/')}/{f.name}")
        for f in folder.glob("*.manifest")
    ]
    upload_files_parallel(s3, bucket, pairs, desc="upload manifests")


def upload_data_yaml(s3, bucket: str, prefix_raw: str, data_yaml: str) -> None:
    f = Path(data_yaml)
    if not f.exists():
        LOG.warning("data.yaml not found: %s", f)
        return
    key = f"{prefix_raw.rstrip('/')}/data.yaml"
    s3.upload_file(str(f), bucket, key)
    LOG.info("Uploaded %s", key)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only",
        choices=["all", "images", "manifests", "data_yaml"],
        default="all",
    )
    parser.add_argument("--manifests-dir", default="manifests")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    cfg    = load_config(args.config)
    region = cfg["aws"]["region"]
    bucket = cfg["aws"]["s3"]["bucket"]

    # STEP 2a -- create the bucket if needed (encrypted, versioned).
    s3 = s3_client(region)
    ensure_bucket(s3, bucket, region)

    raw_prefix      = cfg["aws"]["s3"]["prefix_raw"]
    manifest_prefix = cfg["aws"]["s3"]["prefix_manifest"]

    # STEP 2b -- raw images + labels
    if args.only in ("all", "images"):
        upload_split(s3, bucket, raw_prefix, "train", "train")
        upload_split(s3, bucket, raw_prefix, "valid", "valid")
        upload_split(s3, bucket, raw_prefix, "test",  "test")

    # STEP 2c -- manifests
    if args.only in ("all", "manifests"):
        upload_manifests(s3, bucket, manifest_prefix, args.manifests_dir)

    # STEP 2d -- data.yaml
    if args.only in ("all", "data_yaml"):
        upload_data_yaml(s3, bucket, raw_prefix, cfg["dataset"]["data_yaml"])


if __name__ == "__main__":
    main()
