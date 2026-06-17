"""
aws_helpers.py
================
Thin wrappers around the AWS APIs we touch most often.

We isolate them in one place so individual scripts can stay short and focused
on business logic (not on boto3 boilerplate).
"""
from __future__ import annotations

import concurrent.futures as cf
from pathlib import Path
from typing import List, Tuple

import boto3
from botocore.exceptions import ClientError

from scripts.progress import pbar
from scripts.utils import get_logger

LOG = get_logger(__name__)


# ---------------------------------------------------------------------------
# Clients / sessions
# ---------------------------------------------------------------------------
def s3_client(region: str):
    """Return a boto3 S3 client bound to `region`."""
    return boto3.client("s3", region_name=region)


def sagemaker_client(region: str):
    """Return a boto3 SageMaker control-plane client."""
    return boto3.client("sagemaker", region_name=region)


def cloudwatch_client(region: str):
    """Return a boto3 CloudWatch client."""
    return boto3.client("cloudwatch", region_name=region)


# ---------------------------------------------------------------------------
# S3 bucket lifecycle
# ---------------------------------------------------------------------------
def ensure_bucket(s3, bucket: str, region: str) -> None:
    """
    Create the bucket if it does not exist, then enable:
        - object versioning  (so we never lose a dataset version)
        - default AES-256 SSE (encryption at rest)
    """
    try:
        s3.head_bucket(Bucket=bucket)
        LOG.info("S3 bucket already exists: %s", bucket)
        return
    except ClientError:
        pass

    LOG.info("Creating S3 bucket %s in %s", bucket, region)
    params = {"Bucket": bucket}
    # us-east-1 is special: no CreateBucketConfiguration allowed
    if region != "us-east-1":
        params["CreateBucketConfiguration"] = {"LocationConstraint": region}
    s3.create_bucket(**params)

    s3.put_bucket_versioning(
        Bucket=bucket, VersioningConfiguration={"Status": "Enabled"}
    )
    s3.put_bucket_encryption(
        Bucket=bucket,
        ServerSideEncryptionConfiguration={
            "Rules": [
                {"ApplyServerSideEncryptionByDefault": {"SSEAlgorithm": "AES256"}}
            ]
        },
    )


# ---------------------------------------------------------------------------
# S3 uploads
# ---------------------------------------------------------------------------
def upload_files_parallel(
    s3,
    bucket: str,
    pairs: List[Tuple[Path, str]],
    max_workers: int = 16,
    desc: str = "Upload",
) -> int:
    """
    Upload many small files to S3 in parallel, showing a tqdm progress bar.

    Parameters
    ----------
    pairs : list of (local_path, s3_key)
    desc  : label shown on the progress bar

    Returns
    -------
    int: number of files uploaded
    """
    if not pairs:
        return 0

    def _put(item: Tuple[Path, str]) -> str:
        local, key = item
        s3.upload_file(str(local), bucket, key)
        return key

    n = 0
    with cf.ThreadPoolExecutor(max_workers=max_workers) as pool:
        # tqdm consumes the lazy iterator returned by pool.map
        for _ in pbar(pool.map(_put, pairs), total=len(pairs), desc=desc):
            n += 1
    LOG.info("Uploaded %d files to s3://%s/", n, bucket)
    return n


# ---------------------------------------------------------------------------
# ECR helpers (used by the build/push pipeline)
# ---------------------------------------------------------------------------
def ecr_image_uri(account_id: str, region: str, repo: str, tag: str) -> str:
    """Compose the fully qualified ECR image URI."""
    return f"{account_id}.dkr.ecr.{region}.amazonaws.com/{repo}:{tag}"
