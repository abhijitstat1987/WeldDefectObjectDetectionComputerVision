"""Shared utilities: config loading, logging, S3 helpers."""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Dict

import yaml

try:
    # Auto-load .env so values like S3_BUCKET / SAGEMAKER_ROLE_ARN written by
    # bat\11_cfn_deploy.bat are picked up whether the caller is a bat launcher,
    # a SageMaker job, or a plain PowerShell session.
    from dotenv import load_dotenv  # type: ignore
    _ENV_FILE = Path(__file__).resolve().parents[1] / ".env"
    if _ENV_FILE.exists():
        load_dotenv(_ENV_FILE, override=False)
except ImportError:
    pass

CONFIG_PATH_DEFAULT = Path(__file__).resolve().parents[1] / "config" / "config.yaml"


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        h = logging.StreamHandler()
        h.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
        )
        logger.addHandler(h)
        logger.setLevel(os.environ.get("LOG_LEVEL", "INFO"))
    return logger


def load_config(path: str | Path | None = None) -> Dict[str, Any]:
    """Load central YAML config and apply environment overrides."""
    path = Path(path) if path else CONFIG_PATH_DEFAULT
    with open(path, "r", encoding="utf-8") as f:
        cfg: Dict[str, Any] = yaml.safe_load(f)

    # Environment overrides (useful in CI / SageMaker jobs)
    aws = cfg.setdefault("aws", {})
    s3 = aws.setdefault("s3", {})
    aws["region"] = os.environ.get("AWS_REGION", aws.get("region"))
    aws["account_id"] = os.environ.get("AWS_ACCOUNT_ID", aws.get("account_id"))
    aws["role_arn"] = os.environ.get("SAGEMAKER_ROLE_ARN", aws.get("role_arn"))
    s3["bucket"] = os.environ.get("S3_BUCKET", s3.get("bucket"))
    return cfg


def s3_uri(bucket: str, *parts: str) -> str:
    key = "/".join(p.strip("/") for p in parts if p)
    return f"s3://{bucket}/{key}" if key else f"s3://{bucket}"


def ensure_dir(p: str | Path) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p
