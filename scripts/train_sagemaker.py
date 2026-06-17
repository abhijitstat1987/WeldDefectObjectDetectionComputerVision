"""
train_sagemaker.py
====================
Launches a SINGLE SageMaker Training Job (does NOT submit the full Pipeline).

Use this when you want a quick cloud training run -- e.g. you just tweaked a
hyperparameter and want a fast sanity check before re-running the full pipeline.

NO-DOCKER MODE
--------------
Uses SageMaker's pre-built PyTorch DLC via the high-level `PyTorch` estimator.
Extra deps (ultralytics, ...) are pip-installed at job start from
scripts/requirements-training.txt -- no custom image needs to be built.

For the full DAG (Preprocess -> Train -> Eval -> Register), see
`pipeline/sagemaker_pipeline.py`.

Usage
-----
    python -m scripts.train_sagemaker
    python -m scripts.train_sagemaker --instance-type ml.g5.xlarge --epochs 50
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict

import sagemaker
import boto3
from sagemaker.inputs import TrainingInput
from sagemaker.pytorch import PyTorch

from scripts.aws_helpers import sagemaker_client
from scripts.progress import poll_progress
from scripts.utils import get_logger, load_config, s3_uri

LOG         = get_logger(__name__)
REPO_ROOT   = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _hyperparameters_from_cfg(cfg: dict, args: argparse.Namespace) -> Dict[str, str]:
    """Merge config hyperparams with CLI overrides. All values are stringified
    because that is what SageMaker requires for the Estimator dict."""
    m = cfg["model"]
    return {
        "arch":      str(m["arch"]),
        "epochs":    str(args.epochs   or m["epochs"]),
        "imgsz":     str(args.imgsz    or m["imgsz"]),
        "batch":     str(args.batch    or m["batch"]),
        "workers":   str(m["workers"]),
        "optimizer": str(m["optimizer"]),
        "lr0":       str(m["lr0"]),
        "patience":  str(m["patience"]),
    }


def _training_inputs(bucket: str, raw_prefix: str) -> Dict[str, TrainingInput]:
    """Build the two channels the training container expects."""
    return {
        "training": TrainingInput(
            s3_data=s3_uri(bucket, raw_prefix),
            distribution="FullyReplicated",
            s3_data_type="S3Prefix",
        ),
        "config": TrainingInput(
            s3_data=s3_uri(bucket, raw_prefix, "data.yaml"),
            distribution="FullyReplicated",
            s3_data_type="S3Prefix",
        ),
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",         default=None)
    parser.add_argument("--instance-type",  default=None)
    parser.add_argument("--instance-count", type=int, default=None)
    parser.add_argument("--epochs",         type=int, default=None)
    parser.add_argument("--imgsz",          type=int, default=None)
    parser.add_argument("--batch",          type=int, default=None)
    parser.add_argument("--job-name",       default=None)
    parser.add_argument("--no-wait", dest="wait", action="store_false", default=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    t   = cfg["sagemaker"]["training"]
    fw  = cfg["sagemaker"]["framework"]
    s3c = cfg["aws"]["s3"]

    # Pin the SageMaker session to the configured region (don't fall back to
    # the AWS CLI's default region, which may differ from where infra lives).
    sm_session = sagemaker.Session(
        boto_session=boto3.Session(region_name=cfg["aws"]["region"])
    )

    # STEP 1 -- build the PyTorch estimator (pre-built DLC, no Docker needed)
    estimator = PyTorch(
        entry_point="train.py",
        source_dir=str(SCRIPTS_DIR),
        framework_version=fw["version"],
        py_version=fw["py_version"],
        role=cfg["aws"]["role_arn"],
        instance_count=args.instance_count or t["instance_count"],
        instance_type=args.instance_type   or t["instance_type"],
        volume_size=t["volume_size_gb"],
        max_run=t["max_run_seconds"],
        output_path=s3_uri(cfg["aws"]["s3"]["bucket"], s3c["prefix_outputs"]),
        base_job_name="weld-defect",
        sagemaker_session=sm_session,
        hyperparameters=_hyperparameters_from_cfg(cfg, args),
        enable_sagemaker_metrics=True,
        environment={"PYTHONUNBUFFERED": "1"},
    )

    # STEP 2 -- submit (we always fire-and-forget so we can show a tqdm bar)
    job_name = args.job_name or f"weld-defect-{int(time.time())}"
    LOG.info("Submitting training job: %s", job_name)
    estimator.fit(
        inputs=_training_inputs(cfg["aws"]["s3"]["bucket"], s3c["prefix_raw"]),
        job_name=job_name,
        wait=False,                  # we manage the wait below with a progress bar
        logs=None,
    )

    # STEP 3 -- poll status with a progress bar (unless --no-wait was passed)
    if args.wait:
        sm = sagemaker_client(cfg["aws"]["region"])
        poll_progress(
            describe_fn=lambda: sm.describe_training_job(TrainingJobName=job_name),
            status_path=["TrainingJobStatus"],
            terminal_states=("Completed", "Failed", "Stopped"),
            desc=f"Training {job_name}",
            poll_seconds=20,
        )

    LOG.info("Model artefacts: %s", estimator.model_data)


if __name__ == "__main__":
    main()
