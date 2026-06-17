"""
train_via_processing.py
=========================
WORKAROUND launcher: runs the YOLO training script inside a SageMaker
**Processing** job (not a Training job).

Why?
----
On free-tier / fresh AWS accounts the quota for every SageMaker Training-Job
instance type is 0. Processing-job quotas, however, default to non-zero for
the t3 family. This script reuses the existing `train.py` entry point but
submits it as a Processing job on `ml.t3.xlarge`, which has quota = 2 out of
the box.

When the proper training quota is approved, use `train_sagemaker.py` or the
full pipeline (`pipeline.sagemaker_pipeline`) instead -- this script becomes
optional.

Cost
----
~$0.166/hr on ml.t3.xlarge. A yolov8n training run (epochs=30, batch=8,
~1600 train images) finishes in 1-3 h on 4 vCPU = ~$0.20-0.50 total.

Usage
-----
    python -m scripts.train_via_processing
    python -m scripts.train_via_processing --instance-type ml.t3.large --epochs 10
"""
from __future__ import annotations

import argparse
import tempfile
import time
from pathlib import Path

import boto3
import sagemaker
import yaml
from sagemaker.processing import ProcessingInput, ProcessingOutput
from sagemaker.pytorch.processing import PyTorchProcessor

from scripts.aws_helpers import sagemaker_client
from scripts.progress import poll_progress
from scripts.utils import get_logger, load_config, s3_uri

LOG         = get_logger(__name__)
REPO_ROOT   = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"

# Paths the training container will see (must match the ProcessingInput
# destinations below).
CONTAINER_DATA_ROOT   = "/opt/ml/processing/input/data"
CONTAINER_CONFIG_ROOT = "/opt/ml/processing/input/config"


def _write_absolute_data_yaml(class_names: list, dst: Path) -> Path:
    """Write a data.yaml whose train/val/test paths point at the locations
    where ProcessingInput will mount the raw dataset inside the container.

    The repo's raw `data.yaml` uses `../train/images` style relative paths
    which only resolve when run from the local dataset/ folder. Inside a
    SageMaker job we need absolute, container-side paths.
    """
    payload = {
        "train": f"{CONTAINER_DATA_ROOT}/train/images",
        "val":   f"{CONTAINER_DATA_ROOT}/valid/images",
        "test":  f"{CONTAINER_DATA_ROOT}/test/images",
        "nc":    len(class_names),
        "names": class_names,
    }
    dst.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return dst


def _load_class_names(cfg: dict) -> list:
    """Read class names from the local repo data.yaml if present, else from
    the user-config data.yaml fields, else fall back to the project defaults."""
    repo_yaml = REPO_ROOT / "data.yaml"
    if repo_yaml.exists():
        meta = yaml.safe_load(repo_yaml.read_text(encoding="utf-8")) or {}
        names = meta.get("names")
        if names:
            return list(names)
    # config.yaml may carry them too
    return list(cfg.get("classes", ["Bad Weld", "Good Weld", "Defect"]))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",         default=None)
    parser.add_argument("--instance-type",  default=None,
                        help="Override sagemaker.processing.instance_type "
                             "(default: ml.t3.xlarge, has free quota=2)")
    parser.add_argument("--instance-count", type=int, default=None)
    parser.add_argument("--epochs",         type=int, default=None)
    parser.add_argument("--imgsz",          type=int, default=None)
    parser.add_argument("--batch",          type=int, default=None)
    parser.add_argument("--workers",        type=int, default=None)
    parser.add_argument("--job-name",       default=None)
    parser.add_argument("--no-wait", dest="wait", action="store_false",
                        default=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    fw  = cfg["sagemaker"]["framework"]
    pc  = cfg["sagemaker"]["processing"]
    tc  = cfg["sagemaker"]["training"]
    m   = cfg["model"]
    s3c = cfg["aws"]["s3"]

    # Override processing instance to t3.xlarge by default (better CPU/RAM
    # than the t3.medium used for the lightweight preprocess step).
    instance_type  = args.instance_type   or "ml.t3.xlarge"
    instance_count = args.instance_count  or pc["instance_count"]
    volume_size    = max(pc["volume_size_gb"], tc["volume_size_gb"], 30)

    # Pin the SageMaker session to the configured region.
    sm_session = sagemaker.Session(
        boto_session=boto3.Session(region_name=cfg["aws"]["region"])
    )
    bucket  = cfg["aws"]["s3"]["bucket"]
    raw_pfx = s3c["prefix_raw"]
    out_pfx = s3c["prefix_outputs"]

    job_name = args.job_name or f"weld-train-proc-{int(time.time())}"
    LOG.info("Submitting Processing-as-Training job: %s", job_name)
    LOG.info("  instance       : %s x %d", instance_type, instance_count)
    LOG.info("  CPU device     : training will run on CPU (no GPU in t3 family)")
    LOG.info("  source dataset : s3://%s/%s/", bucket, raw_pfx)

    processor = PyTorchProcessor(
        framework_version=fw["version"],
        py_version=fw["py_version"],
        role=cfg["aws"]["role_arn"],
        instance_count=instance_count,
        instance_type=instance_type,
        volume_size_in_gb=volume_size,
        sagemaker_session=sm_session,
        base_job_name="weld-train-proc",
        max_runtime_in_seconds=tc["max_run_seconds"],
    )

    # Build the train.py argument list. We map the SageMaker training-channel
    # layout onto the Processing-job layout so train.py needs no changes.
    cli_args = [
        "--arch",       str(m["arch"]),
        "--epochs",     str(args.epochs   or m["epochs"]),
        "--imgsz",      str(args.imgsz    or m["imgsz"]),
        "--batch",      str(args.batch    or m["batch"]),
        "--workers",    str(args.workers  or m["workers"]),
        "--optimizer",  str(m["optimizer"]),
        "--lr0",        str(m["lr0"]),
        "--patience",   str(m["patience"]),
        "--device",     "cpu",
        "--data-dir",   CONTAINER_DATA_ROOT,
        "--config-dir", CONTAINER_CONFIG_ROOT,
        "--model-dir",  "/opt/ml/processing/output/model",
        "--output-dir", "/opt/ml/processing/output/metrics",
    ]

    # Materialise an absolute-path data.yaml in a temp dir; PyTorchProcessor
    # uploads any local `source` path to S3 automatically. The file lands in
    # the container at /opt/ml/processing/input/config/data.yaml, which is the
    # first location train.py probes via `_resolve_data_yaml()`.
    tmpdir = Path(tempfile.mkdtemp(prefix="weld-yaml-"))
    abs_yaml = _write_absolute_data_yaml(_load_class_names(cfg),
                                         tmpdir / "data.yaml")
    LOG.info("Generated container-side data.yaml -> %s", abs_yaml)

    processor.run(
        code="train.py",
        source_dir=str(SCRIPTS_DIR),
        inputs=[
            # Raw dataset: train/, valid/, test/ all under raw/
            ProcessingInput(
                source=s3_uri(bucket, raw_pfx),
                destination=CONTAINER_DATA_ROOT,
                input_name="data",
            ),
            # Absolute-path data.yaml generated above (uploaded by the SDK)
            ProcessingInput(
                source=str(abs_yaml),
                destination=CONTAINER_CONFIG_ROOT,
                input_name="config",
            ),
        ],
        outputs=[
            ProcessingOutput(
                output_name="model",
                source="/opt/ml/processing/output/model",
                destination=s3_uri(bucket, out_pfx,
                                   f"processing-trained/{job_name}/"),
            ),
            ProcessingOutput(
                output_name="metrics",
                source="/opt/ml/processing/output/metrics",
                destination=s3_uri(bucket, out_pfx,
                                   f"processing-metrics/{job_name}/"),
            ),
        ],
        arguments=cli_args,
        job_name=job_name,
        wait=False,
        logs=False,
    )

    LOG.info("Job submitted. Console URL:")
    LOG.info("  https://%s.console.aws.amazon.com/sagemaker/home?region=%s"
             "#/processing-jobs/%s",
             cfg["aws"]["region"], cfg["aws"]["region"], job_name)

    if args.wait:
        sm = sagemaker_client(cfg["aws"]["region"])
        poll_progress(
            describe_fn=lambda: sm.describe_processing_job(
                ProcessingJobName=job_name),
            status_path=["ProcessingJobStatus"],
            terminal_states=("Completed", "Failed", "Stopped"),
            desc=f"Training (Processing) {job_name}",
            poll_seconds=30,
        )

        final = sagemaker_client(cfg["aws"]["region"]).describe_processing_job(
            ProcessingJobName=job_name)
        status = final["ProcessingJobStatus"]
        LOG.info("Final status: %s", status)
        if status != "Completed":
            LOG.error("FailureReason: %s",
                      final.get("FailureReason", "<unknown>"))
            return

    LOG.info("Model artefacts -> s3://%s/%s/processing-trained/%s/best.pt",
             bucket, out_pfx, job_name)
    LOG.info("Metrics         -> s3://%s/%s/processing-metrics/%s/metrics.json",
             bucket, out_pfx, job_name)


if __name__ == "__main__":
    main()
