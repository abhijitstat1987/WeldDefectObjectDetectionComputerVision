"""
scripts.deploy_from_s3
=======================
One-shot deployer: take a raw `model.tar.gz` from S3 and stand up a
SageMaker **Serverless** Inference endpoint with our `scripts/inference.py`
as the entry-point. No Model-Registry round-trip required.

Use when:
    * You produced a model outside the multi-model HPO pipeline (e.g. the
      screening phase, the legacy `pipeline/sagemaker_pipeline.py`, or any
      one-off training job).
    * You want a $0-idle cloud fallback endpoint for the demo app.

Usage
-----
    # Deploy the latest yolov8n screen model (the default --model-key=yolov8n
    # auto-discovers the newest `outputs/screen/yolov8n/*/output/model.tar.gz`):
    python -m scripts.deploy_from_s3

    # Pin a specific artifact:
    python -m scripts.deploy_from_s3 \\
        --model-data s3://my-bucket/outputs/screen/yolov8n/foo/output/model.tar.gz \\
        --model-key  yolov8n
"""
from __future__ import annotations

import argparse
from typing import Optional

import boto3
import sagemaker
from sagemaker.pytorch       import PyTorchModel
from sagemaker.serverless    import ServerlessInferenceConfig

from scripts.aws_helpers import sagemaker_client
from scripts.progress    import poll_progress
from scripts.utils       import get_logger, load_config

LOG = get_logger(__name__)


def _latest_screen_artifact(s3, bucket: str, model_key: str) -> str:
    """Find the most-recent model.tar.gz under outputs/screen/<key>/."""
    prefix = f"outputs/screen/{model_key}/"
    paginator = s3.get_paginator("list_objects_v2")
    best_key, best_lm = None, None
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            if not obj["Key"].endswith("model.tar.gz"):
                continue
            if best_lm is None or obj["LastModified"] > best_lm:
                best_lm = obj["LastModified"]
                best_key = obj["Key"]
    if not best_key:
        raise FileNotFoundError(f"No model.tar.gz under s3://{bucket}/{prefix}")
    return f"s3://{bucket}/{best_key}"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",        default=None)
    p.add_argument("--model-data",    default=None,
                   help="S3 URI to model.tar.gz. Auto-discovered if omitted.")
    p.add_argument("--model-key",     default="yolov8n",
                   help="Adapter key the inference container will dispatch on.")
    p.add_argument("--endpoint-name", default=None)
    p.add_argument("--memory",   type=int, default=None,
                   help="MB; one of 1024/2048/3072/4096/5120/6144.")
    p.add_argument("--max-concurrency", type=int, default=None)
    p.add_argument("--framework-version", default="2.3.0")
    p.add_argument("--py-version",        default="py311")
    args = p.parse_args()

    cfg     = load_config(args.config)
    region  = cfg["aws"]["region"]
    bucket  = cfg["aws"]["s3"]["bucket"]
    role    = cfg["aws"]["role_arn"]

    sm      = sagemaker_client(region)
    boto    = boto3.Session(region_name=region)
    s3      = boto.client("s3")
    session = sagemaker.Session(boto_session=boto)

    model_data = args.model_data or _latest_screen_artifact(s3, bucket, args.model_key)
    LOG.info("Model artifact: %s", model_data)

    ep_cfg          = cfg["sagemaker"]["serverless_endpoint"]
    endpoint_name   = args.endpoint_name or ep_cfg["name"]
    memory          = int(args.memory          or ep_cfg["memory_size_mb"])
    max_concurrency = int(args.max_concurrency or ep_cfg["max_concurrency"])

    # PyTorchModel with our inference.py; SageMaker auto-repacks the
    # model.tar.gz to inject /code/<source_dir contents> on deploy.
    py_model = PyTorchModel(
        model_data        = model_data,
        role              = role,
        entry_point       = "inference.py",
        source_dir        = "scripts",
        framework_version = args.framework_version,
        py_version        = args.py_version,
        env               = {"MODEL_KEY": args.model_key,
                             "PYTHONUNBUFFERED": "1"},
        sagemaker_session = session,
    )

    serverless = ServerlessInferenceConfig(
        memory_size_in_mb = memory,
        max_concurrency   = max_concurrency,
    )
    LOG.info("Deploying endpoint=%s memory=%dMB max_concurrency=%d",
             endpoint_name, memory, max_concurrency)

    # If an endpoint with this name already exists, replace it (update).
    existing = None
    try:
        existing = sm.describe_endpoint(EndpointName=endpoint_name)
    except sm.exceptions.ClientError:
        existing = None
    if existing:
        LOG.info("Endpoint already exists (status=%s) -- deleting first",
                 existing["EndpointStatus"])
        sm.delete_endpoint(EndpointName=endpoint_name)
        poll_progress(
            describe_fn = lambda: {"EndpointStatus": _safe_status(sm, endpoint_name)},
            status_path = ["EndpointStatus"],
            terminal_states = ("Deleted",),
            desc = f"Delete {endpoint_name}",
            poll_seconds = 10,
        )

    py_model.deploy(
        endpoint_name              = endpoint_name,
        serverless_inference_config= serverless,
        wait                       = False,
    )

    poll_progress(
        describe_fn     = lambda: sm.describe_endpoint(EndpointName=endpoint_name),
        status_path     = ["EndpointStatus"],
        terminal_states = ("InService", "Failed", "OutOfService"),
        desc            = f"Endpoint {endpoint_name}",
        poll_seconds    = 15,
    )
    final = sm.describe_endpoint(EndpointName=endpoint_name)
    LOG.info("Endpoint state = %s", final["EndpointStatus"])
    if final["EndpointStatus"] != "InService":
        raise SystemExit(1)
    LOG.info("Serverless endpoint LIVE: %s", endpoint_name)


def _safe_status(sm, name: str) -> str:
    try:
        return sm.describe_endpoint(EndpointName=name)["EndpointStatus"]
    except sm.exceptions.ClientError:
        return "Deleted"


if __name__ == "__main__":
    main()
