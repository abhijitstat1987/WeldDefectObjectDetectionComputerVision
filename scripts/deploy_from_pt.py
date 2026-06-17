"""
deploy_from_pt.py
==================
FREE-TIER deploy launcher: packages a raw YOLO `best.pt` (e.g. produced by
`scripts.train_via_processing`) into a SageMaker-ready `model.tar.gz`,
uploads it to S3, and deploys it to a real-time endpoint using the SageMaker
**pre-built PyTorch DLC inference image** -- no Docker build, no ECR push,
and no SageMaker repack training job (which would otherwise hit the
zero training-job quota on a fresh account).

Why this exists
---------------
The default `scripts.register_model` + `scripts.deploy` flow uses a custom
ECR image and the Model Registry's approval workflow. On a brand-new AWS
account none of that is available yet:

  * we have no Docker locally,
  * the SageMaker SDK's automatic `code/` repacking spawns a Training job
    on `ml.m5.large` -- and our training quota is 0,
  * the registry approval round-trip slows iteration.

This script bypasses all of that. It pre-packages the tar with `code/`
already inside, so the PyTorch inference toolkit picks up `inference.py`
without any repacking.

Usage
-----
    # Deploy the latest 1-epoch artefact:
    python -m scripts.deploy_from_pt \
        --pt-s3 s3://<bucket>/outputs/processing-trained/weld-train-proc-<id>/best.pt

    # Or just point at a finished training-via-processing job by name:
    python -m scripts.deploy_from_pt --job-name weld-train-proc-1781379084

    # Use a different endpoint name (won't clobber an existing endpoint):
    python -m scripts.deploy_from_pt --job-name weld-... --endpoint-name weld-test-1
"""
from __future__ import annotations

import argparse
import io
import json
import tarfile
import tempfile
import time
from pathlib import Path
from urllib.parse import urlparse

import boto3
import sagemaker
from sagemaker import image_uris
from sagemaker.model import Model
from sagemaker.model_monitor import DataCaptureConfig
from sagemaker.predictor import Predictor

from scripts.aws_helpers import s3_client, sagemaker_client
from scripts.progress import poll_progress
from scripts.utils import get_logger, load_config, s3_uri

LOG         = get_logger(__name__)
REPO_ROOT   = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _split_s3(uri: str) -> tuple[str, str]:
    """Split an s3://bucket/key URI."""
    p = urlparse(uri)
    if p.scheme != "s3":
        raise ValueError(f"Not an S3 URI: {uri}")
    return p.netloc, p.path.lstrip("/")


def _resolve_pt_uri(args, cfg: dict) -> str:
    """Either --pt-s3 directly, or --job-name -> derive the standard S3 path."""
    if args.pt_s3:
        return args.pt_s3
    if not args.job_name:
        raise SystemExit("Either --pt-s3 or --job-name is required.")
    bucket = cfg["aws"]["s3"]["bucket"]
    out_pfx = cfg["aws"]["s3"]["prefix_outputs"]
    return s3_uri(bucket, out_pfx,
                  f"processing-trained/{args.job_name}/best.pt")


def _download_pt(s3, pt_uri: str, dst_dir: Path) -> Path:
    """Pull best.pt down to a local temp dir."""
    bucket, key = _split_s3(pt_uri)
    dst = dst_dir / "best.pt"
    LOG.info("Downloading %s -> %s", pt_uri, dst)
    s3.download_file(bucket, key, str(dst))
    return dst


def _build_model_tar(weights: Path, tar_path: Path) -> Path:
    """Build a SageMaker model.tar.gz with the layout:

        best.pt                # auto-discovered by inference.py
        code/inference.py      # handler (model_fn / input_fn / ...)
        code/requirements.txt  # auto-installed by the PT inference toolkit

    Pre-packaging like this means the SageMaker SDK does NOT need to spawn a
    repack training job (which would hit our 0 training-job quota).
    """
    handler = SCRIPTS_DIR / "inference.py"
    reqs    = SCRIPTS_DIR / "requirements-inference.txt"
    if not handler.exists():
        raise FileNotFoundError(handler)
    if not reqs.exists():
        raise FileNotFoundError(reqs)

    LOG.info("Building model archive: %s", tar_path)
    with tarfile.open(tar_path, mode="w:gz") as tf:
        tf.add(weights, arcname="best.pt")
        tf.add(handler, arcname="code/inference.py")
        # SageMaker PT toolkit expects code/requirements.txt (NOT
        # requirements-inference.txt) when auto-installing.
        tf.add(reqs,    arcname="code/requirements.txt")
    LOG.info("Archive size: %.2f MB", tar_path.stat().st_size / 1e6)
    return tar_path


def _upload_tar(s3, tar_path: Path, bucket: str, prefix: str) -> str:
    """Upload model.tar.gz to s3://bucket/<prefix>/<timestamp>/model.tar.gz."""
    key = f"{prefix.rstrip('/')}/deploy-{int(time.time())}/model.tar.gz"
    LOG.info("Uploading -> s3://%s/%s", bucket, key)
    s3.upload_file(str(tar_path), bucket, key)
    return f"s3://{bucket}/{key}"


def _dlc_inference_image(cfg: dict, instance_type: str) -> str:
    """Resolve the URI of the PyTorch DLC inference image for our region."""
    fw = cfg["sagemaker"]["framework"]
    uri = image_uris.retrieve(
        framework=fw["name"],
        region=cfg["aws"]["region"],
        version=fw["version"],
        py_version=fw["py_version"],
        image_scope="inference",
        instance_type=instance_type,
    )
    LOG.info("DLC inference image: %s", uri)
    return uri


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",        default=None)
    parser.add_argument("--pt-s3",         default=None,
                        help="Full s3:// URI to a best.pt (overrides --job-name).")
    parser.add_argument("--job-name",      default=None,
                        help="train_via_processing job name; resolves to "
                             "s3://<bucket>/outputs/processing-trained/<job>/best.pt")
    parser.add_argument("--endpoint-name", default=None,
                        help="Endpoint name (default from config).")
    parser.add_argument("--instance-type", default=None,
                        help="Override endpoint instance type.")
    parser.add_argument("--enable-capture", action="store_true",
                        help="Enable SageMaker data capture (Input+Output) at "
                             "deploy time. Destination: "
                             "s3://<bucket>/<prefix_monitoring>/data-capture/. "
                             "Sampling pct from "
                             "cfg.sagemaker.endpoint.data_capture_sampling_pct.")
    parser.add_argument("--no-wait", dest="wait", action="store_false",
                        default=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    region = cfg["aws"]["region"]

    # --- pin sessions to the configured region --------------------------------
    boto_sess = boto3.Session(region_name=region)
    sm_sess   = sagemaker.Session(boto_session=boto_sess)
    sm        = sagemaker_client(region)
    s3        = s3_client(region)

    bucket = cfg["aws"]["s3"]["bucket"]
    models_pfx = cfg["aws"]["s3"]["prefix_models"].rstrip("/")

    # --- 1) package -----------------------------------------------------------
    pt_uri = _resolve_pt_uri(args, cfg)
    with tempfile.TemporaryDirectory(prefix="weld-pack-") as td:
        td_path = Path(td)
        pt_local = _download_pt(s3, pt_uri, td_path)
        tar = _build_model_tar(pt_local, td_path / "model.tar.gz")
        model_data = _upload_tar(s3, tar, bucket, models_pfx)

    # --- 2) declare the SageMaker model with the DLC inference image ----------
    ep_cfg        = cfg["sagemaker"]["endpoint"]
    instance_type = args.instance_type or ep_cfg["instance_type"]
    endpoint_name = args.endpoint_name or ep_cfg["name"]

    image_uri = _dlc_inference_image(cfg, instance_type)

    model = Model(
        image_uri=image_uri,
        model_data=model_data,
        role=cfg["aws"]["role_arn"],
        sagemaker_session=sm_sess,
        env={
            # Tell the SageMaker PyTorch inference toolkit where the code is
            # (it lives under code/ inside model.tar.gz).
            "SAGEMAKER_PROGRAM":            "inference.py",
            "SAGEMAKER_SUBMIT_DIRECTORY":   "/opt/ml/model/code",
            "SAGEMAKER_CONTAINER_LOG_LEVEL": "20",
            "SAGEMAKER_REGION":             region,
        },
        predictor_cls=Predictor,
    )

    LOG.info("Deploying endpoint: %s on %s", endpoint_name, instance_type)
    # Optional data capture (free-tier: off by default; opt-in via --enable-capture).
    capture_cfg = None
    if args.enable_capture:
        mon_pfx  = cfg["aws"]["s3"]["prefix_monitoring"]
        dest_uri = s3_uri(bucket, mon_pfx, "data-capture")
        pct      = ep_cfg.get("data_capture_sampling_pct", 30)
        LOG.info("Data capture ENABLED -> %s (sampling %d%%)", dest_uri, pct)
        capture_cfg = DataCaptureConfig(
            enable_capture=True,
            sampling_percentage=pct,
            destination_s3_uri=dest_uri,
            capture_options=["REQUEST", "RESPONSE"],
            sagemaker_session=sm_sess,
        )

    # If the endpoint already exists we must UpdateEndpoint (with a fresh,
    # uniquely-named endpoint-config) instead of CreateEndpointConfig --
    # otherwise SageMaker rejects with "Cannot create already existing
    # endpoint configuration". `update_endpoint=True` makes the SDK do this.
    try:
        sm.describe_endpoint(EndpointName=endpoint_name)
        endpoint_exists = True
    except Exception:
        endpoint_exists = False
    if endpoint_exists:
        LOG.info("Endpoint %s already exists -- will UpdateEndpoint with a new config",
                 endpoint_name)

    # Async deploy so we drive our own progress bar; also avoids the SDK's
    # built-in wait which throws if the endpoint creation takes >hours.
    model.deploy(
        initial_instance_count=ep_cfg["initial_instance_count"],
        instance_type=instance_type,
        endpoint_name=endpoint_name,
        wait=False,
        data_capture_config=capture_cfg,
        update_endpoint=endpoint_exists,
    )

    LOG.info("Endpoint creation requested. Console URL:")
    LOG.info("  https://%s.console.aws.amazon.com/sagemaker/home?region=%s"
             "#/endpoints/%s", region, region, endpoint_name)

    if args.wait:
        poll_progress(
            describe_fn=lambda: sm.describe_endpoint(EndpointName=endpoint_name),
            status_path=["EndpointStatus"],
            terminal_states=("InService", "Failed", "OutOfService"),
            desc=f"Endpoint {endpoint_name}",
            poll_seconds=20,
        )
        final = sm.describe_endpoint(EndpointName=endpoint_name)
        status = final["EndpointStatus"]
        LOG.info("Final endpoint status: %s", status)
        if status != "InService":
            LOG.error("FailureReason: %s",
                      final.get("FailureReason", "<unknown>"))
            raise SystemExit(1)
        LOG.info("Endpoint ARN: %s", final["EndpointArn"])

    print(json.dumps({
        "endpoint_name": endpoint_name,
        "model_data":    model_data,
        "image_uri":     image_uri,
        "instance_type": instance_type,
    }, indent=2))


if __name__ == "__main__":
    main()
