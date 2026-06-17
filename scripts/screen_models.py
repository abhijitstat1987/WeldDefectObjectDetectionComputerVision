"""
scripts.screen_models
======================
PHASE 1 of the multi-model flow: SCREEN.

Submits one short SageMaker training job per model listed in
`config.yaml -> models`. Each job uses `hpo.screen.epochs` (default 10) so
this is the cheapest possible way to discover which architectures are at all
competitive on the dataset before paying for full HPO.

Cost model
----------
Jobs are submitted SEQUENTIALLY by default because the new account has
ml.g4dn.xlarge training-job quota = 1. The launcher waits for each job to
finish before submitting the next.

Spot training is used by default (`hpo.screen.use_spot = true`) which cuts
the compute cost by ~70% in exchange for a small interruption risk.

Output
------
A single JSON file `screen_results.json` is written locally AND uploaded to
S3 (`s3://<bucket>/<prefix_outputs>/screen/screen_results.json`) describing
each job's mAP@0.5 and S3 model artifact URI. `select_best.py` consumes this.

Usage
-----
    python -m scripts.screen_models
    python -m scripts.screen_models --models yolov8n,yolov8s --epochs 5 --no-wait
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import boto3
import sagemaker
from sagemaker.inputs import TrainingInput
from sagemaker.pytorch import PyTorch

from scripts.aws_helpers import sagemaker_client
from scripts.progress    import poll_progress
from scripts.utils       import get_logger, load_config, s3_uri

LOG       = get_logger(__name__)
REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS   = REPO_ROOT / "scripts"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _build_estimator(cfg: dict, model_key: str, epochs: int,
                     use_spot: bool, session: sagemaker.Session) -> PyTorch:
    """Build a PyTorch estimator for one screening job."""
    fw  = cfg["sagemaker"]["framework"]
    t   = cfg["sagemaker"]["training"]
    s3c = cfg["aws"]["s3"]
    h   = cfg["hpo"]["screen"]

    common: Dict[str, Any] = dict(
        entry_point="train.py",
        source_dir=str(SCRIPTS),
        framework_version=fw["version"],
        py_version=fw["py_version"],
        role=cfg["aws"]["role_arn"],
        instance_count=t["instance_count"],
        instance_type=t["instance_type"],
        volume_size=t["volume_size_gb"],
        output_path=s3_uri(cfg["aws"]["s3"]["bucket"], s3c["prefix_outputs"],
                           "screen", model_key),
        base_job_name=f"weld-scr-{model_key.replace('_', '-')}",
        sagemaker_session=session,
        hyperparameters={
            "model-name": model_key,
            "epochs":     epochs,
            "imgsz":      h["imgsz"],
            "batch":      8,                # safe default for screen
            "workers":    4,
            "lr0":        0.001,
            "patience":   10,
            "device":     "0",
        },
        environment={"PYTHONUNBUFFERED": "1"},
        enable_sagemaker_metrics=True,
    )
    if use_spot:
        common["use_spot_instances"] = True
        common["max_run"]            = int(h["max_wait"])
        common["max_wait"]           = int(h["max_wait"])
    else:
        common["max_run"]            = int(h["max_wait"])
    return PyTorch(**common)


def _training_inputs(bucket: str, raw_prefix: str) -> Dict[str, TrainingInput]:
    return {
        "training": TrainingInput(
            s3_data=s3_uri(bucket, raw_prefix),
            distribution="FullyReplicated", s3_data_type="S3Prefix"),
        "config": TrainingInput(
            s3_data=s3_uri(bucket, raw_prefix, "data.yaml"),
            distribution="FullyReplicated", s3_data_type="S3Prefix"),
    }


def _read_metrics_from_job(sm, bucket: str, job_name: str) -> Dict[str, float]:
    """Best-effort: download metrics.json from the job's output S3 prefix.

    The training script writes metrics.json into SM_OUTPUT_DATA_DIR, which
    SageMaker zips up to output.tar.gz under the job's output_path.
    """
    desc = sm.describe_training_job(TrainingJobName=job_name)
    out_uri = desc["OutputDataConfig"]["S3OutputPath"]
    if not out_uri.endswith("/"):
        out_uri += "/"
    output_tar = f"{out_uri}{job_name}/output/output.tar.gz"
    # Strip s3:// and split bucket/key
    _, _, rest = output_tar.partition("s3://")
    bkt, _, key = rest.partition("/")
    s3 = boto3.client("s3", region_name=sm.meta.region_name)
    try:
        import io, tarfile
        body = s3.get_object(Bucket=bkt, Key=key)["Body"].read()
        with tarfile.open(fileobj=io.BytesIO(body)) as tf:
            for m in tf.getmembers():
                if m.name.endswith("metrics.json"):
                    f = tf.extractfile(m)
                    if f is None: continue
                    return json.loads(f.read())
    except Exception as e:                                    # noqa: BLE001
        LOG.warning("Could not read metrics.json for %s: %s", job_name, e)
    return {}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--models", default=None,
                        help="Comma-separated subset of model keys. Default: "
                             "all entries in config.yaml -> models[].")
    parser.add_argument("--epochs", type=int, default=None,
                        help="Override hpo.screen.epochs")
    parser.add_argument("--no-spot", dest="use_spot", action="store_false",
                        default=None, help="Disable managed spot")
    parser.add_argument("--no-wait", dest="wait", action="store_false",
                        default=True, help="Fire jobs and return immediately")
    args = parser.parse_args()

    cfg     = load_config(args.config)
    region  = cfg["aws"]["region"]
    bucket  = cfg["aws"]["s3"]["bucket"]
    raw_pfx = cfg["aws"]["s3"]["prefix_raw"]
    h       = cfg["hpo"]["screen"]
    epochs  = args.epochs if args.epochs is not None else int(h["epochs"])
    use_spot = h["use_spot"] if args.use_spot is None else args.use_spot

    if args.models:
        wanted = {m.strip() for m in args.models.split(",") if m.strip()}
        models = [m for m in cfg["models"] if m["key"] in wanted]
    else:
        models = list(cfg["models"])

    if not models:
        raise SystemExit("No models matched the filter.")

    session = sagemaker.Session(boto_session=boto3.Session(region_name=region))
    sm      = sagemaker_client(region)
    inputs  = _training_inputs(bucket, raw_pfx)

    results: List[Dict[str, Any]] = []
    timestamp = int(time.time())

    for spec in models:
        key      = spec["key"]
        job_name = f"weld-scr-{key.replace('_','-')}-{timestamp}"
        LOG.info("--- screening %s (epochs=%d spot=%s) ---", key, epochs, use_spot)

        estimator = _build_estimator(cfg, key, epochs, use_spot, session)
        estimator.fit(inputs=inputs, job_name=job_name, wait=False, logs=None)

        if args.wait:
            poll_progress(
                describe_fn=lambda jn=job_name: sm.describe_training_job(
                    TrainingJobName=jn),
                status_path=["TrainingJobStatus"],
                terminal_states=("Completed", "Failed", "Stopped"),
                desc=f"Screen {key}",
                poll_seconds=30,
            )
            desc = sm.describe_training_job(TrainingJobName=job_name)
            status = desc["TrainingJobStatus"]
            model_uri = desc.get("ModelArtifacts", {}).get("S3ModelArtifacts")
            metrics = _read_metrics_from_job(sm, bucket, job_name) \
                      if status == "Completed" else {}
            results.append({
                "model_key": key, "job_name": job_name, "status": status,
                "model_data": model_uri, "metrics": metrics,
            })
        else:
            results.append({
                "model_key": key, "job_name": job_name,
                "status": "Submitted", "model_data": None, "metrics": {},
            })

    # Persist locally + S3
    out_local = REPO_ROOT / "screen_results.json"
    out_local.write_text(json.dumps(results, indent=2), encoding="utf-8")
    LOG.info("Wrote %s", out_local)

    if args.wait:
        s3 = boto3.client("s3", region_name=region)
        key_s3 = f"{cfg['aws']['s3']['prefix_outputs'].rstrip('/')}/screen/screen_results.json"
        s3.put_object(Bucket=bucket, Key=key_s3,
                      Body=json.dumps(results, indent=2).encode("utf-8"))
        LOG.info("Uploaded s3://%s/%s", bucket, key_s3)


if __name__ == "__main__":
    main()
