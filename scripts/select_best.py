"""
scripts.select_best
====================
PHASE 3a of the multi-model flow: SELECT BEST + FINAL TRAIN.

Reads `hpo_results.json` (produced by hpo_launch.py), picks the overall
winner by objective metric (validation:mAP_0.5), then submits ONE more
full-budget training job using the winner's best hyperparameters.

If `--register` is passed and the final job clears
`evaluation.metric_threshold_map50`, the resulting model.tar.gz is
registered in the SageMaker Model Registry under
`sagemaker.model_package_group`.

The registered package is what `deploy_serverless.py` deploys to a
Serverless Inference endpoint.

Usage
-----
    python -m scripts.select_best                   # train winner, no register
    python -m scripts.select_best --register        # train + register if above thr
    python -m scripts.select_best --skip-train      # just pick winner & register
                                                    # the HPO best artifact directly
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import boto3
import sagemaker
from sagemaker.inputs       import TrainingInput
from sagemaker.model_metrics import MetricsSource, ModelMetrics
from sagemaker.pytorch      import PyTorch, PyTorchModel

from scripts.aws_helpers import sagemaker_client
from scripts.progress    import poll_progress
from scripts.utils       import get_logger, load_config, s3_uri

LOG       = get_logger(__name__)
REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS   = REPO_ROOT / "scripts"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _read_hpo_results() -> List[Dict[str, Any]]:
    p = REPO_ROOT / "hpo_results.json"
    if not p.exists():
        raise SystemExit("hpo_results.json not found. Run `scripts.hpo_launch` first.")
    rows = json.loads(p.read_text(encoding="utf-8"))
    return [r for r in rows if r.get("best_objective_value") is not None]


def _pick_winner(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    rows_sorted = sorted(rows, key=lambda r: float(r["best_objective_value"]),
                         reverse=True)
    return rows_sorted[0]


def _coerce_hp(name: str, raw: str) -> Any:
    """SageMaker stores all hyperparameters as quoted strings. Convert back."""
    s = raw.strip().strip('"').strip("'")
    if name in ("epochs", "imgsz", "batch", "workers", "patience",
                "warmup_epochs", "warmup-epochs"):
        try:    return int(float(s))
        except: return s
    if name in ("lr0", "momentum", "weight_decay", "weight-decay"):
        try:    return float(s)
        except: return s
    return s


def _build_final_estimator(cfg: dict, model_key: str, hp: Dict[str, str],
                           session: sagemaker.Session) -> PyTorch:
    fw  = cfg["sagemaker"]["framework"]
    t   = cfg["sagemaker"]["training"]
    s3c = cfg["aws"]["s3"]
    f   = cfg["hpo"]["final"]

    # Merge HPO winner hyperparameters with the final-phase epoch budget.
    # We strip SageMaker-internal hp keys and the dispatch key (model-name)
    # because we'll set those explicitly.
    blocked = {"model-name", "model_name", "sagemaker_program",
               "sagemaker_submit_directory", "sagemaker_container_log_level",
               "sagemaker_region", "sagemaker_job_name", "epochs", "imgsz"}
    cleaned = {k: _coerce_hp(k, v) for k, v in hp.items() if k not in blocked}

    hps = {
        "model-name": model_key,
        "epochs":     int(f["epochs"]),
        "imgsz":      int(f["imgsz"]),
        "workers":    4,
        "device":     "0",
        "patience":   20,
        **cleaned,
    }

    estimator_kwargs: Dict[str, Any] = dict(
        entry_point="train.py",
        source_dir=str(SCRIPTS),
        framework_version=fw["version"],
        py_version=fw["py_version"],
        role=cfg["aws"]["role_arn"],
        instance_count=t["instance_count"],
        instance_type=t["instance_type"],
        volume_size=t["volume_size_gb"],
        output_path=s3_uri(cfg["aws"]["s3"]["bucket"], s3c["prefix_outputs"],
                           "final", model_key),
        base_job_name=f"weld-fin-{model_key.replace('_','-')}",
        sagemaker_session=session,
        hyperparameters=hps,
        environment={"PYTHONUNBUFFERED": "1"},
        enable_sagemaker_metrics=True,
    )
    if f["use_spot"]:
        estimator_kwargs["use_spot_instances"] = True
        estimator_kwargs["max_run"]  = int(f["max_wait"])
        estimator_kwargs["max_wait"] = int(f["max_wait"])
    else:
        estimator_kwargs["max_run"]  = int(f["max_wait"])
    return PyTorch(**estimator_kwargs)


def _training_inputs(bucket: str, raw_prefix: str) -> Dict[str, TrainingInput]:
    return {
        "training": TrainingInput(
            s3_data=s3_uri(bucket, raw_prefix),
            distribution="FullyReplicated", s3_data_type="S3Prefix"),
        "config": TrainingInput(
            s3_data=s3_uri(bucket, raw_prefix, "data.yaml"),
            distribution="FullyReplicated", s3_data_type="S3Prefix"),
    }


def _read_metrics_from_job(sm, job_name: str, region: str) -> Dict[str, float]:
    """Mirror of screen_models._read_metrics_from_job (kept duplicated to
    avoid coupling the two phase scripts)."""
    desc = sm.describe_training_job(TrainingJobName=job_name)
    out_uri = desc["OutputDataConfig"]["S3OutputPath"]
    if not out_uri.endswith("/"): out_uri += "/"
    output_tar = f"{out_uri}{job_name}/output/output.tar.gz"
    _, _, rest = output_tar.partition("s3://")
    bkt, _, key = rest.partition("/")
    s3 = boto3.client("s3", region_name=region)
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
        LOG.warning("Could not read metrics.json: %s", e)
    return {}


def _register(cfg: dict, model_data: str, metrics: Dict[str, float],
              model_key: str, session: sagemaker.Session) -> str:
    fw = cfg["sagemaker"]["framework"]
    # Persist metrics.json into S3 so the model package can reference it
    bucket  = cfg["aws"]["s3"]["bucket"]
    region  = cfg["aws"]["region"]
    metrics_key = (f"{cfg['aws']['s3']['prefix_outputs'].rstrip('/')}/registry"
                   f"/{model_key}/metrics.json")
    s3 = boto3.client("s3", region_name=region)
    s3.put_object(Bucket=bucket, Key=metrics_key,
                  Body=json.dumps(metrics, indent=2).encode("utf-8"))
    metrics_uri = f"s3://{bucket}/{metrics_key}"

    model_pkg = PyTorchModel(
        entry_point="inference.py",
        source_dir=str(SCRIPTS),
        framework_version=fw["version"],
        py_version=fw["py_version"],
        model_data=model_data,
        role=cfg["aws"]["role_arn"],
        sagemaker_session=session,
        env={"MODEL_KEY": model_key},
    )

    model_metrics = ModelMetrics(model_statistics=MetricsSource(
        s3_uri=metrics_uri, content_type="application/json"))

    pkg = model_pkg.register(
        content_types=["application/x-image", "image/jpeg",
                       "image/png", "application/json"],
        response_types=["application/json"],
        # Serverless endpoints don't take instance_type, but the
        # SDK requires non-empty lists here:
        inference_instances=["ml.t2.medium"],
        transform_instances=["ml.m5.xlarge"],
        model_package_group_name=cfg["sagemaker"]["model_package_group"],
        approval_status="Approved",     # auto-approve so deploy script picks it up
        model_metrics=model_metrics,
        description=f"Multi-model winner: {model_key} (mAP50={metrics.get('mAP50')})",
    )
    return pkg.model_package_arn


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",   default=None)
    parser.add_argument("--register", action="store_true",
                        help="If the final model passes the mAP threshold, "
                             "register it in the SageMaker Model Registry.")
    parser.add_argument("--skip-train", action="store_true",
                        help="Don't run a final training pass; just register "
                             "the HPO best model directly.")
    args = parser.parse_args()

    cfg     = load_config(args.config)
    region  = cfg["aws"]["region"]
    bucket  = cfg["aws"]["s3"]["bucket"]
    raw_pfx = cfg["aws"]["s3"]["prefix_raw"]
    session = sagemaker.Session(boto_session=boto3.Session(region_name=region))
    sm      = sagemaker_client(region)

    winner = _pick_winner(_read_hpo_results())
    key    = winner["model_key"]
    LOG.info("Winner: %s  best_obj=%s", key, winner["best_objective_value"])

    if args.skip_train:
        model_data = winner["best_model_data"]
        metrics    = {"mAP50": float(winner["best_objective_value"])}
    else:
        # Final full-budget training using winner's hyperparameters
        est = _build_final_estimator(cfg, key, winner.get("best_hyperparameters", {}),
                                     session)
        job_name = f"weld-fin-{key.replace('_','-')}-{int(time.time())}"
        LOG.info("Submitting final training job: %s", job_name)
        est.fit(inputs=_training_inputs(bucket, raw_pfx),
                job_name=job_name, wait=False, logs=None)
        poll_progress(
            describe_fn=lambda: sm.describe_training_job(TrainingJobName=job_name),
            status_path=["TrainingJobStatus"],
            terminal_states=("Completed", "Failed", "Stopped"),
            desc=f"Final {key}",
            poll_seconds=30,
        )
        desc       = sm.describe_training_job(TrainingJobName=job_name)
        if desc["TrainingJobStatus"] != "Completed":
            raise SystemExit(f"Final training failed: {desc.get('FailureReason')}")
        model_data = desc["ModelArtifacts"]["S3ModelArtifacts"]
        metrics    = _read_metrics_from_job(sm, job_name, region)

    summary = {
        "model_key":   key,
        "model_data":  model_data,
        "metrics":     metrics,
        "winner_meta": winner,
    }
    out_local = REPO_ROOT / "winner.json"
    out_local.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    LOG.info("Wrote %s", out_local)

    # Optional: register
    if args.register:
        thr = float(cfg["evaluation"]["metric_threshold_map50"])
        map50 = float(metrics.get("mAP50", 0.0))
        if map50 < thr:
            LOG.warning("mAP50=%.4f < threshold=%.4f -- NOT registering", map50, thr)
            return
        pkg_arn = _register(cfg, model_data, metrics, key, session)
        LOG.info("Registered: %s", pkg_arn)
        summary["model_package_arn"] = pkg_arn
        out_local.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
