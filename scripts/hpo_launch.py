"""
scripts.hpo_launch
===================
PHASE 2 of the multi-model flow: HPO.

For each surviving model (top-N from the screening phase), submit a
SageMaker `HyperparameterTuner` (Bayesian) with `hpo.tune.max_jobs` trials
and parallelism = `hpo.tune.max_parallel` (forced to 1 on this account
because of the g4dn.xlarge training quota).

Search space
------------
Read from `config.yaml -> hpo.search_space.<family>` where `family` is
"yolo" or "torchvision" (defined by the adapter).

Spot training is enabled by default to cut cost ~70%.

Output
------
`hpo_results.json` describing the best trial per tuner (model_key, best
hyperparameters, validation:mAP_0.5, S3 model artifact URI).

Usage
-----
    # Run HPO on the top-2 models from screen_results.json
    python -m scripts.hpo_launch

    # Or pin which models explicitly
    python -m scripts.hpo_launch --models yolov8s,fasterrcnn_r50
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
from sagemaker.tuner import (
    CategoricalParameter,
    ContinuousParameter,
    HyperparameterTuner,
    IntegerParameter,
)

from scripts.aws_helpers import sagemaker_client
from scripts.progress    import poll_progress
from scripts.utils       import get_logger, load_config, s3_uri

LOG       = get_logger(__name__)
REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS   = REPO_ROOT / "scripts"


# ---------------------------------------------------------------------------
# Search-space conversion (config dict -> SageMaker tuner Parameter objects)
# ---------------------------------------------------------------------------
def _convert_space(space: Dict[str, dict]) -> Dict[str, Any]:
    """Translate the YAML search-space spec into HyperparameterTuner params."""
    out: Dict[str, Any] = {}
    for name, spec in space.items():
        t = spec["type"]
        if   t == "continuous":
            out[name] = ContinuousParameter(spec["min"], spec["max"])
        elif t == "continuous-log":
            out[name] = ContinuousParameter(spec["min"], spec["max"],
                                            scaling_type="Logarithmic")
        elif t == "integer":
            out[name] = IntegerParameter(spec["min"], spec["max"])
        elif t == "categorical":
            # Tuner accepts ints/strs/floats here, SDK serialises to strings.
            out[name] = CategoricalParameter([str(v) for v in spec["values"]])
        else:
            raise ValueError(f"Unknown search-space type: {t} for {name}")
    return out


# ---------------------------------------------------------------------------
# Estimator + Tuner factories
# ---------------------------------------------------------------------------
def _family_of(cfg: dict, key: str) -> str:
    """Find the adapter family ('yolo' | 'torchvision') for a model key."""
    for m in cfg["models"]:
        if m["key"] == key:
            return m["adapter"]
    raise KeyError(f"Unknown model key in config.yaml: {key}")


def _build_tuner(cfg: dict, model_key: str, session: sagemaker.Session
                 ) -> HyperparameterTuner:
    fw  = cfg["sagemaker"]["framework"]
    t   = cfg["sagemaker"]["training"]
    s3c = cfg["aws"]["s3"]
    h   = cfg["hpo"]["tune"]
    fam = _family_of(cfg, model_key)
    space = _convert_space(cfg["hpo"]["search_space"][fam])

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
                           "hpo", model_key),
        base_job_name=f"weld-hpo-{model_key.replace('_','-')}",
        sagemaker_session=session,
        # Non-tunable hyperparams (the tuner mutates the ones in `space`)
        hyperparameters={
            "model-name": model_key,
            "epochs":     h["epochs"],
            "imgsz":      640,
            "workers":    4,
            "device":     "0",
            "patience":   10,
        },
        environment={"PYTHONUNBUFFERED": "1"},
        enable_sagemaker_metrics=True,
    )
    if h["use_spot"]:
        estimator_kwargs["use_spot_instances"] = True
        estimator_kwargs["max_run"]  = int(t["max_run_seconds"])
        estimator_kwargs["max_wait"] = int(t["max_run_seconds"])
    else:
        estimator_kwargs["max_run"]  = int(t["max_run_seconds"])

    estimator = PyTorch(**estimator_kwargs)

    # SageMaker scrapes the metric value from each job's CloudWatch logs using
    # this regex. Our adapters log lines like:
    #   "validation:mAP_0.5=0.6731 validation:mAP_0.5_0.95=0.4112"
    metric_definitions = [
        {"Name": "validation:mAP_0.5",
         "Regex": r"validation:mAP_0\.5=([0-9\.]+)"},
        {"Name": "validation:mAP_0.5_0.95",
         "Regex": r"validation:mAP_0\.5_0\.95=([0-9\.]+)"},
        {"Name": "loss:train",
         "Regex": r"loss:train=([0-9\.]+)"},
    ]

    return HyperparameterTuner(
        estimator=estimator,
        objective_metric_name=h["objective_metric"],
        objective_type=h["objective_type"],
        hyperparameter_ranges=space,
        metric_definitions=metric_definitions,
        max_jobs=int(h["max_jobs"]),
        max_parallel_jobs=int(h["max_parallel"]),
        strategy=h["strategy"],
        base_tuning_job_name=f"weld-hpo-{model_key.replace('_','-')}",
    )


def _training_inputs(bucket: str, raw_prefix: str) -> Dict[str, TrainingInput]:
    return {
        "training": TrainingInput(
            s3_data=s3_uri(bucket, raw_prefix),
            distribution="FullyReplicated", s3_data_type="S3Prefix"),
        "config": TrainingInput(
            s3_data=s3_uri(bucket, raw_prefix, "data.yaml"),
            distribution="FullyReplicated", s3_data_type="S3Prefix"),
    }


# ---------------------------------------------------------------------------
# Resolve which models to tune (default: top-N from screen_results.json)
# ---------------------------------------------------------------------------
def _resolve_targets(cfg: dict, override: str | None) -> List[str]:
    if override:
        return [k.strip() for k in override.split(",") if k.strip()]
    screen_path = REPO_ROOT / "screen_results.json"
    if not screen_path.exists():
        raise SystemExit(
            "screen_results.json not found. Run "
            "`python -m scripts.screen_models` first or pass --models.")
    rows = json.loads(screen_path.read_text(encoding="utf-8"))
    completed = [r for r in rows if r.get("status") == "Completed"
                                 and r.get("metrics", {}).get("mAP50") is not None]
    completed.sort(key=lambda r: r["metrics"].get("mAP50", 0.0), reverse=True)
    keep_n = int(cfg["hpo"]["screen"]["keep_top_n"])
    return [r["model_key"] for r in completed[:keep_n]]


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",  default=None)
    parser.add_argument("--models",  default=None,
                        help="Comma-separated model keys (default: top-N from "
                             "screen_results.json)")
    parser.add_argument("--no-wait", dest="wait", action="store_false",
                        default=True)
    args = parser.parse_args()

    cfg     = load_config(args.config)
    region  = cfg["aws"]["region"]
    bucket  = cfg["aws"]["s3"]["bucket"]
    raw_pfx = cfg["aws"]["s3"]["prefix_raw"]
    session = sagemaker.Session(boto_session=boto3.Session(region_name=region))
    sm      = sagemaker_client(region)
    inputs  = _training_inputs(bucket, raw_pfx)

    targets = _resolve_targets(cfg, args.models)
    if not targets:
        raise SystemExit("No HPO targets resolved.")
    LOG.info("HPO targets: %s", targets)

    results: List[Dict[str, Any]] = []
    timestamp = int(time.time())

    for key in targets:
        tuner = _build_tuner(cfg, key, session)
        job_name = f"weld-hpo-{key.replace('_','-')}-{timestamp}"[:32]
        LOG.info("Launching tuner %s (max_jobs=%d, parallel=%d)",
                 job_name, tuner.max_jobs, tuner.max_parallel_jobs)
        tuner.fit(inputs=inputs, job_name=job_name, wait=False, logs=False,
                  include_cls_metadata=False)

        if args.wait:
            poll_progress(
                describe_fn=lambda jn=job_name: sm.describe_hyper_parameter_tuning_job(
                    HyperParameterTuningJobName=jn),
                status_path=["HyperParameterTuningJobStatus"],
                terminal_states=("Completed", "Failed", "Stopped"),
                desc=f"Tuner {key}",
                poll_seconds=60,
            )
            desc = sm.describe_hyper_parameter_tuning_job(
                HyperParameterTuningJobName=job_name)
            best = desc.get("BestTrainingJob", {}) or {}
            best_jn = best.get("TrainingJobName")
            best_val = (best.get("FinalHyperParameterTuningJobObjectiveMetric")
                        or {}).get("Value")
            best_artifact = None
            best_hp = {}
            if best_jn:
                bd = sm.describe_training_job(TrainingJobName=best_jn)
                best_artifact = bd.get("ModelArtifacts", {}).get("S3ModelArtifacts")
                best_hp = bd.get("HyperParameters", {})
            results.append({
                "model_key": key, "tuning_job": job_name,
                "best_training_job": best_jn,
                "best_objective_value": best_val,
                "best_hyperparameters": best_hp,
                "best_model_data": best_artifact,
            })
        else:
            results.append({
                "model_key": key, "tuning_job": job_name,
                "status": "Submitted",
            })

    out_local = REPO_ROOT / "hpo_results.json"
    out_local.write_text(json.dumps(results, indent=2), encoding="utf-8")
    LOG.info("Wrote %s", out_local)

    if args.wait:
        s3 = boto3.client("s3", region_name=region)
        key_s3 = f"{cfg['aws']['s3']['prefix_outputs'].rstrip('/')}/hpo/hpo_results.json"
        s3.put_object(Bucket=bucket, Key=key_s3,
                      Body=json.dumps(results, indent=2).encode("utf-8"))
        LOG.info("Uploaded s3://%s/%s", bucket, key_s3)


if __name__ == "__main__":
    main()
