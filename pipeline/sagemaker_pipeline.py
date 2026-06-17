r"""
sagemaker_pipeline.py
======================
THE PRIMARY WAY to run training in the cloud.

This file defines a SageMaker Pipeline that orchestrates the full lifecycle:

    +-------------+     +--------+     +----------+     +--------------+
    | Preprocess  | --> | Train  | --> | Evaluate | --> | Condition    |
    | (Processing)|     | (YOLO  |     | (extract |     | mAP50 >= T ? |
    |             |     |  job)  |     | metrics) |     |              |
    +-------------+     +--------+     +----------+     +------+-------+
                                                              |
                                              if pass        / \      else
                                              +------------+/   \-----+
                                              | Register   |          | FailStep
                                              | Model      |          |
                                              +------------+          +--------+

NO-DOCKER MODE (current)
------------------------
This file uses SageMaker's pre-built PyTorch Deep Learning Containers (DLC)
via the high-level `PyTorch` / `PyTorchProcessor` / `PyTorchModel` APIs.

Why no Docker?
    * Nothing to build, nothing to push to ECR.
    * AWS keeps the base image patched.
    * Extra deps (ultralytics, pyyaml, ...) are listed in
      scripts/requirements-training.txt and pip-installed at job start
      (~30 s cold-start overhead).
    * Framework upgrade = bump the version in config.yaml. Done.

Why use Pipelines?
------------------
- Repeatability: the whole flow is one declarative definition.
- Lineage: every artefact is tracked in SageMaker Lineage.
- Triggers: a Lambda / EventBridge rule starts the pipeline on new data.
- Governance: the ConditionStep prevents bad models reaching the registry.

CLI
---
    python -m pipeline.sagemaker_pipeline upsert    # create / update definition
    python -m pipeline.sagemaker_pipeline start     # start a fresh execution
    python -m pipeline.sagemaker_pipeline describe  # print JSON definition
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import sagemaker
import boto3
from sagemaker.model_metrics import MetricsSource, ModelMetrics
from sagemaker.processing import ProcessingInput, ProcessingOutput
from sagemaker.pytorch import PyTorch, PyTorchModel
from sagemaker.pytorch.processing import PyTorchProcessor
from sagemaker.workflow.condition_step import ConditionStep
from sagemaker.workflow.conditions import ConditionGreaterThanOrEqualTo
from sagemaker.workflow.fail_step import FailStep
from sagemaker.workflow.functions import JsonGet, Join
from sagemaker.workflow.model_step import ModelStep
from sagemaker.workflow.parameters import (
    ParameterFloat,
    ParameterInteger,
    ParameterString,
)
from sagemaker.workflow.pipeline import Pipeline
from sagemaker.workflow.pipeline_context import PipelineSession
from sagemaker.workflow.properties import PropertyFile
from sagemaker.workflow.steps import ProcessingStep, TrainingStep
from sagemaker.inputs import TrainingInput

from scripts.aws_helpers import sagemaker_client
from scripts.progress import poll_progress
from scripts.utils import get_logger, load_config, s3_uri

LOG = get_logger(__name__)

# Resolve key directories once -- the PyTorch/PyTorchProcessor APIs need
# absolute paths to source_dir / dependencies.
REPO_ROOT     = Path(__file__).resolve().parents[1]
SCRIPTS_DIR   = REPO_ROOT / "scripts"
TRAIN_REQS    = SCRIPTS_DIR / "requirements-training.txt"


# ===========================================================================
# STEP DEFINITIONS  --  each function builds ONE step (kept small & readable)
# ===========================================================================
def _parameters(cfg: dict):
    """Pipeline parameters (overridable per execution from the UI / SDK)."""
    return {
        "input_data": ParameterString(
            name="InputDataUri",
            default_value=s3_uri(cfg["aws"]["s3"]["bucket"],
                                 cfg["aws"]["s3"]["prefix_raw"]),
        ),
        "epochs":   ParameterInteger(name="Epochs", default_value=int(cfg["model"]["epochs"])),
        "imgsz":    ParameterInteger(name="Imgsz",  default_value=int(cfg["model"]["imgsz"])),
        "batch":    ParameterInteger(name="Batch",  default_value=int(cfg["model"]["batch"])),
        "map_thr":  ParameterFloat(name="Map50Threshold",
                                   default_value=float(cfg["evaluation"]["metric_threshold_map50"])),
        "approval": ParameterString(name="ModelApprovalStatus",
                                    default_value="PendingManualApproval"),
    }


def _processor(cfg: dict, session: PipelineSession) -> PyTorchProcessor:
    """
    Shared PyTorchProcessor used by both the Preprocess and Eval steps.
    Uses a pre-built CPU-only PyTorch DLC -- no Docker needed.
    """
    p = cfg["sagemaker"]["processing"]
    fw = cfg["sagemaker"]["framework"]
    return PyTorchProcessor(
        framework_version=fw["version"],
        py_version=fw["py_version"],
        role=cfg["aws"]["role_arn"],
        instance_count=p["instance_count"],
        instance_type=p["instance_type"],
        volume_size_in_gb=p["volume_size_gb"],
        sagemaker_session=session,
        base_job_name="weld-pipeline",
    )


# ---------------------------------------------------------------------------
# Preprocess step
# ---------------------------------------------------------------------------
def _step_preprocess(cfg, params, processor) -> ProcessingStep:
    bucket  = cfg["aws"]["s3"]["bucket"]
    raw_pfx = cfg["aws"]["s3"]["prefix_raw"]
    out_pfx = cfg["aws"]["s3"]["prefix_processed"]

    # PyTorchProcessor.run() returns step_args that we wrap in a ProcessingStep.
    # source_dir bundles the whole scripts/ folder; entry script is preprocess.py.
    step_args = processor.run(
        code="preprocess.py",
        source_dir=str(SCRIPTS_DIR),
        inputs=[
            ProcessingInput(source=params["input_data"],
                            destination="/opt/ml/processing/input/data"),
            ProcessingInput(source=s3_uri(bucket, raw_pfx, "data.yaml"),
                            destination="/opt/ml/processing/input/config"),
        ],
        outputs=[
            ProcessingOutput(output_name="train",  source="/opt/ml/processing/output/train",
                             destination=s3_uri(bucket, out_pfx, "train")),
            ProcessingOutput(output_name="valid",  source="/opt/ml/processing/output/valid",
                             destination=s3_uri(bucket, out_pfx, "valid")),
            ProcessingOutput(output_name="test",   source="/opt/ml/processing/output/test",
                             destination=s3_uri(bucket, out_pfx, "test")),
            ProcessingOutput(output_name="config", source="/opt/ml/processing/output",
                             destination=s3_uri(bucket, out_pfx, "config")),
        ],
        arguments=["--drop-empty"],
    )
    return ProcessingStep(name="Preprocess", step_args=step_args)


# ---------------------------------------------------------------------------
# Train step  (this is the **cloud training** the user asked for)
# ---------------------------------------------------------------------------
def _step_train(cfg, params, session, step_pre) -> TrainingStep:
    t       = cfg["sagemaker"]["training"]
    fw      = cfg["sagemaker"]["framework"]
    bucket  = cfg["aws"]["s3"]["bucket"]
    out_pfx = cfg["aws"]["s3"]["prefix_outputs"]
    m       = cfg["model"]

    # PyTorch estimator pulls the pre-built GPU DLC -- no custom image needed.
    estimator = PyTorch(
        entry_point="train.py",
        source_dir=str(SCRIPTS_DIR),
        framework_version=fw["version"],
        py_version=fw["py_version"],
        role=cfg["aws"]["role_arn"],
        instance_count=t["instance_count"],
        instance_type=t["instance_type"],            # GPU (e.g. ml.g4dn.xlarge)
        volume_size=t["volume_size_gb"],
        max_run=t["max_run_seconds"],
        output_path=s3_uri(bucket, out_pfx),
        base_job_name="weld-train",
        sagemaker_session=session,
        hyperparameters={
            "arch":      m["arch"],
            "epochs":    params["epochs"],
            "imgsz":     params["imgsz"],
            "batch":     params["batch"],
            "workers":   m["workers"],
            "optimizer": m["optimizer"],
            "lr0":       m["lr0"],
            "patience":  m["patience"],
        },
        environment={"PYTHONUNBUFFERED": "1"},
        enable_sagemaker_metrics=True,
    )

    # Wire the processed-data prefix in as the "training" channel.
    return TrainingStep(
        name="Train",
        estimator=estimator,
        inputs={
            "training": TrainingInput(
                s3_data=step_pre.properties.ProcessingOutputConfig
                                .Outputs["config"].S3Output.S3Uri,
            ),
            "config": TrainingInput(
                s3_data=step_pre.properties.ProcessingOutputConfig
                                .Outputs["config"].S3Output.S3Uri,
            ),
        },
    )


# ---------------------------------------------------------------------------
# Evaluate step  --  extracts metrics.json from model.tar.gz for ConditionStep
# ---------------------------------------------------------------------------
def _step_evaluate(cfg, processor, step_train):
    bucket  = cfg["aws"]["s3"]["bucket"]
    out_pfx = cfg["aws"]["s3"]["prefix_outputs"]

    metrics_prop = PropertyFile(
        name="EvaluationReport", output_name="evaluation", path="metrics.json"
    )

    step_args = processor.run(
        code="_extract_metrics.py",
        source_dir=str(SCRIPTS_DIR),
        inputs=[ProcessingInput(
            source=step_train.properties.ModelArtifacts.S3ModelArtifacts,
            destination="/opt/ml/processing/model",
        )],
        outputs=[ProcessingOutput(
            output_name="evaluation",
            source="/opt/ml/processing/evaluation",
            destination=s3_uri(bucket, out_pfx, "evaluation"),
        )],
    )
    step = ProcessingStep(
        name="EvaluateMetrics",
        step_args=step_args,
        property_files=[metrics_prop],
    )
    return step, metrics_prop


# ---------------------------------------------------------------------------
# Register + Condition steps
# ---------------------------------------------------------------------------
def _step_register(cfg, params, session, step_train, step_eval) -> ModelStep:
    """
    Register the trained model -- runs only when mAP is high enough.
    Uses PyTorchModel so the registered package carries a reference to the
    correct PyTorch DLC inference image automatically.
    """
    fw = cfg["sagemaker"]["framework"]
    model = PyTorchModel(
        entry_point="inference.py",
        source_dir=str(SCRIPTS_DIR),
        framework_version=fw["version"],
        py_version=fw["py_version"],
        model_data=step_train.properties.ModelArtifacts.S3ModelArtifacts,
        role=cfg["aws"]["role_arn"],
        sagemaker_session=session,
    )

    metrics_uri = Join(on="/", values=[
        step_eval.properties.ProcessingOutputConfig
                 .Outputs["evaluation"].S3Output.S3Uri,
        "metrics.json",
    ])
    model_metrics = ModelMetrics(model_statistics=MetricsSource(
        s3_uri=metrics_uri, content_type="application/json"
    ))

    register_args = model.register(
        content_types=["application/x-image", "application/json"],
        response_types=["application/json"],
        inference_instances=[cfg["sagemaker"]["endpoint"]["instance_type"]],
        transform_instances=["ml.m5.xlarge"],
        model_package_group_name=cfg["sagemaker"]["model_package_group"],
        approval_status=params["approval"],
        model_metrics=model_metrics,
        description="YOLO weld defect detection",
    )
    return ModelStep(name="RegisterModel", step_args=register_args)


def _step_condition(params, step_eval, metrics_prop, step_register) -> ConditionStep:
    """Gate registration on mAP50 >= threshold."""
    cond = ConditionGreaterThanOrEqualTo(
        left=JsonGet(step_name=step_eval.name,
                     property_file=metrics_prop, json_path="mAP50"),
        right=params["map_thr"],
    )
    fail = FailStep(
        name="ModelBelowThreshold",
        error_message=Join(on=" ",
                           values=["mAP@0.5 below threshold", params["map_thr"]]),
    )
    return ConditionStep(
        name="CheckMap50",
        conditions=[cond],
        if_steps=[step_register],
        else_steps=[fail],
    )


# ===========================================================================
# Public API: build the Pipeline object
# ===========================================================================
def build_pipeline(cfg: dict) -> Pipeline:
    # Pin the SageMaker session to the configured region so it does NOT silently
    # fall back to the AWS CLI's default region (which may be different from
    # where the bucket / role / stack live).
    boto_session = boto3.Session(region_name=cfg["aws"]["region"])
    session   = PipelineSession(boto_session=boto_session)
    params    = _parameters(cfg)
    processor = _processor(cfg, session)

    step_pre                  = _step_preprocess(cfg, params, processor)
    step_train                = _step_train(cfg, params, session, step_pre)
    step_eval, metrics_prop   = _step_evaluate(cfg, processor, step_train)
    step_register             = _step_register(cfg, params, session,
                                               step_train, step_eval)
    step_cond                 = _step_condition(params, step_eval, metrics_prop,
                                                step_register)

    return Pipeline(
        name=cfg["sagemaker"]["pipeline_name"],
        parameters=list(params.values()),
        steps=[step_pre, step_train, step_eval, step_cond],
        sagemaker_session=session,
    )


# ===========================================================================
# CLI
# ===========================================================================
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["upsert", "start", "describe"])
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    cfg      = load_config(args.config)
    pipeline = build_pipeline(cfg)

    if args.action == "upsert":
        pipeline.upsert(role_arn=cfg["aws"]["role_arn"])
        LOG.info("Upserted pipeline: %s", pipeline.name)
    elif args.action == "start":
        execution = pipeline.start()
        LOG.info("Started execution: %s", execution.arn)

        # Live progress: poll the execution status until it terminates.
        sm = sagemaker_client(cfg["aws"]["region"])
        poll_progress(
            describe_fn=lambda: sm.describe_pipeline_execution(
                PipelineExecutionArn=execution.arn,
            ),
            status_path=["PipelineExecutionStatus"],
            terminal_states=("Succeeded", "Failed", "Stopped"),
            desc=f"Pipeline {pipeline.name}",
            poll_seconds=30,
        )
    else:  # describe
        print(json.dumps(json.loads(pipeline.definition()), indent=2))


if __name__ == "__main__":
    main()
