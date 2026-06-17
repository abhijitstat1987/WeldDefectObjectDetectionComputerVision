"""
register_model.py
==================
STEP 5 -- "Model Evaluation & Registration" block of the architecture.

Registers a trained YOLO model into the SageMaker Model Registry as a new
ModelPackage inside a ModelPackageGroup.

Why use the Model Registry?
---------------------------
- Centralised, versioned catalogue of all models.
- Approval workflow ("PendingManualApproval" -> "Approved").
- The deploy script (`deploy.py`) only deploys *Approved* packages.

Usage
-----
    python -m scripts.register_model \
        --model-data-s3 s3://<bucket>/outputs/.../model.tar.gz \
        --metrics-s3    s3://<bucket>/outputs/.../metrics.json
"""
from __future__ import annotations

import argparse
import json

import sagemaker
from sagemaker.model import Model
from sagemaker.model_metrics import MetricsSource, ModelMetrics

from scripts.aws_helpers import ecr_image_uri, sagemaker_client
from scripts.utils import get_logger, load_config

LOG = get_logger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def ensure_model_package_group(client, name: str) -> None:
    """Create the package group on first use; idempotent thereafter."""
    try:
        client.describe_model_package_group(ModelPackageGroupName=name)
        LOG.info("Model package group already exists: %s", name)
    except client.exceptions.ClientError:
        client.create_model_package_group(
            ModelPackageGroupName=name,
            ModelPackageGroupDescription="YOLO weld defect detection",
        )
        LOG.info("Created model package group: %s", name)


def _build_metrics(metrics_s3: str | None) -> ModelMetrics | None:
    """Attach our metrics.json so it shows up in the Registry UI."""
    if not metrics_s3:
        return None
    return ModelMetrics(
        model_statistics=MetricsSource(
            s3_uri=metrics_s3, content_type="application/json"
        )
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--model-data-s3", required=True,
                        help="S3 URI of model.tar.gz from training job")
    parser.add_argument("--metrics-s3", default=None,
                        help="Optional S3 URI of metrics.json")
    parser.add_argument(
        "--approval-status",
        choices=["Approved", "PendingManualApproval", "Rejected"],
        default="PendingManualApproval",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)

    # STEP 1 -- ensure the package group exists
    sm_client = sagemaker_client(cfg["aws"]["region"])
    group     = cfg["sagemaker"]["model_package_group"]
    ensure_model_package_group(sm_client, group)

    # STEP 2 -- wrap the trained artefact in a Model object
    image_uri = ecr_image_uri(
        cfg["aws"]["account_id"], cfg["aws"]["region"],
        cfg["aws"]["ecr"]["repository"], cfg["aws"]["ecr"]["image_tag"],
    )
    model = Model(
        image_uri=image_uri,
        model_data=args.model_data_s3,
        role=cfg["aws"]["role_arn"],
        sagemaker_session=sagemaker.Session(),
    )

    # STEP 3 -- register
    mp = model.register(
        content_types=["application/x-image", "application/json"],
        response_types=["application/json"],
        inference_instances=[cfg["sagemaker"]["endpoint"]["instance_type"]],
        transform_instances=["ml.m5.xlarge"],
        model_package_group_name=group,
        approval_status=args.approval_status,
        model_metrics=_build_metrics(args.metrics_s3),
        description="YOLO weld defect detection",
    )

    print(json.dumps({
        "model_package_arn":   mp.model_package_arn,
        "model_package_group": group,
        "approval_status":     args.approval_status,
    }, indent=2))


if __name__ == "__main__":
    main()
