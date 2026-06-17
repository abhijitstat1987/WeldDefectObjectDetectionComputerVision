"""
deploy.py
=================
STEP 6 -- "Deployment" block of the architecture.

Deploys the latest *Approved* model package to a SageMaker real-time endpoint
with **data capture** enabled (so Model Monitor can compare future requests
against the training baseline).

Workflow
--------
    1. Look up the most recent Approved ModelPackage in our group.
    2. Wrap it in a ModelPackage object.
    3. Deploy with `data_capture_config=...` -- a percentage of in/out payloads
       is stored to S3 under `monitoring/data-capture/`.

Usage
-----
    python -m scripts.deploy                       # auto-pick latest approved
    python -m scripts.deploy --package-arn arn:... # pin a specific version
"""
from __future__ import annotations

import argparse

import sagemaker
from sagemaker.model import ModelPackage
from sagemaker.model_monitor import DataCaptureConfig

from scripts.aws_helpers import sagemaker_client
from scripts.progress import poll_progress
from scripts.utils import get_logger, load_config, s3_uri

LOG = get_logger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def latest_approved_package(client, group: str) -> str:
    """Return the ARN of the most recently approved package in `group`."""
    resp = client.list_model_packages(
        ModelPackageGroupName=group,
        ModelApprovalStatus="Approved",
        SortBy="CreationTime",
        SortOrder="Descending",
        MaxResults=1,
    )
    pkgs = resp.get("ModelPackageSummaryList", [])
    if not pkgs:
        raise RuntimeError(f"No Approved model packages in group '{group}'")
    return pkgs[0]["ModelPackageArn"]


def _build_data_capture(cfg: dict, session: sagemaker.Session) -> DataCaptureConfig:
    """Configure where SageMaker stores captured request/response payloads."""
    bucket            = cfg["aws"]["s3"]["bucket"]
    monitoring_prefix = cfg["aws"]["s3"]["prefix_monitoring"]
    sampling_pct      = cfg["sagemaker"]["endpoint"].get("data_capture_sampling_pct", 30)
    return DataCaptureConfig(
        enable_capture=True,
        sampling_percentage=sampling_pct,
        destination_s3_uri=s3_uri(bucket, monitoring_prefix, "data-capture"),
        sagemaker_session=session,
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--package-arn", default=None,
                        help="If omitted, deploys the latest Approved package.")
    parser.add_argument("--endpoint-name", default=None)
    args = parser.parse_args()

    cfg     = load_config(args.config)
    sm      = sagemaker_client(cfg["aws"]["region"])
    session = sagemaker.Session()

    # STEP 1 -- decide which package to deploy
    group   = cfg["sagemaker"]["model_package_group"]
    pkg_arn = args.package_arn or latest_approved_package(sm, group)
    LOG.info("Deploying %s", pkg_arn)

    # STEP 2 -- create / update the endpoint
    model_pkg = ModelPackage(
        role=cfg["aws"]["role_arn"],
        model_package_arn=pkg_arn,
        sagemaker_session=session,
    )

    ep_cfg = cfg["sagemaker"]["endpoint"]
    endpoint_name = args.endpoint_name or ep_cfg["name"]

    # Deploy asynchronously so we can drive our own progress bar.
    model_pkg.deploy(
        initial_instance_count=ep_cfg["initial_instance_count"],
        instance_type=ep_cfg["instance_type"],
        endpoint_name=endpoint_name,
        data_capture_config=_build_data_capture(cfg, session),
        wait=False,
    )

    # STEP 3 -- poll EndpointStatus with a progress bar (Creating -> InService)
    poll_progress(
        describe_fn=lambda: sm.describe_endpoint(EndpointName=endpoint_name),
        status_path=["EndpointStatus"],
        terminal_states=("InService", "Failed", "OutOfService"),
        desc=f"Endpoint {endpoint_name}",
        poll_seconds=20,
    )
    LOG.info("Endpoint deployed: %s", endpoint_name)


if __name__ == "__main__":
    main()
