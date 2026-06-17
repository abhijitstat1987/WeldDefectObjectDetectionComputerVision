"""
scripts.deploy_serverless
==========================
PHASE 4 of the multi-model flow: DEPLOY (Serverless Inference).

Deploys the latest *Approved* ModelPackage in the configured Model Package
Group to a SageMaker **Serverless Inference** endpoint. Serverless means:
    * $0 cost when no traffic
    * No instance_type to pick
    * Cold-start ~10-30 s after 15 min of idle
    * Pay-per-millisecond when invoked + per-request fee

Why use this here?
------------------
The multi-model winner is mainly for offline / batch inference; we keep a
serverless endpoint around as a cheap "cloud fallback" alongside any future
edge deployment. Always-on g4dn.xlarge would cost ~$540/mo for nothing.

Usage
-----
    python -m scripts.deploy_serverless
    python -m scripts.deploy_serverless --package-arn arn:... --memory 6144
"""
from __future__ import annotations

import argparse
import time

import boto3
import sagemaker
from sagemaker.model           import ModelPackage
from sagemaker.serverless      import ServerlessInferenceConfig

from scripts.aws_helpers import sagemaker_client
from scripts.progress    import poll_progress
from scripts.utils       import get_logger, load_config

LOG = get_logger(__name__)


def _latest_approved(client, group: str) -> str:
    resp = client.list_model_packages(
        ModelPackageGroupName=group,
        ModelApprovalStatus="Approved",
        SortBy="CreationTime", SortOrder="Descending", MaxResults=1,
    )
    pkgs = resp.get("ModelPackageSummaryList", [])
    if not pkgs:
        raise RuntimeError(f"No Approved packages in group '{group}'")
    return pkgs[0]["ModelPackageArn"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",         default=None)
    parser.add_argument("--package-arn",    default=None)
    parser.add_argument("--endpoint-name",  default=None)
    parser.add_argument("--memory",   type=int, default=None,
                        help="Memory in MB (one of 1024/2048/3072/4096/5120/6144)")
    parser.add_argument("--max-concurrency", type=int, default=None)
    args = parser.parse_args()

    cfg     = load_config(args.config)
    region  = cfg["aws"]["region"]
    sm      = sagemaker_client(region)
    session = sagemaker.Session(boto_session=boto3.Session(region_name=region))

    group   = cfg["sagemaker"]["model_package_group"]
    pkg_arn = args.package_arn or _latest_approved(sm, group)
    LOG.info("Deploying %s", pkg_arn)

    ep_cfg = cfg["sagemaker"]["serverless_endpoint"]
    endpoint_name = args.endpoint_name or ep_cfg["name"]
    memory = int(args.memory or ep_cfg["memory_size_mb"])
    max_concurrency = int(args.max_concurrency or ep_cfg["max_concurrency"])

    model_pkg = ModelPackage(
        role=cfg["aws"]["role_arn"],
        model_package_arn=pkg_arn,
        sagemaker_session=session,
    )
    serverless = ServerlessInferenceConfig(
        memory_size_in_mb=memory,
        max_concurrency=max_concurrency,
    )
    LOG.info("Endpoint=%s memory=%d max_concurrency=%d",
             endpoint_name, memory, max_concurrency)

    model_pkg.deploy(
        endpoint_name=endpoint_name,
        serverless_inference_config=serverless,
        wait=False,
    )

    poll_progress(
        describe_fn=lambda: sm.describe_endpoint(EndpointName=endpoint_name),
        status_path=["EndpointStatus"],
        terminal_states=("InService", "Failed", "OutOfService"),
        desc=f"Endpoint {endpoint_name}",
        poll_seconds=20,
    )
    LOG.info("Serverless endpoint live: %s", endpoint_name)


if __name__ == "__main__":
    main()
