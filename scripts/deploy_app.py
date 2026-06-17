"""
deploy_app.py
=================
Deploys the React + Express Ops UI to an EC2 t3.micro behind an Elastic IP.

Pipeline
--------
    1. Build the React frontend  (`npm run build` in app/web)
    2. Package the bundle        (server source + web/dist + config.yaml)
    3. Upload bundle to S3       (s3://<DataBucket>/app/bundle-<ts>.tar.gz)
    4. Generate a random 24-char Basic-Auth password
       and store it in SSM Parameter Store as a SecureString.
    5. Deploy / update the CFN stack `weld-defect-ops-app`
       (infra/ops-app.yaml) with the artefact key + SSM param name.
    6. Wait for stack -> CREATE_COMPLETE / UPDATE_COMPLETE.
    7. Print the public URL + credentials.

Idempotent: re-running uploads a fresh bundle and triggers an UpdateStack;
the EC2 user-data NEVER re-runs on UpdateStack (CFN's design). For now this
deploy script restarts only the stack metadata. If you need to ship new app
code without recreating the EC2 box, use `--ssh-push` (not implemented yet)
or terminate the EC2 instance (CFN auto-recreates it with the new bundle).
"""
from __future__ import annotations

import argparse
import io
import json
import os
import secrets
import string
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Iterable

import boto3
from botocore.exceptions import ClientError

from scripts.utils import get_logger, load_config

LOG = get_logger(__name__)

REPO_ROOT  = Path(__file__).resolve().parents[1]
APP_DIR    = REPO_ROOT / "app"
WEB_DIR    = APP_DIR / "web"
SERVER_DIR = APP_DIR / "server"
CFN_TEMPLATE = REPO_ROOT / "infra" / "ops-app.yaml"

STACK_NAME = "weld-defect-ops-app"
BASE_STACK = "weld-defect-base"
SSM_PARAM  = "/weld-defect/ops-app/basic-auth-pass"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _run(cmd: list[str], cwd: Path) -> None:
    LOG.info("$ %s   (cwd=%s)", " ".join(cmd), cwd)
    subprocess.run(cmd, cwd=str(cwd), check=True, shell=False)


def _npm_cmd() -> str:
    # On Windows npm is npm.cmd; on Linux/macOS it's npm.
    return "npm.cmd" if os.name == "nt" else "npm"


def _build_frontend() -> None:
    if not (WEB_DIR / "node_modules").exists():
        LOG.info("Installing frontend deps (first run)")
        _run([_npm_cmd(), "install", "--no-audit", "--no-fund"], cwd=WEB_DIR)
    LOG.info("Building React production bundle")
    _run([_npm_cmd(), "run", "build"], cwd=WEB_DIR)
    dist = WEB_DIR / "dist"
    if not dist.exists():
        raise SystemExit("frontend build did not produce app/web/dist/")
    LOG.info("Frontend build OK: %s", dist)


def _iter_server_files() -> Iterable[Path]:
    """Yield files that should ship with the server (NOT node_modules -- those
    are installed on the EC2 box so we get the right native binaries / OS)."""
    skip_dirs = {"node_modules", ".git", ".cache"}
    for root, dirs, files in os.walk(SERVER_DIR):
        dirs[:] = [d for d in dirs if d not in skip_dirs]
        for f in files:
            yield Path(root) / f


def _iter_web_dist_files() -> Iterable[Path]:
    dist = WEB_DIR / "dist"
    for root, _, files in os.walk(dist):
        for f in files:
            yield Path(root) / f


def _build_bundle(out_path: Path) -> Path:
    """tar.gz layout:
            ./app/server/...                   (source + package.json)
            ./app/web/dist/...                 (built React assets)
            ./config/config.yaml               (read by server/src/config.js)
    """
    LOG.info("Building bundle: %s", out_path)
    with tarfile.open(out_path, mode="w:gz") as tf:
        for p in _iter_server_files():
            arc = "app/" + str(p.relative_to(APP_DIR)).replace("\\", "/")
            tf.add(p, arcname=arc)
        for p in _iter_web_dist_files():
            arc = "app/" + str(p.relative_to(APP_DIR)).replace("\\", "/")
            tf.add(p, arcname=arc)
        cfg_src = REPO_ROOT / "config" / "config.yaml"
        tf.add(cfg_src, arcname="config/config.yaml")
        # Inference assets used by app/server/src/lib/repack.js to bake
        # code/inference.py into each deployed model.tar.gz.
        for rel in ("scripts/inference.py", "scripts/requirements-inference.txt"):
            src = REPO_ROOT / rel
            if src.exists():
                tf.add(src, arcname=rel)
    size_mb = out_path.stat().st_size / 1e6
    LOG.info("Bundle size: %.2f MB", size_mb)
    return out_path


def _upload_bundle(s3, bundle: Path, bucket: str) -> str:
    key = f"app/bundle-{int(time.time())}.tar.gz"
    LOG.info("Uploading -> s3://%s/%s", bucket, key)
    s3.upload_file(str(bundle), bucket, key)
    return key


def _build_sourcedir(out_path: Path) -> None:
    """Package scripts/ as `sourcedir.tar.gz` (the SageMaker source archive).

    This is the same artefact that PyTorch Estimator / PyTorchModel would
    auto-upload via SAGEMAKER_SUBMIT_DIRECTORY. The Ops server reuses it when
    launching training jobs / deploying models from the UI (since the server
    doesn't run Python and can't repackage on demand).
    """
    LOG.info("Building sourcedir.tar.gz from scripts/ -> %s", out_path)
    scripts_dir = REPO_ROOT / "scripts"
    with tarfile.open(out_path, mode="w:gz") as tf:
        for root, _, files in os.walk(scripts_dir):
            for f in files:
                if f.endswith((".pyc", ".pyo")) or "__pycache__" in root:
                    continue
                full = Path(root) / f
                # Flatten into archive root (mirroring `source_dir="scripts"`)
                arc = str(full.relative_to(scripts_dir)).replace("\\", "/")
                tf.add(full, arcname=arc)
    size_kb = out_path.stat().st_size / 1024
    LOG.info("Sourcedir size: %.1f KB", size_kb)


def _upload_sourcedir(s3, bucket: str) -> str:
    """Package + upload sourcedir.tar.gz with a stable + timestamped key.

    Writes a pointer to s3://<bucket>/sources/latest.txt so the Ops server can
    read it without re-running deploy_app.py.
    """
    local = REPO_ROOT / "app" / f"sourcedir-{int(time.time())}.tar.gz"
    try:
        _build_sourcedir(local)
        key = f"sources/sourcedir-{int(time.time())}.tar.gz"
        LOG.info("Uploading sourcedir -> s3://%s/%s", bucket, key)
        s3.upload_file(str(local), bucket, key)
        s3.put_object(Bucket=bucket, Key="sources/latest.txt",
                      Body=key.encode("utf-8"),
                      ContentType="text/plain")
        return key
    finally:
        local.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# SSM password
# ---------------------------------------------------------------------------
def _gen_password(n: int = 24) -> str:
    """URL-safe ASCII password; avoids ambiguous chars."""
    alphabet = string.ascii_letters + string.digits + "-_"
    return "".join(secrets.choice(alphabet) for _ in range(n))


def _put_password(ssm, name: str, value: str) -> None:
    LOG.info("Storing Basic-Auth password in SSM Parameter Store: %s", name)
    ssm.put_parameter(
        Name=name, Value=value, Type="SecureString", Overwrite=True,
        Description="HTTP Basic Auth password for the Weld-Defect Ops UI",
        Tier="Standard",
    )


def _get_password(ssm, name: str) -> str | None:
    try:
        r = ssm.get_parameter(Name=name, WithDecryption=True)
        return r["Parameter"]["Value"]
    except ClientError as e:
        if e.response["Error"]["Code"] == "ParameterNotFound":
            return None
        raise


# ---------------------------------------------------------------------------
# CloudFormation
# ---------------------------------------------------------------------------
def _get_base_outputs(cfn) -> dict[str, str]:
    r = cfn.describe_stacks(StackName=BASE_STACK)
    out = {}
    for o in r["Stacks"][0].get("Outputs", []):
        out[o["OutputKey"]] = o["OutputValue"]
    if "BucketName" not in out or "KmsKeyArn" not in out:
        raise SystemExit(f"Base stack {BASE_STACK!r} missing BucketName/KmsKeyArn outputs.")
    return out


def _stack_exists(cfn) -> bool:
    try:
        r = cfn.describe_stacks(StackName=STACK_NAME)
        status = r["Stacks"][0]["StackStatus"]
        if status.endswith("ROLLBACK_COMPLETE") or status == "ROLLBACK_FAILED":
            LOG.warning("Existing stack is in %s -- deleting before redeploy.", status)
            cfn.delete_stack(StackName=STACK_NAME)
            waiter = cfn.get_waiter("stack_delete_complete")
            waiter.wait(StackName=STACK_NAME)
            return False
        return True
    except ClientError as e:
        if "does not exist" in str(e):
            return False
        raise


def _deploy_stack(cfn, *, bucket: str, app_key: str, endpoint: str,
                  kms_arn: str, ba_user: str,
                  vpc_id: str, subnet_id: str,
                  sm_role_arn: str, source_dir_key: str) -> dict[str, str]:
    template = CFN_TEMPLATE.read_text(encoding="utf-8")
    params = [
        {"ParameterKey": "DataBucket",            "ParameterValue": bucket},
        {"ParameterKey": "AppBundleKey",          "ParameterValue": app_key},
        {"ParameterKey": "EndpointName",          "ParameterValue": endpoint},
        {"ParameterKey": "KmsKeyArn",             "ParameterValue": kms_arn},
        {"ParameterKey": "BasicAuthUser",         "ParameterValue": ba_user},
        {"ParameterKey": "BasicAuthPassSsmName",  "ParameterValue": SSM_PARAM},
        {"ParameterKey": "VpcId",                 "ParameterValue": vpc_id},
        {"ParameterKey": "SubnetId",              "ParameterValue": subnet_id},
        {"ParameterKey": "SageMakerRoleArn",      "ParameterValue": sm_role_arn},
        {"ParameterKey": "SourceDirS3Key",        "ParameterValue": source_dir_key},
    ]
    capabilities = ["CAPABILITY_IAM"]

    if _stack_exists(cfn):
        LOG.info("Updating stack %s", STACK_NAME)
        try:
            cfn.update_stack(StackName=STACK_NAME, TemplateBody=template,
                             Parameters=params, Capabilities=capabilities)
        except ClientError as e:
            msg = str(e)
            if "No updates are to be performed" in msg:
                LOG.info("Stack is already up to date.")
                return _get_stack_outputs(cfn)
            raise
        waiter = cfn.get_waiter("stack_update_complete")
    else:
        LOG.info("Creating stack %s", STACK_NAME)
        cfn.create_stack(StackName=STACK_NAME, TemplateBody=template,
                         Parameters=params, Capabilities=capabilities,
                         OnFailure="DELETE")
        waiter = cfn.get_waiter("stack_create_complete")

    LOG.info("Waiting for stack to settle (this can take 4-6 minutes)...")
    waiter.wait(StackName=STACK_NAME, WaiterConfig={"Delay": 15, "MaxAttempts": 60})
    return _get_stack_outputs(cfn)


def _get_stack_outputs(cfn) -> dict[str, str]:
    r = cfn.describe_stacks(StackName=STACK_NAME)
    return {o["OutputKey"]: o["OutputValue"]
            for o in r["Stacks"][0].get("Outputs", [])}


# ---------------------------------------------------------------------------
# Networking: pick the default VPC + a default subnet
# ---------------------------------------------------------------------------
def _pick_default_vpc(ec2) -> tuple[str, str]:
    """Return (VpcId, SubnetId) using the account's default VPC."""
    vpcs = ec2.describe_vpcs(Filters=[{"Name": "is-default", "Values": ["true"]}])["Vpcs"]
    if not vpcs:
        raise SystemExit(
            "No default VPC found in this region. Either create one "
            "(`aws ec2 create-default-vpc`) or pass --vpc-id + --subnet-id.")
    vpc_id = vpcs[0]["VpcId"]
    subnets = ec2.describe_subnets(Filters=[
        {"Name": "vpc-id",                  "Values": [vpc_id]},
        {"Name": "default-for-az",          "Values": ["true"]},
    ])["Subnets"]
    if not subnets:
        # Fall back to any subnet in the VPC
        subnets = ec2.describe_subnets(Filters=[{"Name": "vpc-id", "Values": [vpc_id]}])["Subnets"]
    if not subnets:
        raise SystemExit(f"No subnets found in default VPC {vpc_id}.")
    return vpc_id, subnets[0]["SubnetId"]


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-build",  action="store_true",
                        help="Reuse existing app/web/dist instead of rebuilding.")
    parser.add_argument("--ba-user",     default="weldops",
                        help="HTTP Basic Auth username (default: weldops).")
    parser.add_argument("--rotate-pass", action="store_true",
                        help="Force a fresh Basic-Auth password.")
    parser.add_argument("--vpc-id",      default=None,
                        help="Override VPC id (default: account's default VPC).")
    parser.add_argument("--subnet-id",   default=None,
                        help="Override Subnet id (default: a default subnet in VpcId).")
    args = parser.parse_args()

    cfg = load_config()
    region = cfg["aws"]["region"]
    # Prefer the cost-optimized serverless endpoint (matches app/server/src/config.js).
    endpoint = (cfg.get("sagemaker", {}).get("serverless_endpoint", {}).get("name")
                or cfg["sagemaker"]["endpoint"]["name"])

    session = boto3.Session(region_name=region)
    cfn = session.client("cloudformation")
    s3  = session.client("s3")
    ssm = session.client("ssm")
    ec2 = session.client("ec2")

    base_out = _get_base_outputs(cfn)
    bucket   = base_out["BucketName"]
    kms_arn  = base_out["KmsKeyArn"]
    LOG.info("Base stack: bucket=%s  kms=%s", bucket, kms_arn)

    if args.vpc_id and args.subnet_id:
        vpc_id, subnet_id = args.vpc_id, args.subnet_id
    else:
        vpc_id, subnet_id = _pick_default_vpc(ec2)
    LOG.info("Networking: vpc=%s  subnet=%s", vpc_id, subnet_id)

    # --- 1) build frontend ---------------------------------------------------
    if args.skip_build:
        LOG.info("--skip-build set; reusing app/web/dist/")
        if not (WEB_DIR / "dist").exists():
            raise SystemExit("app/web/dist does not exist; remove --skip-build.")
    else:
        _build_frontend()

    # --- 2) package + 3) upload ---------------------------------------------
    bundle_local = REPO_ROOT / "app" / f"bundle-{int(time.time())}.tar.gz"
    _build_bundle(bundle_local)
    app_key = _upload_bundle(s3, bundle_local, bucket)
    bundle_local.unlink(missing_ok=True)

    # --- 2b) package + upload sourcedir.tar.gz for in-UI launch/deploy ------
    source_dir_key = _upload_sourcedir(s3, bucket)

    # --- 4) Basic Auth password ---------------------------------------------
    existing_pw = _get_password(ssm, SSM_PARAM)
    if existing_pw and not args.rotate_pass:
        LOG.info("Re-using existing Basic-Auth password from SSM (%s).", SSM_PARAM)
        pw = existing_pw
    else:
        pw = _gen_password()
        _put_password(ssm, SSM_PARAM, pw)

    sm_role_arn = cfg["aws"]["role_arn"]

    # --- 5) deploy stack ----------------------------------------------------
    outputs = _deploy_stack(cfn,
                            bucket=bucket, app_key=app_key, endpoint=endpoint,
                            kms_arn=kms_arn, ba_user=args.ba_user,
                            vpc_id=vpc_id, subnet_id=subnet_id,
                            sm_role_arn=sm_role_arn,
                            source_dir_key=source_dir_key)

    # --- 6) summary ---------------------------------------------------------
    url    = outputs.get("PublicUrl", f"http://{outputs.get('PublicIp', '?')}/")
    ip     = outputs.get("PublicIp", "?")
    inst   = outputs.get("InstanceId", "?")

    print()
    print("=" * 60)
    print("  Weld-Defect Ops UI deployed")
    print("=" * 60)
    print(f"  URL          : {url}")
    print(f"  Public IP    : {ip}")
    print(f"  Instance     : {inst}")
    print(f"  Region       : {region}")
    print(f"  Username     : {args.ba_user}")
    print(f"  Password     : {pw}")
    print(f"  (also stored in SSM Parameter Store at {SSM_PARAM})")
    print()
    print("  Note: EC2 user-data finishes installing nginx + node ~2-4 min")
    print("        after the stack reports CREATE_COMPLETE. If the URL 5xx's,")
    print("        wait a minute and reload.")
    print("=" * 60)

    print(json.dumps({
        "url": url, "publicIp": ip, "instanceId": inst,
        "stack": STACK_NAME, "ssmPasswordName": SSM_PARAM,
        "username": args.ba_user,
    }, indent=2))


if __name__ == "__main__":
    main()
