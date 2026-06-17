"""
Hot-update the running ops-app EC2 with a new bundle (no CFN redeploy).
- Rebuilds React + Express bundle locally
- Uploads to S3
- SSMs the instance to re-fetch the bundle and restart weld-ops.service
"""
from __future__ import annotations
import time, subprocess, sys, tarfile, tempfile, pathlib, boto3

ROOT       = pathlib.Path(__file__).resolve().parent.parent
APP_SERVER = ROOT / "app" / "server"
APP_WEB    = ROOT / "app" / "web"
WEB_DIST   = APP_WEB / "dist"
CFG_FILE   = ROOT / "config" / "config.yaml"
DOCS_DIR   = ROOT / "docs"

INSTANCE   = "i-0929e40b021a67314"
REGION     = "us-east-1"
BUCKET     = "weld-defect-detection-1084505618147"

def run(cmd, cwd):
    print(f"$ {' '.join(cmd)}  (cwd={cwd})")
    subprocess.run(cmd, cwd=cwd, check=True, shell=False)

def main():
    # 1) Build React
    npm = "npm.cmd" if sys.platform.startswith("win") else "npm"
    run([npm, "run", "build"], cwd=APP_WEB)

    # 2) Bundle
    ts = int(time.time())
    bundle = ROOT / "app" / f"bundle-{ts}.tar.gz"
    print(f"Building bundle: {bundle}")
    with tarfile.open(bundle, "w:gz") as tar:
        tar.add(APP_SERVER, arcname="app/server",
                filter=lambda ti: None if "/node_modules" in ti.name else ti)
        tar.add(WEB_DIST,   arcname="app/web/dist")
        tar.add(CFG_FILE,   arcname="config/config.yaml")
        # Ship only the generated PDFs (and their MD sources for reference),
        # not the python generators or __pycache__.
        if DOCS_DIR.exists():
            # NOTE: tarfile skips recursion if the root dir entry is filtered out,
            # so we MUST keep directory entries; only drop .py / __pycache__ files.
            def _doc_filter(ti):
                name = ti.name
                if "__pycache__" in name:
                    return None
                if ti.isfile() and not (name.endswith(".pdf") or name.endswith(".md")):
                    return None
                return ti
            tar.add(DOCS_DIR, arcname="docs", filter=_doc_filter)
    print(f"Bundle size: {bundle.stat().st_size/1024/1024:.2f} MB")

    # 3) Upload
    key = f"app/bundle-{ts}.tar.gz"
    s3  = boto3.client("s3", region_name=REGION)
    s3.upload_file(str(bundle), BUCKET, key)
    print(f"Uploaded -> s3://{BUCKET}/{key}")

    # 4) Hot-reload on EC2 via SSM
    ssm = boto3.client("ssm", region_name=REGION)
    cmd = f"""
set -e
echo '=== fetching bundle ==='
aws s3 cp s3://{BUCKET}/{key} /tmp/app-bundle.tar.gz --region {REGION}
echo '=== extracting ==='
rm -rf /opt/weld-app.new
mkdir -p /opt/weld-app.new
tar -xzf /tmp/app-bundle.tar.gz -C /opt/weld-app.new
echo '=== preserving node_modules ==='
mv /opt/weld-app/app/server/node_modules /opt/weld-app.new/app/server/node_modules 2>/dev/null || true
echo '=== swap ==='
rm -rf /opt/weld-app.old
mv /opt/weld-app /opt/weld-app.old
mv /opt/weld-app.new /opt/weld-app
chown -R ec2-user:ec2-user /opt/weld-app
cd /opt/weld-app/app/server
echo '=== npm install (incremental) ==='
sudo -u ec2-user npm install --omit=dev --no-audit --no-fund
echo '=== restart service ==='
systemctl restart weld-ops.service
sleep 2
systemctl is-active weld-ops.service
echo '=== probe ==='
curl -s -o /dev/null -w 'local: %{{http_code}}\\n' http://127.0.0.1:5174/api/status
"""
    print("Sending SSM hot-reload command...")
    r = ssm.send_command(InstanceIds=[INSTANCE], DocumentName="AWS-RunShellScript",
                         Parameters={"commands": [cmd]}, TimeoutSeconds=300)
    cid = r["Command"]["CommandId"]
    for _ in range(40):
        time.sleep(5)
        inv = ssm.get_command_invocation(CommandId=cid, InstanceId=INSTANCE)
        if inv["Status"] in ("Success", "Failed", "Cancelled", "TimedOut"):
            break
    print(f"Status={inv['Status']}")
    print(inv["StandardOutputContent"])
    if inv.get("StandardErrorContent"):
        print("STDERR:", inv["StandardErrorContent"])
    bundle.unlink(missing_ok=True)
    print("\nDone. Hard-reload your browser (Ctrl+Shift+R) to pick up new React JS.")

if __name__ == "__main__":
    main()
