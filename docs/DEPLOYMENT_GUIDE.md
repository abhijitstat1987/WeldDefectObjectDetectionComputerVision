# Deployment Guide — Deploy on a New AWS Account

> Step-by-step bootstrap of the entire Weld Defect Detection stack on a
> brand-new AWS account. Following this guide takes ~3–4 hours of mostly
> idle waiting (CloudFormation, training, endpoint provisioning) and ~30
> minutes of active commands.
>
> The same procedure works for **any similar vision-based defect-detection
> project** — only the dataset, class names and project suffix change.

**Target audience**: Cloud / DevOps engineer with admin access to the new
AWS account.
**Prerequisites**: see § 1.

---

## 0. What you will end up with

A working production-shaped stack in your new account:

| Resource | Identifier |
|---|---|
| S3 data bucket (SSE-KMS) | `weld-defect-detection-<suffix>` |
| ECR repo | `weld-defect-detection-yolo` |
| SageMaker execution role | `SageMakerExecutionRole-<suffix>` |
| Trained YOLOv8 model | `s3://.../outputs/processing-trained/<job>/best.pt` |
| Serverless inference endpoint | `weld-defect-serverless` (4096 MB / max-conc 5) |
| Ops UI EC2 instance | `t3.micro` behind nginx |
| Public HTTPS URL | `https://<distId>.cloudfront.net/` |
| 3 CloudWatch alarms | 5xx, 4xx, p95 latency |
| EC2 11am-11pm Asia/Kolkata schedule | EventBridge `weld-ec2-start` / `weld-ec2-stop` |

Total expected idle cost: **~$10.50 / month**.

---

## 1. Prerequisites

### 1.1 Local workstation

| Tool | Version | Notes |
|---|---|---|
| Windows 10/11 or WSL2 / macOS / Linux | — | Project ships Windows batch files; equivalent shell commands work on \*nix |
| Python | 3.11+ | A `.venv` is created by `bat\01_setup.bat` |
| Node.js | 18+ | For the React Ops UI build |
| AWS CLI v2 | latest | On Windows: `C:\Program Files\Amazon\AWSCLIV2\aws.exe` |
| Session Manager plugin | latest | For SSH-less EC2 access (`bat\14b_install_ssm_plugin.bat`) |
| Docker Desktop | optional | Only required if you also push a custom training image |
| Git | latest | To clone the repo |

### 1.2 AWS account

- A fresh AWS account with **admin (or scoped equivalent)** IAM permissions
- An IAM user with an access key + secret key (or an SSO profile)
- Run `aws configure` (or `aws configure sso`) — pin the default region to
  `ap-south-1` for the smoothest first run; every script also accepts an
  override via the `AWS_REGION` environment variable
- Service quotas (defaults are enough for this stack):
  - SageMaker Processing: `ml.t3.xlarge` ≥ 1 (default = 4)
  - SageMaker Serverless Inference: 1 endpoint (default = 5)
  - EC2: 1 vCPU for t3.micro (default = 5)
  - Elastic IPs: 1 (default = 5)

> **Important**: This project intentionally avoids SageMaker **Training**
> quotas because they are often 0 on new accounts. We use a Processing
> job instead — no quota request needed.

### 1.3 Repository

```text
git clone <repo-url>
cd dataset
```

The project root contains `bat\`, `scripts\`, `app\`, `infra\`, `docs\`,
`config\`, etc.

---

## 2. One-time bootstrap (~10 minutes)

### 2.1 Local environment

```text
bat\01_setup.bat
```

This:
- Creates `.venv\` if missing
- Installs Python deps from `scripts/requirements.txt`
- Verifies the AWS CLI is on PATH

### 2.2 Account ID & region — verify your CLI works

```text
aws sts get-caller-identity
aws configure get region
```

You should see your new account ID and `ap-south-1`. If the region comes
back blank, run `aws configure set region ap-south-1`.

### 2.3 (Optional) Move credits to the new account

If you have AWS promotional credits, apply them under
**Billing → Credits → Redeem credit** *before* you start, so all spend
during this guide is covered.

---

## 3. Base infrastructure — CloudFormation (~5 minutes)

```text
bat\11_cfn_deploy.bat
```

What happens:

1. On the **first run**, the script generates a stable 8–12 char suffix
   from your Windows username + random and writes it to `.cfn-suffix`.
   All AWS resources will use this suffix so re-runs are idempotent.
2. Deploys `infra/cloudformation.yaml` as stack **weld-defect-base**:
   - KMS key (`weld-defect-key-<suffix>`)
   - S3 bucket `weld-defect-detection-<suffix>` (SSE-KMS, public-access
     blocked, versioning ON)
   - ECR repo `weld-defect-detection-yolo`
   - IAM role `SageMakerExecutionRole-<suffix>` (scoped to one bucket
     prefix + one endpoint name)
   - Retrain Lambda + weekly EventBridge cron (optional, off by default)
3. Reads the stack outputs (`BucketName`, `RoleArn`, `EcrRepoUri`,
   `KmsKeyId`) and writes them back into `.env` at the project root so
   every downstream script picks them up automatically.

### 3.1 Verify

```text
aws cloudformation describe-stacks --stack-name weld-defect-base ^
    --query "Stacks[0].StackStatus" --region ap-south-1
```

Expected: `CREATE_COMPLETE`.

If you see `ROLLBACK_COMPLETE`, the script auto-deletes the stack on the
next run. Re-run `bat\11_cfn_deploy.bat`.

### 3.2 What's in `.env` now

```text
SUFFIX=<your-suffix>
BUCKET=weld-defect-detection-<suffix>
ROLE_ARN=arn:aws:iam::<account>:role/SageMakerExecutionRole-<suffix>
KMS_KEY_ID=<uuid>
ECR_REPO=<account>.dkr.ecr.ap-south-1.amazonaws.com/weld-defect-detection-yolo
AWS_REGION=ap-south-1
```

---

## 4. Dataset — upload labelled images (~5 minutes for ~1 GB)

### 4.1 Bring your own dataset

The repo ships with a sample weld dataset under `train/`, `valid/`, `test/`.
**For a similar project** replace these with your own YOLO-formatted
folders. Each folder must contain `images/` and `labels/` subfolders, with
a `.txt` label per image (YOLO format: `class cx cy w h`, all normalised).

Update `data.yaml`:

```yaml
train: train/images
val:   valid/images
test:  test/images

nc: 9
names: [bad_weld, good_weld, crack, porosity, ...]
```

### 4.2 Generate manifests + upload

```text
bat\02_generate_manifest.bat
bat\03_upload_to_s3.bat
```

This writes `manifests/train.manifest`, `val.manifest`, `test.manifest`
(SageMaker Ground Truth format) and uploads everything to
`s3://<bucket>/raw/`.

### 4.3 Verify

```text
aws s3 ls s3://<bucket>/raw/ --recursive --summarize ^
    --region ap-south-1 | tail -n 3
```

You should see thousands of objects and a total size in the hundreds of
MB / low GB.

---

## 5. Training — Processing-as-Training (~5-30 minutes)

```text
bat\12_train_via_processing.bat
```

Or directly:

```text
python -m scripts.train_via_processing --epochs 30 ^
    --instance ml.t3.xlarge --wait
```

Why a **Processing** job and not a Training job:
- New accounts often have Training quotas = 0
- For runs <30 min on small datasets, Processing is cheaper
  (no managed-training overhead)
- We invoke `train.py` inside a `PyTorchProcessor` and write outputs to
  `s3://.../outputs/processing-trained/<job>/` ourselves

The script prints the job name when it submits. With `--wait`, it polls
every 30 s and tails CloudWatch logs.

### 5.1 Outputs

After success, the bucket contains:

```text
s3://<bucket>/outputs/processing-trained/<job>/
    best.pt           # YOLOv8 checkpoint, ~6 MB
    metrics.json      # final mAP, precision, recall
    results.csv       # per-epoch loss / mAP curve
    args.yaml         # training hyperparams (audit trail)
```

### 5.2 Verify model is usable

```text
aws s3 cp s3://<bucket>/outputs/processing-trained/<job>/metrics.json -
```

Spot-check `mAP@50`. For weld defects we target ≥ 0.50; below that, more
data or more epochs is probably the answer (raise `--epochs` and re-run).

---

## 6. Deploy — Serverless Endpoint (~3-5 minutes)

There are two ways to deploy a freshly trained model. Both end in the
same state: `weld-defect-serverless` switched to a brand-new
`EndpointConfig` that points at the new `model.tar.gz`.

### 6.1 Preferred path — Ops UI “Deploy” tab

Once the EC2 Ops UI is up (see §8), open the **Deploy** tab, pick the
completed training/processing job from the dropdown and click *Deploy*.
The modal streams a per-step log; the API itself returns in ~5 s
(packaging + `UpdateEndpoint` call), then SageMaker takes ~1–2 min to
bring the endpoint back to `InService`.

Under the hood the route runs entirely in-process (Node + AWS SDK v3 —
no Python spawn). It:

1. Calls `DescribeTrainingJob` (or `DescribeProcessingJob`) to resolve
   `ModelArtifacts.S3ModelArtifacts`.
2. Downloads the tar, **repacks** with just `best.pt` +
   `code/inference.py` + `code/requirements.txt`, uploads the repacked
   tar to `s3://<bucket>/models/deploy/<modelKey>-<ts>/model.tar.gz`.
3. `CreateModel` (tags: `TrainingJobName`, `ModelKey`, `Project`,
   `Source`).
4. `CreateEndpointConfig` with `ServerlessConfig { MemorySizeInMB: 4096,
   MaxConcurrency: 5 }`. **`DataCaptureConfig` is skipped on serverless**
   (see §6.4).
5. `UpdateEndpoint weld-defect-serverless` to the new config (or
   `CreateEndpoint` if missing).

UI knobs:

- **Enable 30% capture** — honoured only on provisioned endpoints; on
  serverless the route logs a warning and skips it.

### 6.2 Legacy / CLI path — `scripts/deploy_from_pt.py`

For local dev and emergency scripted recoveries, the original Python
launcher still works:

```text
python -m scripts.deploy_from_pt --job-name <weld-scr-yolov8s-...>
```

What happens:

1. Downloads `best.pt` from S3 to a temp dir
2. Packages it into `model.tar.gz` with `code/inference.py`
3. Uploads the tarball to `s3://<bucket>/models/`
4. Registers a SageMaker `Model` (`pytorch-inference-<timestamp>`)
5. Creates an `EndpointConfig` with **ServerlessConfig**:
   - `MemorySizeInMB = 4096`
   - `MaxConcurrency = 5`
6. Calls `create-endpoint --endpoint-name weld-defect-serverless`
   (or, if it already exists, `update-endpoint` — serverless↔serverless
   swap works in place; only provisioned↔serverless transitions need
   delete-and-recreate)
7. Waits for status = `InService` (~2-3 min)

### 6.3 Smoke-test the endpoint

```text
python -m scripts.deploy_from_pt --smoke-test --sample test\images\bad_weld_vid166_jpeg_jpg.rf.525052424b574a43de777660f6cb2d10.jpg
```

Expected: cold-start ~4 s, returns a JSON with `detections` array. Run it
twice — second call should be ~3.4 s (warm).

The **Inference** tab in the Ops UI is the easiest way to exercise the
endpoint visually — it shows the deployed-model banner (alias + mAP@50)
at the top so you know which checkpoint you're hitting.

### 6.4 Data capture

The default `ServerlessConfig` does **not** support data capture (AWS
limitation — `ValidationException: The data capture config is not
supported for serverless endpoint`). The Ops UI Deploy tab auto-skips
the capture block when the checkbox is left on; the CLI script does the
same. If you need capture, switch to a provisioned endpoint config
(`--provisioned ml.t2.medium`).

---

## 7. Monitoring — Alarms + Cost Explorer (~1 minute)

```text
bat\09_monitor.bat
```

Or:

```text
python -m scripts.enable_monitoring
```

Creates 3 CloudWatch alarms on the endpoint:

| Alarm | Threshold | Action |
|---|---|---|
| `weld-endpoint-5xx` | `Invocation5XXErrors ≥ 1` in 5 min | SNS topic placeholder |
| `weld-endpoint-4xx` | `Invocation4XXErrors ≥ 5` in 5 min | SNS topic placeholder |
| `weld-endpoint-latency` | p95 > 8000 ms in 5 min | SNS topic placeholder |

Also enables Cost Explorer with daily granularity (one-time, ~$0
afterwards). The Ops UI **Cost** tab reads from this.

> SNS topics are left empty by design — replace `WELD_OPS_SNS_TOPIC` in
> `.env` with your team's incident topic and re-run.

---

## 8. Ops UI — EC2 + nginx + CloudFront (~10 minutes)

### 8.1 Provision

```text
bat\14_deploy_app.bat
```

This calls `scripts/deploy_app.py` which:

1. Deploys `infra/ops-app.yaml` (another CFN stack `weld-defect-ops-app`)
   - Launches a `t3.micro` EC2 (Amazon Linux 2023) with an EIP
   - Attaches an IAM role with `sagemaker:InvokeEndpoint`, `s3:Get/List`
     on the project bucket prefix, `cloudwatch:Get*`, `ce:Get*`
   - User-data script installs nginx, node 18, pulls the React+Express
     bundle from S3, registers a `weld-ops.service` systemd unit
2. Stores a generated Basic-Auth password in SSM:
   `/weld-defect/ops-app/basic-auth-pass` (SecureString, KMS-encrypted)
3. Prints the EIP and the Basic-Auth user/password

### 8.2 Add CloudFront for HTTPS (~5 min provisioning)

```text
python -m scripts.add_cloudfront
```

Why CloudFront:
- Operators on corporate networks often have raw EIPs blocked by DLP
  proxies but `*.cloudfront.net` is whitelisted
- Free TLS certificate (no ACM dance)
- Origin is the EC2 EIP over HTTP, same AWS region → very low latency

The script prints the distribution domain, e.g.
`https://d155rzbd1q77cg.cloudfront.net/`.

### 8.3 Verify

Open the CloudFront URL → Basic Auth prompt → enter the credentials
printed in step 8.1 → React app loads. Try the **Inference** tab with any
image from `test/images/`.

---

## 9. Cost-optimisation — EC2 schedule (~2 minutes)

The Ops UI is only used during work hours. Stop it off-hours to save the
EBS-storage portion of the cost (~$0.50 / mo) and the EIP if your account
has the small idle-EIP fee.

```text
python -m scripts.schedule_ec2  # (see Appendix B if not present)
```

Or create manually with EventBridge Scheduler:

```text
aws scheduler create-schedule --name weld-ec2-start ^
    --schedule-expression "cron(0 11 * * ? *)" ^
    --schedule-expression-timezone "Asia/Kolkata" ^
    --target file://target-start.json ^
    --flexible-time-window file://ftw.json ^
    --region us-east-1
```

(Same for `weld-ec2-stop` at `cron(0 23 * * ? *)`.) See the Runbook
in `ARCHITECTURE.pdf` for full JSON.

---

## 10. Validate end-to-end

| # | Check | How |
|---|---|---|
| ✓ | Bucket created | `aws s3 ls \| grep weld-defect-detection` |
| ✓ | Training job succeeded | Look in `outputs/processing-trained/` |
| ✓ | Endpoint InService | `aws sagemaker describe-endpoint --endpoint-name weld-defect-serverless --query EndpointStatus` |
| ✓ | App reachable | Open CloudFront URL in browser |
| ✓ | Inference returns boxes | Upload `test/images/bad_weld_vid166_*.jpg` in the UI |
| ✓ | Alarms exist | `aws cloudwatch describe-alarms --alarm-name-prefix weld-` |
| ✓ | Cost Explorer enabled | `aws ce get-cost-and-usage --time-period Start=2026-06-01,End=2026-06-14 --granularity DAILY --metrics UnblendedCost` returns data |

If all rows tick: **you are done**.

---

## 11. Repeat this for a similar project (90% re-use)

Suppose you have a different defect-detection use-case (e.g. PCB solder
joints, glass panel scratches). The whole pipeline drops in unchanged.
You only need to:

1. **Replace the dataset** under `train/`, `valid/`, `test/` with your
   new YOLO-formatted folders
2. **Edit `data.yaml`** — update `nc` and `names` to your classes
3. **Edit `config/config.yaml`** — change `project_name`, `classes`, and
   the endpoint name if you want a distinct one
4. **Delete `.cfn-suffix`** so a fresh suffix is generated (this gives
   you a new bucket name → no collision with the weld project)
5. **Re-run sections 2–9 of this guide** on the new account (or even
   the same account — the suffix keeps everything isolated)

Estimated wall-clock time for the second project: ~2 hours (model trains
faster on smaller datasets and you skip the prerequisite installs).

---

## 12. Tear-down — wipe the account

To remove every resource and stop all spend:

```text
python -m scripts.deploy_app --tear-down
aws cloudfront delete-distribution --id <distId> --if-match <etag> ^
    --region ap-south-1
aws sagemaker delete-endpoint --endpoint-name weld-defect-serverless ^
    --region ap-south-1
aws cloudformation delete-stack --stack-name weld-defect-ops-app --region ap-south-1
aws cloudformation delete-stack --stack-name weld-defect-base ^
    --region ap-south-1
aws s3 rm s3://<bucket> --recursive
aws s3api delete-bucket --bucket <bucket> --region ap-south-1
```

> Order matters: bucket must be empty before delete; CloudFront must be
> disabled (state = Disabled) before delete; endpoint must be deleted
> before its EndpointConfig; KMS key has a 7-day waiting period (CFN
> handles this).

---

## 13. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `ROLLBACK_COMPLETE` on first CFN deploy | Suffix collision or stale role | Delete `.cfn-suffix`, re-run `bat\11_cfn_deploy.bat` (auto-deletes stuck stack) |
| `aws: not found` after fresh shell | PATH not refreshed | `set PATH=C:\Program Files\Amazon\AWSCLIV2;%PATH%` |
| `ValidationException: data capture not supported for serverless` | Tried to combine capture + serverless | Capture is auto-disabled for serverless; use `--provisioned` if you need capture |
| `Cannot add ServerlessConfig to current EndpointConfig` | Tried to UpdateEndpoint from provisioned → serverless | Script auto-detects and does `delete-endpoint` + `create-endpoint` with the same name |
| Cold-start > 8 s | MemorySizeInMB too low | Edit the EndpointConfig `MemorySizeInMB` upward (max 6144). For Ops-UI Deploy this is set in `app/server/src/routes/deploy.js` (`SERVERLESS_MEMORY` constant); for the CLI script it's in `scripts/deploy_from_pt.py`. |
| CloudFront returns 502 | EC2 user-data still running | Wait 90 s after `14_deploy_app.bat` finishes; nginx needs a moment |
| Basic Auth keeps failing | Browser cached old creds | Open in private window; or clear basic-auth cache (`chrome://settings/clearBrowserData`) |
| Operator on corp network sees connection-reset | DLP proxy blocking raw EIP | Use the CloudFront URL instead of the EIP directly |
| `ml.t3.xlarge` quota = 0 | Brand-new account | Request quota or use `ml.m5.xlarge` (default = 4) |
| `train.py` OOM | Image batch too big | Lower `--batch 8` (default 16) |

---

## 14. Cost ceiling on a new account

| Cost driver | Mitigation already in place |
|---|---|
| Idle endpoint | **Serverless** = $0 when no requests |
| EC2 always-on | EventBridge **11am–11pm Asia/Kolkata** schedule |
| Cost Explorer queries | Cached per request (`fetchCost` 60 s cache) |
| S3 storage bloat | 30% **capture sampling** + lifecycle policy: capture > 30 days → Glacier |
| CloudWatch logs | Default retention 7 days on the endpoint log group |

If your account has free-tier still active, the realistic monthly bill on
**typical operator usage** (a few hundred inferences / day) is in the
**$10–20 / month** range, of which $7–10 is EBS + IAM-managed-policy
overhead that you cannot reduce.

---

## Appendix A — Numbered batch scripts (cheat sheet)

| Script | Purpose |
|---|---|
| `01_setup.bat` | Local venv + Python deps |
| `02_generate_manifest.bat` | YOLO labels → Ground-Truth manifests |
| `03_upload_to_s3.bat` | `s3 sync` raw/ |
| `04_docker_push.bat` | (optional) custom training image |
| `05_pipeline_upsert.bat` | (optional) full SageMaker Pipeline |
| `06_pipeline_start.bat` | (optional) trigger pipeline run |
| `07_train_sagemaker.bat` | Training-API path (needs quota) |
| `08_deploy.bat` | Deploy without retraining |
| `09_monitor.bat` | Create alarms + enable Cost Explorer |
| `10_pdf.bat` | Regenerate all docs PDFs |
| `11_cfn_deploy.bat` | Base infra CloudFormation |
| `12_train_via_processing.bat` | Recommended training path |
| `13_run_app.bat` | Run the Ops UI locally for dev |
| `14_deploy_app.bat` | Ops UI EC2 + CloudFront |
| `14b_install_ssm_plugin.bat` | Session Manager plugin |
| `15_open_app_tunnel.bat` | Local SSH-less tunnel to the EC2 |

Run them in the order above for a fresh-account install.

## Appendix B — Files that are deliberately not in git

| File | Why |
|---|---|
| `.env` | Contains the bucket name / role ARN for **your** account |
| `.cfn-suffix` | Per-account suffix; baking in a fixed one would clash |
| `.venv\` | Local Python deps |
| `app/web/node_modules/`, `app/server/node_modules/` | Restored by `npm install` |

`.gitignore` keeps these out. The first time someone clones the repo on a
new machine, they re-derive them by running this guide.
