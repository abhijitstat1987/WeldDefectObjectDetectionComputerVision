# Weld Defect Detection — End-to-End on AWS SageMaker

Production-ready scaffold for training, deploying and monitoring a YOLO object
detection model for weld defects, fully aligned with the AWS reference
architecture: **S3 → Ground Truth → Processing → Training → Model Registry →
Endpoint → Monitoring**, orchestrated by **SageMaker Pipelines**, triggered by
**EventBridge / Lambda**.

> **Quick start (Windows):** double-click [start.bat](start.bat) — interactive
> menu that runs every step. All long-running operations show a live progress
> bar (file loops, S3 uploads, training jobs, pipeline executions, endpoint
> creation).
>
> See the printable guide at [docs/SETUP_GUIDE.pdf](docs/SETUP_GUIDE.pdf)
> (regenerate any time with `python -m docs.generate_setup_pdf` or `make pdf`).

---

## Two operating modes

This project ships with **two configurations** of the same architecture so the
same code base works on a brand-new AWS account *and* on a customer / prod
account with full quotas:

| Mode | Use when | Train compute | Endpoint compute | Hourly cost |
|---|---|---|---|---|
| **FREE-TIER** (default) | Fresh AWS account, all training-job quotas = 0, no Docker | `ml.t3.xlarge` Processing job (CPU) | `ml.t2.medium` (CPU) | ~$0.06 idle, ~$0.26 with active training |
| **PRODUCTION** | Customer account with approved GPU quotas + Docker | `ml.g4dn.xlarge` Training job (GPU) | `ml.g4dn.xlarge` (GPU) | ~$0.74/hr per running component |

Switching modes is **config-only** — every cost knob in
[config/config.yaml](config/config.yaml) has a `# PRODUCTION:` comment next to
it. No code changes required. See the [PRODUCTION upgrade checklist](#production-upgrade-checklist) at the bottom.

---

## Free-tier quick start (validated on a fresh AWS account)

These steps work on an account with **zero training-job quota** and **no Docker
installed** — they bypass both restrictions:

```powershell
# 1. Deploy base infra (CloudFormation: KMS, S3, IAM role, Lambda, EventBridge)
.\bat\11_cfn_deploy.bat

# 2. Upload the dataset
.\bat\02_generate_manifest.bat
.\bat\03_upload_to_s3.bat

# 3. Train via a Processing job (bypasses the zero training-job quota)
.\bat\12_train_via_processing.bat
#    or:  python -m scripts.train_via_processing --no-wait
#    -> ~14 min for 1 epoch on ml.t3.xlarge, ~$0.05
#    -> ~3-4 h for 30 epochs (config default), ~$0.60-$0.80

# 4. Deploy the trained best.pt to an endpoint (no Docker, no repack job)
python -m scripts.deploy_from_pt --job-name weld-train-proc-<id>
#    -> ml.t2.medium endpoint, InService in ~6 min

# 5. Invoke the endpoint
aws sagemaker-runtime invoke-endpoint `
  --endpoint-name weld-defect-endpoint --region us-east-1 `
  --content-type "image/jpeg" --body "fileb://test\images\<image>.jpg" `
  --cli-binary-format raw-in-base64-out predict.json
```

### Why two extra scripts exist (free-tier workarounds)

| Script | Replaces | Why |
|---|---|---|
| [scripts/train_via_processing.py](scripts/train_via_processing.py) | `train_sagemaker.py` / pipeline `Train` step | Training-job quotas default to 0 on new accounts. This runs the **same** `train.py` inside a SageMaker **Processing** job (`ml.t3.xlarge`, quota = 2 out of the box). |
| [scripts/deploy_from_pt.py](scripts/deploy_from_pt.py) | `register_model.py` + `deploy.py` | The stock SDK flow uses (a) a custom ECR image and (b) an automatic `code/` repack that spawns a training job — both blocked on a fresh account. This pre-packages `code/` inside `model.tar.gz` and uses the official **PyTorch DLC inference image** directly. |

### Free-tier gotchas (already fixed in this repo)

1. **`numpy<2` pin** — PyTorch 2.3.0 in the DLC was built against numpy 1.x.
   Without an explicit cap, pip resolves ultralytics' transitive deps to numpy
   2.x and `torch.from_numpy()` crashes with *"Numpy is not available"*. Pinned
   as the first line of both
   [scripts/requirements.txt](scripts/requirements.txt) and
   [scripts/requirements-inference.txt](scripts/requirements-inference.txt).
2. **KMS Decrypt on the bucket key** — the SageMaker execution role needs
   `kms:Decrypt` + `GenerateDataKey` on the bucket's KMS key, otherwise
   processing jobs fail with `AccessDenied` when downloading inputs. Already
   in the role's inline `BucketKmsAccess` policy
   ([infra/cloudformation.yaml](infra/cloudformation.yaml)).
3. **Region pinning** — every `boto3.Session` and `sagemaker.Session` is
   pinned to `config["aws"]["region"]` because the user's CLI default may be
   different (`ap-south-1` vs `us-east-1`).
4. **Quota requests** — file `L-3F53BF0F` (ml.g4dn.xlarge training) and
   `L-611FA074` (ml.m5.large training) **before** trying the full pipeline.
   The free-tier path above does not require them.

---

```
                ┌──────────────────────────────────────────────┐
                │            SageMaker Pipelines               │
Raw images ─►   │  Preprocess ─► Train ─► Eval ─► Register     │  ─►  Endpoint
(S3 raw)        │                                              │      (real-time +
                │   ▲                                          │       data capture)
                │   │ Ground Truth manifests                   │           │
                └───┴──────────────────────────────────────────┘           ▼
                                                                   Model Monitor
                                                                   + CloudWatch
                                                                   + EventBridge
                                                                   → Lambda → Retrain
```

## Repository layout

| Path | Purpose |
| --- | --- |
| [config/config.yaml](config/config.yaml) | Central editable config (region, bucket, hyperparams, classes). |
| [scripts/utils.py](scripts/utils.py) | Config loader, S3 URI helpers, logger. |
| [scripts/yolo_helpers.py](scripts/yolo_helpers.py) | Pure helpers: YOLO label parsing, bbox conversion. |
| [scripts/aws_helpers.py](scripts/aws_helpers.py) | Thin boto3 wrappers: S3, ECR URI, SageMaker client. |
| [scripts/generate_manifest.py](scripts/generate_manifest.py) | YOLO labels → SageMaker Ground Truth augmented manifest. |
| [scripts/upload_to_s3.py](scripts/upload_to_s3.py) | Upload dataset + manifests to S3 (creates bucket if needed). |
| [scripts/preprocess.py](scripts/preprocess.py) | SageMaker Processing entry: validates / cleans / resizes data. |
| [scripts/train.py](scripts/train.py) | Ultralytics YOLO training — runs locally OR in SageMaker container. |
| [scripts/train_sagemaker.py](scripts/train_sagemaker.py) | One-off launcher for a stand-alone SageMaker training job *(PRODUCTION mode)*. |
| [scripts/train_via_processing.py](scripts/train_via_processing.py) | **FREE-TIER**: runs training inside a Processing job (bypasses zero training-job quota). |
| [scripts/register_model.py](scripts/register_model.py) | Registers trained model into Model Registry *(PRODUCTION mode)*. |
| [scripts/deploy.py](scripts/deploy.py) | Deploys latest **Approved** package to real-time endpoint with data capture *(PRODUCTION mode)*. |
| [scripts/deploy_from_pt.py](scripts/deploy_from_pt.py) | **FREE-TIER**: packages a raw `best.pt` and deploys to an endpoint without Docker or repack. |
| [scripts/inference.py](scripts/inference.py) | SageMaker `model_fn / input_fn / predict_fn / output_fn`. |
| [scripts/monitor.py](scripts/monitor.py) | SageMaker Model Monitor + CloudWatch drift alarm. |
| [scripts/_extract_metrics.py](scripts/_extract_metrics.py) | Helper for ConditionStep — extracts metrics.json from model.tar.gz. |
| [pipeline/sagemaker_pipeline.py](pipeline/sagemaker_pipeline.py) | **End-to-end SageMaker Pipeline (cloud training orchestration).** |
| [pipeline/lambda_handler.py](pipeline/lambda_handler.py) | EventBridge → start pipeline execution. |
| [docker/Dockerfile](docker/Dockerfile) | CUDA + Ultralytics YOLO image for SageMaker. |
| [docker/requirements.txt](docker/requirements.txt) | Container Python deps. |
| [infra/cloudformation.yaml](infra/cloudformation.yaml) | S3 bucket, KMS, ECR, IAM role, retrain Lambda + schedule. |
| [infra/iam_policy.json](infra/iam_policy.json) | Reference policy for the SageMaker execution role. |
| [docs/generate_setup_pdf.py](docs/generate_setup_pdf.py) | Builds the printable setup guide. |
| [docs/SETUP_GUIDE.pdf](docs/SETUP_GUIDE.pdf) | **Printable end-to-end setup guide** (regenerate with `make pdf`). |
| [Makefile](Makefile) | All commands in one place. |
| [requirements.txt](requirements.txt) | Local dev deps. |
| [.env.example](.env.example) | Copy to `.env` and fill in. |

## 1. One-time setup

```powershell
# 1. Fill in your AWS account + bucket
copy .env.example .env
notepad .env
notepad config\config.yaml

# 2. Install local deps
python -m pip install -r requirements.txt

# 3. Deploy base infra (S3 bucket, ECR repo, IAM role, retrain Lambda)
aws cloudformation deploy `
  --stack-name weld-defect-base `
  --template-file infra/cloudformation.yaml `
  --capabilities CAPABILITY_NAMED_IAM `
  --parameter-overrides BucketSuffix=mycompany123 `
  --region us-east-1
```

## 2. Build & push container

```powershell
docker build -t weld-defect-yolo:latest -f docker/Dockerfile .

aws ecr get-login-password --region us-east-1 | `
  docker login --username AWS --password-stdin <ACCT>.dkr.ecr.us-east-1.amazonaws.com

docker tag weld-defect-yolo:latest `
  <ACCT>.dkr.ecr.us-east-1.amazonaws.com/weld-defect-yolo:latest
docker push <ACCT>.dkr.ecr.us-east-1.amazonaws.com/weld-defect-yolo:latest
```

## 3. Data ingestion

```powershell
# Build SageMaker Ground Truth augmented manifests from existing YOLO labels
python -m scripts.generate_manifest --split all

# Upload images, labels, manifests and data.yaml to S3
python -m scripts.upload_to_s3
```

## 4. Run the full pipeline

> **Cloud training**: this is the primary training path. The pipeline launches
> a GPU instance on demand, runs YOLO training inside the container, evaluates,
> gates on mAP, and registers the model — fully in AWS.

```powershell
# Create / update the pipeline definition in SageMaker
python -m pipeline.sagemaker_pipeline upsert

# Start an execution (Preprocess → Train → Eval → Condition → Register)
python -m pipeline.sagemaker_pipeline start
```

When training finishes the **ConditionStep** checks `mAP@0.5 >=
evaluation.metric_threshold_map50` (configurable). If it passes, the model is
registered to the Model Registry as **PendingManualApproval**.

## 5. Deploy

```powershell
# After you approve the package in the SageMaker console (or via CLI)
python -m scripts.deploy
```

This creates a real-time endpoint with **data capture** writing to
`s3://<bucket>/monitoring/data-capture/`.

## 6. Monitoring & continuous improvement

```powershell
python -m scripts.monitor --baseline-data-s3 s3://<bucket>/processed/baseline.csv
```

- Hourly Model Monitor jobs compare live traffic to the baseline.
- A **CloudWatch alarm** fires on drift.
- The **EventBridge schedule** in CloudFormation (and any alarm action you wire
  in) invokes the **retrain Lambda** which calls
  `StartPipelineExecution(WeldDefectPipeline)` → closes the loop.

## 7. Invoke the endpoint

```python
import boto3, json, base64

rt = boto3.client("sagemaker-runtime", region_name="us-east-1")
with open("sample.jpg", "rb") as f:
    payload = f.read()

resp = rt.invoke_endpoint(
    EndpointName="weld-defect-endpoint",
    ContentType="application/x-image",
    Accept="application/json",
    Body=payload,
)
print(json.loads(resp["Body"].read()))
```

## Classes

| id | name |
| -- | ---- |
| 0  | Bad Weld |
| 1  | Good Weld |
| 2  | Defect |

(See [data.yaml](data.yaml) and [config/config.yaml](config/config.yaml).)

## Security notes

- Bucket is private with **KMS encryption** and **versioning** enabled.
- ECR repo has **ScanOnPush** enabled.
- Endpoint uses **data capture** (30% sample by default) — review for PII rules
  before enabling in production.
- IAM execution role uses AWS-managed `AmazonSageMakerFullAccess` for
  bootstrapping; tighten with [infra/iam_policy.json](infra/iam_policy.json) for
  production deployments.

---

## PRODUCTION upgrade checklist

When the customer / production AWS account is ready, switch from the free-tier
profile to the GPU production profile **without touching any code**:

### 1. Request service-quota increases

```powershell
# GPU training (recommended)
aws service-quotas request-service-quota-increase `
  --service-code sagemaker --quota-code L-3F53BF0F `
  --desired-value 1 --region us-east-1

# CPU training fallback (optional)
aws service-quotas request-service-quota-increase `
  --service-code sagemaker --quota-code L-611FA074 `
  --desired-value 1 --region us-east-1
```

Wait for both to flip from `CASE_OPENED` → `APPROVED`
(typically 24–48 h on a first-time account).

### 2. Edit `config/config.yaml`

Every cost knob has a `# PRODUCTION:` comment next to it. Swap them in:

| Section | Free-tier | PRODUCTION |
|---|---|---|
| `sagemaker.framework.accelerator` | `"cpu"` | `"gpu"` |
| `sagemaker.processing.instance_type` | `ml.t3.medium` | `ml.m5.xlarge` |
| `sagemaker.training.instance_type` | `ml.m5.large` | `ml.g4dn.xlarge` |
| `sagemaker.endpoint.instance_type` | `ml.t2.medium` | `ml.g4dn.xlarge` |
| `sagemaker.endpoint.autoscaling.enabled` | `false` | `true` |
| `model.device` | `"cpu"` | `0` (first GPU) |
| `model.batch` | `8` | `16` (or higher) |
| `model.workers` | `2` | `4` |
| `model.epochs` | `30` | `100` |
| `model.arch` | `yolov8n.pt` | `yolov8s.pt` or `yolov8m.pt` |

### 3. Build & push the Docker image (PRODUCTION only)

The free-tier path uses the pre-built PyTorch DLC and needs no Docker, but the
full SageMaker Pipeline (`pipeline.sagemaker_pipeline`) and the
`register_model` / `deploy` flow expect a custom image:

```powershell
.\bat\04_docker_push.bat
```

### 4. Switch to the standard end-to-end pipeline

```powershell
.\bat\05_pipeline_upsert.bat         # python -m pipeline.sagemaker_pipeline upsert
.\bat\06_pipeline_start.bat          # python -m pipeline.sagemaker_pipeline start
# After ConditionStep passes -> model is registered as PendingManualApproval
# Approve in SageMaker Studio, then:
.\bat\08_deploy.bat                  # python -m scripts.deploy
.\bat\09_monitor.bat                 # python -m scripts.monitor
```

After this, the free-tier helper scripts (`train_via_processing.py`,
`deploy_from_pt.py`) become optional — they remain in the repo for emergencies
and for re-onboarding on a fresh account.

### 5. Tighten IAM

Replace `AmazonSageMakerFullAccess` on the execution role with the scoped
policy in [infra/iam_policy.json](infra/iam_policy.json).

