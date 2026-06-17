# Weld Defect Detection on AWS — End-to-End Technical Documentation

> Complete walk-through of every step from local repo bootstrap → S3 bucket
> creation → data upload → preprocessing → SageMaker training (with the
> processing-quota workaround) → model packaging → endpoint deployment →
> monitoring → React/Express ops UI → CloudFront fronting → cost optimisation
> (serverless inference + EC2 schedule).
>
> Every section explains both **the configuration** and **the code that
> implements it**. Nothing is omitted.

**Account**: 488772165650 · **Region**: ap-south-1 · **Live URL**:
https://d155rzbd1q77cg.cloudfront.net/

---

## Table of Contents

0. [Glossary & Conventions](#0-glossary--conventions)
1. [Project Goals & High-Level Architecture](#1-project-goals--high-level-architecture)
2. [Repository Layout](#2-repository-layout)
3. [Local Environment Setup](#3-local-environment-setup)
4. [Step 1 — Bucket & Base Infra (CloudFormation)](#4-step-1--bucket--base-infra-cloudformation)
5. [Step 2 — Dataset, Manifests & S3 Upload](#5-step-2--dataset-manifests--s3-upload)
6. [Step 3 — Preprocessing](#6-step-3--preprocessing)
7. [Step 4 — Instance Setup & Training Configuration](#7-step-4--instance-setup--training-configuration)
8. [Step 5 — Model Training (Processing-as-Training Workaround)](#8-step-5--model-training-processing-as-training-workaround)
9. [Step 6 — Training Results & Artifacts](#9-step-6--training-results--artifacts)
10. [Step 7 — Model Packaging & Endpoint Deployment](#10-step-7--model-packaging--endpoint-deployment)
11. [Step 8 — Inference Handler (Request/Response Contract)](#11-step-8--inference-handler-requestresponse-contract)
12. [Step 9 — Monitoring & Alarms](#12-step-9--monitoring--alarms)
13. [Step 10 — Ops UI (React + Express on EC2)](#13-step-10--ops-ui-react--express-on-ec2)
14. [Step 11 — CloudFront Distribution (HTTPS + Corporate Proxy Bypass)](#14-step-11--cloudfront-distribution-https--corporate-proxy-bypass)
15. [Step 12 — Cost-Optimisation Strategy](#15-step-12--cost-optimisation-strategy)
16. [Operational Runbook](#16-operational-runbook)
17. [Known Gotchas (Discovered & Solved)](#17-known-gotchas-discovered--solved)
18. [Future Work](#18-future-work)

---

## 0. Glossary & Conventions

| Term | Meaning |
|---|---|
| **DLC** | AWS Deep Learning Container — pre-built Docker image with PyTorch + CUDA + drivers |
| **Processing-as-Training** | Workaround that runs `train.py` inside a `PyTorchProcessor` job (uses processing quota rather than training quota) |
| **CFN** | AWS CloudFormation |
| **Suffix** | Stable 8-12 char string (`<USERNAME><RAND>`) saved in `.cfn-suffix`; appended to resource names so re-runs reuse the same bucket/role |
| **Ops UI / Ops App** | React + Express web app that operators use to invoke the endpoint and inspect health |
| **Endpoint name** | `weld-defect-serverless` (4096 MB, max-concurrency 5) — never changes; consumer code refs this name |
| **Account ID** | `488772165650` |
| **Region** | `ap-south-1` (every script pins region explicitly via `AWS_REGION` env / `--region` flag) |
| **Bucket** | `weld-defect-detection-echoisoff` (suffix = `echoisoff`) |
| **Alias** | Friendly model name (e.g. `"Production Pilot"`) keyed by training-job name; stored in `s3://<bucket>/<prefix_models>__meta/aliases.json` |

**Naming convention**: lower-case kebab-case for AWS resources, snake_case for Python, camelCase for JS.

---

## 1. Project Goals & High-Level Architecture

### Goals

1. Detect 3 weld classes (`Bad Weld`, `Good Weld`, `Defect`) on factory-line images using a custom-trained **YOLOv8n** model
2. Operate inside a **fresh AWS account with 0 training quota and no Docker locally**
3. Stay within the **$120 AWS credit** for the entire build → demo → operate cycle
4. Provide a **web UI** for non-technical operators
5. Be **cheap to keep running long-term** (idle < $15/mo)

### Architecture (current state, post-cost-optimisation)

```mermaid
flowchart LR
  subgraph U[End User]
    BR[Browser]
  end
  subgraph EDGE[AWS Edge]
    CF[CloudFront<br/>d155rzbd1q77cg]
  end
  subgraph VM[EC2 t3.micro · 11:00–23:00 IST]
    NGX[nginx :80<br/>HTTP Basic Auth]
    API[Express :5174<br/>weld-ops.service]
    SPA[React SPA dist/]
  end
  subgraph AWS["AWS · ap-south-1"]
    SM[SageMaker Serverless<br/>weld-defect-serverless<br/>4096 MB · MaxConc 5]
    S3[(S3 weld-defect-detection-echoisoff)]
    KMS[KMS CMK]
    SSM[SSM /weld-defect/...basic-auth-pass]
    CW[CloudWatch alarms x3]
    SCH[EventBridge Scheduler<br/>start/stop EC2]
  end
  BR -- HTTPS --> CF
  CF -- HTTP + Auth header --> NGX
  NGX -- /api/* --> API
  NGX -- / --> SPA
  API -- InvokeEndpoint --> SM
  API -- ListObjects --> S3
  API -- GetMetric --> CW
  API -- GetParameter --> SSM
  SM -- pulls model.tar.gz --> S3
  S3 -- encrypts via --> KMS
  SCH -- ec2:Start/Stop --> VM
```

### End-to-End Pipeline (left → right, ML lifecycle)

```mermaid
flowchart LR
  L1[Local Repo<br/>Roboflow YOLO export] --> L2[bat/01<br/>venv + pip]
  L2 --> L3[bat/11<br/>CFN base stack]
  L3 --> L4[bat/02<br/>manifests]
  L4 --> L5[bat/03<br/>upload to S3]
  L5 --> L6a[Launch tab<br/>UI submits<br/>weld-scr-* job]
  L5 --> L6b[bat/12<br/>train_via_processing<br/>legacy]
  L6a --> L7[best.pt in S3]
  L6b --> L7
  L7 --> L8[Deploy tab<br/>in-process Node SDK<br/>repack + UpdateEndpoint]
  L8 --> L9[SageMaker Serverless<br/>weld-defect-serverless]
  L9 --> L10[Inference tab<br/>shows alias + mAP50]
  L10 --> L11[bat/09<br/>enable_monitoring]
```

---

## 2. Repository Layout

```
dataset/
├── config/config.yaml              # Single source of truth (instances, epochs, sampling, max runtime)
├── data.yaml                       # YOLO dataset descriptor (3 classes)
├── train/ valid/ test/             # Roboflow YOLO export (images + labels)
├── manifests/                      # Generated by scripts/generate_manifest.py
├── infra/
│   ├── cloudformation.yaml         # Base stack: S3, KMS, ECR, IAM, Lambda
│   ├── ops-app.yaml                # Ops UI stack: EC2 + EIP + SG + nginx user-data
│   └── iam_policy.json             # Reference IAM policy
├── scripts/
│   ├── utils.py                    # load_config(), s3_uri(), get_logger()
│   ├── aws_helpers.py              # s3_client(), sagemaker_client(), ensure_bucket()
│   ├── progress.py                 # tqdm wrapper + poll_progress() for jobs
│   ├── yolo_helpers.py             # YOLO label / image utilities
│   ├── generate_manifest.py        # Build SageMaker GT augmented manifests
│   ├── upload_to_s3.py             # Upload raw + manifests + data.yaml
│   ├── preprocess.py               # Container-side preprocessing script
│   ├── train.py                    # Container-side YOLO training script
│   ├── train_via_processing.py     # ★ Launches train.py as a Processing job
│   ├── deploy_from_pt.py           # ★ Packages best.pt + deploys endpoint
│   ├── inference.py                # SageMaker model_fn/input_fn/predict_fn
│   ├── enable_monitoring.py        # Data capture + 3 CloudWatch alarms
│   ├── deploy_app.py               # Builds + deploys Ops UI to EC2 CFN stack
│   ├── add_cloudfront.py           # CloudFront in front of EC2
│   ├── requirements-training.txt   # Container deps for training
│   └── requirements-inference.txt  # Container deps for inference
├── app/
│   ├── server/                     # Express + AWS SDK v3 (Node 20)
│   └── web/                        # Vite + React + recharts
└── bat/                            # Numbered Windows operator runbook (01–15)
```

### Operator runbook (bat scripts)

| # | Script | Purpose |
|---|---|---|
| 01 | `01_setup.bat` | Create Python venv, install requirements.txt |
| 02 | `02_generate_manifest.bat` | Build augmented manifests |
| 03 | `03_upload_to_s3.bat` | Push raw + manifests + data.yaml to S3 |
| 04 | `04_docker_push.bat` | (Optional, unused) push custom ECR image |
| 05–06 | Pipeline upsert/start | (Optional) full SageMaker Pipeline |
| 07 | `07_train_sagemaker.bat` | Classic training job (needs quota) |
| 08 | `08_deploy.bat` | Classic deploy via Model Registry |
| 09 | `09_monitor.bat` | Enable data capture + CW alarms |
| 10 | `10_pdf.bat` | Regenerate setup PDF |
| 11 | `11_cfn_deploy.bat` | Deploy base CFN stack |
| **12** | **`12_train_via_processing.bat`** | **Primary training entry point** |
| 13 | `13_run_app.bat` | Run Ops UI locally (`:5173` + `:5174`) |
| 14 | `14_deploy_app.bat` | Deploy Ops UI to EC2 |
| 14b | `14b_install_ssm_plugin.bat` | One-time SSM plugin install |
| 15 | `15_open_app_tunnel.bat` | SSM port-forward for local debug |

---

## 3. Local Environment Setup

### 3.1 `bat/01_setup.bat`

Creates `.venv`, activates it, upgrades pip and installs the project requirements:

```cmd
python -m venv .venv
call .venv\Scripts\activate.bat
pip install --upgrade pip
pip install -r requirements.txt
```

`requirements.txt` pins:
- `boto3`, `sagemaker` (≥2.230 for serverless support)
- `ultralytics`, `opencv-python`, `Pillow`
- `pyyaml`, `python-dotenv`, `tqdm`
- `numpy<2,>=1.23.0` (the **critical pin** — see [§17](#17-known-gotchas-discovered--solved))

### 3.2 `.env` file

Auto-generated by `bat/11_cfn_deploy.bat` after the base stack is created.
Contains:

```ini
AWS_REGION=ap-south-1
AWS_ACCOUNT_ID=488772165650
S3_BUCKET=weld-defect-detection-echoisoff
SAGEMAKER_ROLE_ARN=arn:aws:iam::488772165650:role/SageMakerExecutionRole-echoisoff
```

Read by `scripts/utils.load_config()` which merges them into `config/config.yaml` at runtime (`override=False` — `.env` overrides YAML).

### 3.3 AWS CLI prerequisite

- AWS CLI v2 (`C:\Program Files\Amazon\AWSCLIV2\aws.exe`)
- `aws configure` with the project user's access keys
- Default region in the profile is `ap-south-1`; **every script and bat file pins `ap-south-1` explicitly** because the project resources live there (the only exception is the Cost-Explorer API, which is global but only callable via `us-east-1`)

---

## 4. Step 1 — Bucket & Base Infra (CloudFormation)

### 4.1 Files

- **Template**: [infra/cloudformation.yaml](infra/cloudformation.yaml)
- **Launcher**: [bat/11_cfn_deploy.bat](bat/11_cfn_deploy.bat)

### 4.2 What gets created

```mermaid
flowchart TB
  CFN[CloudFormation stack<br/>weld-defect-base] --> KMS[KMS CMK<br/>EnableKeyRotation:true]
  CFN --> S3B[S3 Bucket<br/>weld-defect-detection-echoisoff<br/>Versioning + KMS + BlockPublicAccess]
  CFN --> ECR[ECR Repo<br/>weld-defect-detection-yolo<br/>ScanOnPush]
  CFN --> ROLE[IAM Role<br/>SageMakerExecutionRole-echoisoff]
  CFN --> LMB[Lambda<br/>weld-defect-detection-trigger]
  CFN --> EVR[EventBridge Rule<br/>weekly Sun 03:00 UTC]
  ROLE --> POL[Inline policy<br/>BucketKmsAccess<br/>kms:Decrypt/Encrypt/GenerateDataKey]
  S3B -- encrypts via --> KMS
```

### 4.3 Key configuration

```yaml
# infra/cloudformation.yaml (excerpt)
Parameters:
  ProjectName:   { Type: String, Default: weld-defect-detection }
  BucketSuffix:  { Type: String }                                 # passed by bat/11
  PipelineName:  { Type: String, Default: WeldDefectPipeline }
  RetrainScheduleExpression: { Type: String, Default: "cron(0 3 ? * SUN *)" }

Resources:
  KmsKey:           { Type: AWS::KMS::Key }
  DataBucket:
    Type: AWS::S3::Bucket
    Properties:
      BucketName: !Sub "${ProjectName}-${BucketSuffix}"
      VersioningConfiguration: { Status: Enabled }
      BucketEncryption:
        ServerSideEncryptionConfiguration:
          - ServerSideEncryptionByDefault: { SSEAlgorithm: aws:kms, KMSMasterKeyID: !GetAtt KmsKey.Arn }
      PublicAccessBlockConfiguration:
        { BlockPublicAcls: true, BlockPublicPolicy: true,
          IgnorePublicAcls: true, RestrictPublicBuckets: true }

  SageMakerExecutionRole:
    Type: AWS::IAM::Role
    Properties:
      RoleName: !Sub "SageMakerExecutionRole-${BucketSuffix}"
      ManagedPolicyArns:
        - arn:aws:iam::aws:policy/AmazonSageMakerFullAccess
        - arn:aws:iam::aws:policy/AmazonS3FullAccess
        - arn:aws:iam::aws:policy/AmazonEC2ContainerRegistryFullAccess
        - arn:aws:iam::aws:policy/CloudWatchLogsFullAccess
      Policies:
        - PolicyName: BucketKmsAccess              # CRITICAL — see §17 #11
          PolicyDocument:
            Statement:
              - Effect: Allow
                Action: [kms:Decrypt, kms:GenerateDataKey, kms:Encrypt,
                         kms:DescribeKey, kms:ReEncrypt*]
                Resource: !GetAtt KmsKey.Arn
```

### 4.4 Launcher logic (`bat/11_cfn_deploy.bat`)

```bat
REM 1. Resolve/persist suffix (first run generates USERNAME+RAND, saves to .cfn-suffix)
if exist .cfn-suffix (set /p SUFFIX=<.cfn-suffix) else (
    set SUFFIX=%USERNAME%%RANDOM%
    > .cfn-suffix echo %SUFFIX%
)

REM 2. Auto-delete stuck ROLLBACK_COMPLETE stacks
if "%STACK_STATUS%"=="ROLLBACK_COMPLETE" (
    aws cloudformation delete-stack --stack-name weld-defect-base ...
    aws cloudformation wait stack-delete-complete ...
)

REM 3. Deploy stack
aws cloudformation deploy ^
  --stack-name weld-defect-base ^
  --template-file infra/cloudformation.yaml ^
  --capabilities CAPABILITY_NAMED_IAM ^
  --parameter-overrides BucketSuffix=%SUFFIX% ^
  --region ap-south-1

REM 4. Write outputs (BucketName, RoleArn, EcrRepoUri) back into .env
powershell _update_env.ps1 -EnvPath .env -Bucket %OUT_BUCKET% -RoleArn %OUT_ROLE%
```

**Why CAPABILITY_NAMED_IAM**: the SageMaker role has a named (`RoleName: !Sub`)
resource — CFN requires this acknowledgement.

**Why versioned + KMS-encrypted bucket**: regulatory compliance + protection
against accidental overwrites of training data; KMS gives us an audit trail
of every decrypt operation.

---

## 5. Step 2 — Dataset, Manifests & S3 Upload

### 5.1 Dataset

- Source: Roboflow YOLO export, three splits: `train/`, `valid/`, `test/`
- Each split has `images/` + `labels/` (one `.txt` per image, YOLO normalised format)
- `data.yaml`:
  ```yaml
  names: ["Bad Weld", "Good Weld", "Defect"]
  nc: 3
  train: ../train/images
  val:   ../valid/images
  test:  ../test/images
  ```

### 5.2 `scripts/generate_manifest.py`

Builds a **SageMaker Ground Truth augmented manifest** (JSON Lines) per split.
Format consumed by SageMaker built-in OD, Processing, Training, and GT
itself.

One manifest line:

```json
{
  "source-ref": "s3://weld-defect-detection-echoisoff/raw/train/images/foo.jpg",
  "weld-defect": {
    "image_size": [{"width": 640, "height": 640, "depth": 3}],
    "annotations": [
      {"class_id": 0, "left": 120, "top": 200, "width": 80, "height": 50}
    ]
  },
  "weld-defect-metadata": {
    "objects": [{"confidence": 1.0}],
    "class-map": {"0": "Bad Weld", "1": "Good Weld", "2": "Defect"},
    "type": "groundtruth/object-detection",
    "human-annotated": "yes",
    "creation-date": "2026-06-13T...",
    "job-name": "weld-defect"
  }
}
```

Streamed line-by-line so memory stays flat; runs in seconds for the ~1,600
image dataset.

**Run**: `bat\02_generate_manifest.bat` →
`python -m scripts.generate_manifest --split all --output-dir manifests`

### 5.3 `scripts/upload_to_s3.py`

S3 layout produced:

```
s3://weld-defect-detection-echoisoff/
  raw/
    train/{images,labels}/...
    valid/{images,labels}/...
    test/{images,labels}/...
    data.yaml
  manifests/
    train.manifest val.manifest test.manifest
```

Code flow:

```python
def main():
    cfg = load_config(args.config)
    s3 = s3_client(region)
    ensure_bucket(s3, bucket, region)                         # idempotent

    if args.only in ("all", "images"):
        upload_split(s3, bucket, raw_prefix, "train", "train")
        upload_split(s3, bucket, raw_prefix, "valid", "valid")
        upload_split(s3, bucket, raw_prefix, "test",  "test")
    if args.only in ("all", "manifests"):
        upload_manifests(s3, bucket, manifest_prefix, "manifests")
    if args.only in ("all", "data_yaml"):
        upload_data_yaml(s3, bucket, raw_prefix, "data.yaml")
```

`upload_files_parallel` uses `concurrent.futures.ThreadPoolExecutor` for
parallel uploads with a tqdm progress bar.

**Run**: `bat\03_upload_to_s3.bat` → `python -m scripts.upload_to_s3`

---

## 6. Step 3 — Preprocessing

### 6.1 `scripts/preprocess.py`

Runs **inside** a SageMaker Processing container — operates on the standard
mount points:

| Mount point | Purpose |
|---|---|
| `/opt/ml/processing/input/data/` | Raw images + labels (mirrors S3 `raw/`) |
| `/opt/ml/processing/input/config/` | `data.yaml` + `config.yaml` |
| `/opt/ml/processing/output/train/` | Cleaned train split → S3 |
| `/opt/ml/processing/output/valid/` | Cleaned valid split → S3 |
| `/opt/ml/processing/output/test/` | Cleaned test split → S3 |
| `/opt/ml/processing/output/data.yaml` | Re-emitted with absolute paths |

Operations:

1. **Verify** each image opens with Pillow; drop corrupt files
2. **Drop** images with missing/empty labels when `--drop-empty`
3. **Downscale** so long side ≤ `--target-size` (YOLO labels are
   normalised — remain valid after resize)
4. **Re-emit** `data.yaml` with container-absolute paths

```python
def process_split(split, target_size, drop_empty):
    src_images = INPUT_BASE / split / "images"
    src_labels = INPUT_BASE / split / "labels"
    dst_images = ensure_dir(OUTPUT_BASE / split / "images")
    dst_labels = ensure_dir(OUTPUT_BASE / split / "labels")
    for img_path in files:
        if drop_empty and not lbl_path.exists():
            continue
        im = _safe_open(img_path)                # verify + reopen
        if im is None:
            continue
        _maybe_downscale(im, target_size).save(out_img, quality=95)
        shutil.copyfile(lbl_path, dst_labels / lbl_path.name)
```

> In the current production flow we **skip the separate preprocess step** —
> `train_via_processing.py` mounts `raw/` directly into the training
> container. The preprocess script is kept for the full SageMaker Pipeline
> path (`pipeline/sagemaker_pipeline.py`).

---

## 7. Step 4 — Instance Setup & Training Configuration

### 7.1 The single config file: `config/config.yaml`

All instance types, epochs, sampling percentages, and time caps live in one
file. Every script reads it through `scripts.utils.load_config()`. Each cost
knob has a **commented `# PRODUCTION:` line** showing how to upgrade.

```yaml
sagemaker:
  framework:
    name: pytorch
    version: "2.3.0"          # PyTorch DLC version
    py_version: "py311"
    accelerator: "cpu"        # PRODUCTION: "gpu"

  processing:
    instance_type: "ml.t3.medium"   # 2 vCPU, $0.05/hr — quota = 4
    instance_count: 1
    volume_size_gb: 30

  training:
    instance_type: "ml.m5.large"    # 2 vCPU/8 GB, $0.115/hr CPU
    instance_count: 1
    volume_size_gb: 30
    max_run_seconds: 14400          # 4 h hard cap

  endpoint:
    name: "weld-defect-serverless"
    instance_type: "ml.t2.medium"   # $0.056/hr  (now superseded by serverless)
    initial_instance_count: 1
    data_capture_sampling_pct: 30
    autoscaling:                    # data-only block; no code wired yet
      enabled: false
      min_capacity: 1
      max_capacity: 4
      target_invocations_per_instance: 20

model:
  arch: "yolov8n.pt"      # smallest YOLOv8 (~6 MB) — best fit for CPU
  imgsz: 640
  epochs: 30              # PRODUCTION: 100
  batch: 8                # PRODUCTION (GPU): 16
  workers: 2              # match m5.large's 2 vCPU
  optimizer: "AdamW"
  lr0: 0.001
  patience: 10
  device: "cpu"           # PRODUCTION: 0

evaluation:
  conf_thres: 0.25
  iou_thres: 0.45
  metric_threshold_map50: 0.50   # min mAP to register the model
```

### 7.2 Why these specific instance choices

| Workload | Chosen | Rationale |
|---|---|---|
| Preprocess | `ml.t3.medium` | Quota = 4 by default. I/O-bound — CPU is fine. |
| **Training** | **`ml.t3.xlarge`** (via processing) | Processing quota = 2; training quota = 0 |
| Endpoint (was) | `ml.t2.medium` | Cheapest CPU endpoint with quota |
| **Endpoint (now)** | **Serverless 3072 MB** | $0 idle; 5+ concurrent capacity |

### 7.3 The Deep Learning Container (DLC)

Single source of compatibility: the **SageMaker PyTorch 2.3.0 / py311 DLC**.
Resolved at runtime via:

```python
image_uris.retrieve(
    framework="pytorch",
    region="ap-south-1",
    version="2.3.0",
    py_version="py311",
    image_scope="inference",          # or "training" / "processing"
    instance_type=instance_type,
)
# → 763104351884.dkr.ecr.ap-south-1.amazonaws.com/pytorch-inference:2.3.0-cpu-py311
```

Switching framework versions is the **only knob needed** to upgrade — no
local Docker build/push.

---

## 8. Step 5 — Model Training (Processing-as-Training Workaround)

### 8.1 Why we can't just use a Training Job

Fresh AWS accounts have **0 quota for every SageMaker Training Job instance
type**. The two quota requests opened on this account are still pending:

| Quota | Limit | Status |
|---|---|---|
| `L-3F53BF0F` ml.g4dn.xlarge training | 0 | CASE_OPENED |
| `L-611FA074` ml.m5.large training | 0 | CASE_OPENED |

**Processing-job quotas**, however, default to non-zero for the t3 family
(`ml.t3.xlarge` = 2). So we run training **inside** a Processing job.

### 8.2 `scripts/train_via_processing.py` — the launcher

```mermaid
sequenceDiagram
  participant U as User (bat/12)
  participant L as train_via_processing.py
  participant S as S3
  participant SM as SageMaker
  participant C as PyTorchProcessor container
  U->>L: --epochs 30 --batch 8
  L->>L: load_config, build cli_args
  L->>L: _write_absolute_data_yaml -> /tmp
  L->>SM: processor.run(code=train.py, inputs=[raw, config])
  SM->>S: pull DLC image (pytorch-2.3.0-cpu)
  SM->>C: mount raw/ -> /opt/ml/processing/input/data
  SM->>C: mount data.yaml -> /opt/ml/processing/input/config
  C->>C: pip install scripts/requirements-training.txt
  C->>C: python train.py --epochs 30 ...
  C->>S: upload weights/* -> processing-trained/<job>/
  C->>S: upload metrics + plots -> processing-metrics/<job>/
  L->>U: poll_progress until Completed
```

Key code:

```python
processor = PyTorchProcessor(
    framework_version="2.3.0",
    py_version="py311",
    role=cfg["aws"]["role_arn"],
    instance_type="ml.t3.xlarge",                     # ← processing quota
    instance_count=1,
    volume_size_in_gb=30,
    sagemaker_session=sm_session,
    base_job_name="weld-train-proc",
    max_runtime_in_seconds=14400,                     # 4 h hard cap
)

# Build the data.yaml the container expects (absolute paths)
tmpdir = Path(tempfile.mkdtemp(prefix="weld-yaml-"))
abs_yaml = _write_absolute_data_yaml(class_names, tmpdir / "data.yaml")
# {train: /opt/ml/processing/input/data/train/images, ...}

processor.run(
    code="train.py",
    source_dir=str(SCRIPTS_DIR),
    inputs=[
        ProcessingInput(source=s3_uri(bucket, "raw/"),
                        destination="/opt/ml/processing/input/data",
                        input_name="data"),
        ProcessingInput(source=str(abs_yaml),
                        destination="/opt/ml/processing/input/config",
                        input_name="config"),
    ],
    outputs=[
        ProcessingOutput(output_name="model",
                         source="/opt/ml/processing/output/model",
                         destination=s3_uri(bucket, "outputs/",
                                            f"processing-trained/{job_name}/")),
        ProcessingOutput(output_name="metrics",
                         source="/opt/ml/processing/output/metrics",
                         destination=s3_uri(bucket, "outputs/",
                                            f"processing-metrics/{job_name}/")),
    ],
    arguments=[
        "--arch", "yolov8n.pt",
        "--epochs", "30", "--imgsz", "640", "--batch", "8",
        "--workers", "2", "--optimizer", "AdamW", "--lr0", "0.001",
        "--patience", "10", "--device", "cpu",
        "--data-dir",   "/opt/ml/processing/input/data",
        "--config-dir", "/opt/ml/processing/input/config",
        "--model-dir",  "/opt/ml/processing/output/model",
        "--output-dir", "/opt/ml/processing/output/metrics",
    ],
    job_name=job_name, wait=False, logs=False,
)
poll_progress(...)            # custom progress bar
```

### 8.3 `scripts/train.py` — the container-side trainer

Designed to run **in both contexts**:
- Local (`python -m scripts.train`)
- SageMaker container (`/opt/ml/code/train.py`)

Detection logic:

```python
def _is_sagemaker() -> bool:
    return "SM_MODEL_DIR" in os.environ

def _resolve_paths(args):
    if _is_sagemaker():
        return { "data_dir": Path(os.environ["SM_CHANNEL_TRAINING"]),
                 "model_dir": Path(os.environ["SM_MODEL_DIR"]), ... }
    return { "data_dir": Path(args.data_dir), ... }
```

Hyperparameter precedence: `hyperparameters.json` → CLI args → defaults.

YOLO training call:

```python
from ultralytics import YOLO
model = YOLO(args.arch)
results = model.train(
    data=str(data_yaml),
    epochs=args.epochs,
    imgsz=args.imgsz,
    batch=args.batch,
    workers=args.workers,
    optimizer=args.optimizer,
    lr0=args.lr0,
    patience=args.patience,
    device=args.device,
    project=str(output_dir.parent),
    name=output_dir.name,
    exist_ok=True,
)
val = model.val(data=str(data_yaml), imgsz=args.imgsz, device=args.device)
metrics = {
    "mAP50":    float(val.box.map50),
    "mAP50-95": float(val.box.map),
    "precision":float(val.box.mp),
    "recall":   float(val.box.mr),
}
```

Outputs saved into `SM_MODEL_DIR` so they end up in the output channel:

```python
shutil.copy2(run_dir / "weights/best.pt", model_dir / "best.pt")
shutil.copy2(run_dir / "weights/last.pt", model_dir / "last.pt")
shutil.copy2(run_dir / "results.csv",     model_dir / "results.csv")
for plot in ("PR_curve.png", "F1_curve.png", "confusion_matrix.png", ...):
    if (run_dir / plot).exists():
        shutil.copy2(run_dir / plot, model_dir / plot)
(model_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
```

### 8.4 Dual-mode import gotcha

```python
try:    from scripts.utils import get_logger    # local
except ImportError: from utils import get_logger # SageMaker (scripts/ flat in /opt/ml/code)
```

---

## 9. Step 6 — Training Results & Artifacts

### 9.1 Last validated run

| Field | Value |
|---|---|
| Job name | `weld-train-proc-1781380206` |
| Instance | `ml.t3.xlarge` |
| Epochs completed | **23 of 30** (force-stopped at 4 h `MaxRuntimeInSeconds`) |
| Final mAP@50 | **0.537** (started at 0.164 epoch 1) |
| mAP@50-95 | 0.331 |
| `best.pt` size | ~6 MB |
| Cost | ~$0.80 (4 h × $0.20) |

### 9.2 Where the artifacts live

```
s3://weld-defect-detection-echoisoff/outputs/
  processing-trained/weld-train-proc-1781380206/
      best.pt                  # ONLY present if job Completed naturally
      last.pt
      metrics.json
      data.yaml
  processing-metrics/weld-train-proc-1781380206/
      weights/best.pt          # ← survives MaxRuntime force-stop
      weights/last.pt
      results.csv
      results.png
      PR_curve.png
      F1_curve.png
      confusion_matrix.png
```

**Critical recovery rule**: when a Processing job is killed by
`MaxRuntimeInSeconds`, the `processing-trained/` output channel does **not**
flush. But because `train.py` also writes Ultralytics' full run dir into the
metrics channel, the `weights/best.pt` is still there. Always check
`processing-metrics/<job>/weights/best.pt` first when recovering from a
forced stop.

### 9.3 Visualising training progress

`results.csv` (per-epoch metrics) is rendered in the Ops UI Training Jobs tab
via recharts. The PR / F1 curves are available as objects in S3.

---

## 10. Step 7 — Model Packaging & Endpoint Deployment

There are two deploy paths, both arriving at the same end state
(`weld-defect-serverless` updated to a fresh `EndpointConfig` that points
at the repacked `model.tar.gz`):

| Path | Used when | Code |
|---|---|---|
| **Ops UI Deploy tab** (recommended) | Operator picks a Completed training job from the dropdown | `app/server/src/routes/deploy.js` — in-process Node + AWS SDK v3 |
| `scripts/deploy_from_pt.py` (legacy) | Local dev / scripted runs | Python + `sagemaker` SDK |

The two paths share the same packaging logic (`best.pt` + `code/inference.py`
+ `code/requirements.txt`) and the same SageMaker resources.

### 10.1 Why a custom packaging flow

The default `register_model` + `PyTorchModel.deploy()` path:
1. Calls `sagemaker.session._create_model()` which uses our custom ECR image (we don't want to build one)
2. The SDK's automatic `code/` repack spawns a **Training job** on `ml.m5.large` — **blocked by 0 training quota**
3. Slow Model Registry approval round-trip


So we **pre-package** the tarball ourselves and use the **pre-built PyTorch
DLC inference image**.

### 10.2 `scripts/deploy_from_pt.py` — the deploy launcher

```mermaid
sequenceDiagram
  participant U as User
  participant D as deploy_from_pt.py
  participant S as S3
  participant SM as SageMaker
  U->>D: --pt-s3 s3://.../weights/best.pt
  D->>S: download best.pt -> /tmp
  D->>D: tar = best.pt + code/inference.py + code/requirements.txt
  D->>S: upload model.tar.gz -> s3://.../models/deploy-<ts>/
  D->>SM: image_uris.retrieve(pytorch, 2.3.0, py311, inference)
  D->>SM: Model(image_uri, model_data, role, env={...})
  D->>SM: model.deploy(update_endpoint=<existing?>)
  SM->>S: pull model.tar.gz
  SM->>SM: pip install code/requirements.txt
  SM->>SM: import inference; call model_fn(/opt/ml/model)
  SM-->>D: EndpointStatus=InService
```

Key code:

```python
def _build_model_tar(weights: Path, tar_path: Path) -> Path:
    """Layout inside model.tar.gz:
           best.pt                  # auto-discovered by inference.model_fn
           code/inference.py        # handler
           code/requirements.txt    # auto-installed by PT inference toolkit
       Pre-packaging means SageMaker SDK does NOT spawn a repack training job.
    """
    with tarfile.open(tar_path, mode="w:gz") as tf:
        tf.add(weights, arcname="best.pt")
        tf.add(SCRIPTS_DIR / "inference.py", arcname="code/inference.py")
        tf.add(SCRIPTS_DIR / "requirements-inference.txt",
               arcname="code/requirements.txt")            # NOTE: rename
    return tar_path

image_uri = image_uris.retrieve(
    framework="pytorch", region="ap-south-1",
    version="2.3.0", py_version="py311",
    image_scope="inference", instance_type=instance_type,
)
# 763104351884.dkr.ecr.ap-south-1.amazonaws.com/pytorch-inference:2.3.0-cpu-py311

model = Model(
    image_uri=image_uri,
    model_data=model_data,        # s3://.../models/deploy-<ts>/model.tar.gz
    role=cfg["aws"]["role_arn"],
    sagemaker_session=sm_sess,
    env={
        "SAGEMAKER_PROGRAM":            "inference.py",
        "SAGEMAKER_SUBMIT_DIRECTORY":   "/opt/ml/model/code",
        "SAGEMAKER_CONTAINER_LOG_LEVEL": "20",
        "SAGEMAKER_REGION":             "ap-south-1",
    },
    predictor_cls=Predictor,
)

# If endpoint exists, do UpdateEndpoint instead of CreateEndpoint
try:
    sm.describe_endpoint(EndpointName=endpoint_name)
    endpoint_exists = True
except Exception:
    endpoint_exists = False

model.deploy(
    initial_instance_count=1,
    instance_type="ml.t2.medium",
    endpoint_name="weld-defect-serverless",
    wait=False,
    data_capture_config=capture_cfg,        # optional via --enable-capture
    update_endpoint=endpoint_exists,
)
```

### 10.3 `requirements-inference.txt`

```
numpy<2,>=1.23.0          # CRITICAL — see §17 #2
ultralytics==8.2.103
opencv-python-headless
Pillow
```

### 10.4 Serverless conversion (2026-06-14)

The endpoint was originally provisioned `ml.t2.medium` (~$40/mo). Converted to
**SageMaker Serverless** to scale to zero.

**Why a fresh recreate** (not UpdateEndpoint): SageMaker does **not allow**
in-place swap between provisioned and serverless. Error:

```
ValidationException: Cannot add ServerlessConfig to current EndpointConfig.
To change the endpoints inference configuration, please delete and recreate
the endpoint.
```

So the sequence was:

```bash
# 1) Create the new EndpointConfig (no DataCapture — serverless doesn't support it)
aws sagemaker create-endpoint-config --cli-input-json file://serverless.json
# serverless.json:
# {
#   "EndpointConfigName": "weld-serverless-1781422000",
#   "ProductionVariants": [{
#     "VariantName": "AllTraffic",
#     "ModelName":   "pytorch-inference-2026-06-14-06-51-22-654",
#     "ServerlessConfig": {"MemorySizeInMB": 4096, "MaxConcurrency": 5}
#   }]
# }

# 2) Delete + recreate the endpoint with the SAME NAME (preserves consumers)
aws sagemaker delete-endpoint --endpoint-name weld-defect-serverless
aws sagemaker create-endpoint --endpoint-name weld-defect-serverless \
                              --endpoint-config-name weld-serverless-1781422000
aws sagemaker wait endpoint-in-service --endpoint-name weld-defect-serverless
```

**Trade-off**: Data Capture had to be removed. If needed back, either
(a) revert to provisioned, or (b) log inference results server-side in
`app/server`.

### 10.5 In-process Deploy from the Ops UI (`POST /api/deploy`)

For day-2 operations the Python deploy script is replaced by an in-process
Node flow that the EC2 Ops UI exposes as the **Deploy** tab. The flow lives
in [app/server/src/routes/deploy.js](app/server/src/routes/deploy.js) and uses
AWS SDK v3 directly — no Python spawn, no shell-out, no extra Python deps on
the EC2 host.

```mermaid
sequenceDiagram
  participant U  as Operator
  participant UI as React Deploy tab
  participant API as Express /api/deploy
  participant S3 as S3
  participant SM as SageMaker
  U->>UI: Pick "weld-scr-yolov8s-<ts>" + click Deploy
  UI->>API: POST /api/deploy { jobName, enableCapture }
  API->>SM: DescribeTrainingJob (or DescribeProcessingJob)
  API->>S3: download model.tar.gz
  API->>API: repack — best.pt + code/inference.py + code/requirements.txt
  API->>S3: upload repacked tar to models/deploy/<modelKey>-<ts>/
  API->>SM: CreateModel  (tags: TrainingJobName, ModelKey, Project, Source)
  API->>SM: CreateEndpointConfig (ServerlessConfig 4096 MB / max-conc 5)
  API->>SM: UpdateEndpoint weld-defect-serverless
  API-->>UI: { id, status: RUNNING }   (UI polls /api/deploy/jobs/:id)
  SM->>S3: pull new tar
  SM-->>UI: EndpointStatus = InService (~2 min)
```

Key behaviours:

- **`TrainingJobName` tag on the created Model** is what makes the
  Inference-tab banner (§10.7) able to map an endpoint back to its
  originating training job and look up its alias.
- **Repack is mandatory.** Training-job output tars contain `best.pt`,
  `last.pt`, `results.csv`, `weights/`, plots — the SageMaker PyTorch
  inference DLC refuses any tar with > 1 `.pt` file. We extract just
  `best.pt`, add `code/inference.py` + `code/requirements.txt`, rebuild
  the tar, and upload it to `s3://<bucket>/models/deploy/`.
- **`enableCapture=true` on a serverless endpoint is silently downgraded.**
  SageMaker rejects `DataCaptureConfig` for serverless variants with
  `ValidationException: The data capture config is not supported for
  serverless endpoint`. The route logs a warning into the deploy-job log
  and skips the capture block rather than failing.

The same logic is exposed (without the per-step log ring) at
`POST /api/launch/deploy` for the Launch-tab automation.

### 10.6 Model aliases — friendly names that survive across deploys

SageMaker training-job names are timestamp suffixes
(`weld-scr-yolov8s-1781536952`). Operators want to call a checkpoint
"Production Pilot" or "Pre-pilot v2" instead. The UI provides:

- A pencil-icon **rename column** in the Training tab — inline input with
  Save/Cancel, Enter to commit.
- A read-only banner at the top of the Inference tab — shows the alias,
  the SageMaker `Model` name, the originating training-job name and the
  model's test-set mAP@50.

Aliases are stored as a single JSON document at
`s3://<bucket>/<prefix_models>__meta/aliases.json`:

```json
{
  "aliases": {
    "weld-scr-yolov8s-1781536952": { "name": "Production Pilot", "updatedAt": "2026-06-15T..." }
  }
}
```

Routes are in [app/server/src/routes/aliases.js](app/server/src/routes/aliases.js):

| Verb | Path | Purpose |
|---|---|---|
| `GET`    | `/api/aliases`            | Whole alias map (cached 30 s) |
| `PUT`    | `/api/aliases/:jobName`   | Body `{ name }` — max 80 chars |
| `DELETE` | `/api/aliases/:jobName`   | Remove alias |

The same module exports `getAlias(jobName)` and `getAliasMap()` helpers
that `training.js` and `health.js` consume so every job-row and the
Inference banner stay consistent.

### 10.7 Inference-tab banner (`GET /api/health → model {...}`)

[`/api/health`](app/server/src/routes/health.js) was extended to look up the
endpoint's currently-active Model and enrich the response:

```json
"model": {
  "name":            "weld-yolov8s-1781543753",
  "modelKey":        "yolov8s",
  "trainingJobName": "weld-scr-yolov8s-1781536952",
  "alias":           "Production Pilot",
  "modelDataUrl":    "s3://.../models/deploy/yolov8s-1781543753/model.tar.gz",
  "createdAt":       "2026-06-15T17:08:48.000Z",
  "metrics":         { "mAP50": 0.359, "mAP50-95": 0.174, "precision": 0.663, "recall": 0.349 }
}
```

The lookup chain is:

```
DescribeEndpoint → EndpointConfigName
  → DescribeEndpointConfig → ProductionVariants[0].ModelName
    → DescribeModel + ListTags  →  TrainingJobName tag
        → getAlias(TrainingJobName) + fetchLogEvents/parseLastMetricsFromLogs
```

> **Required IAM action:** `sagemaker:DescribeModel` (added explicitly to
> the EC2 instance role's `SageMakerReadOnly` statement in
> `infra/ops-app.yaml`). `ListTags` was already present.

---

## 11. Step 8 — Inference Handler (Request/Response Contract)

### 11.1 `scripts/inference.py`

SageMaker calls four functions, in order:

```mermaid
flowchart LR
  REQ[HTTP request] --> IF[input_fn<br/>parse body -> dict]
  IF --> PF[predict_fn<br/>YOLO inference]
  PF --> OF[output_fn<br/>serialize JSON]
  OF --> RES[HTTP response]
  MF[model_fn<br/>load best.pt once on cold start] -.-> PF
```

#### `model_fn(model_dir)`

```python
def model_fn(model_dir):
    from ultralytics import YOLO
    model_dir = Path(model_dir)
    for candidate in ("best.pt", "last.pt"):
        weights = model_dir / candidate
        if weights.exists():
            return YOLO(str(weights))
    raise FileNotFoundError(f"No .pt weights found in {model_dir}")
```

Called once at container startup.

#### `input_fn(body, content_type)`

Accepts:
- `application/x-image | image/jpeg | image/png` → raw bytes
- `application/json` → `{image_b64: ...}` or `{s3_uri: s3://...}` (with optional `conf`, `iou`)

```python
def input_fn(request_body, content_type):
    if content_type in ("application/x-image", "image/jpeg", "image/png"):
        image = np.array(Image.open(io.BytesIO(request_body)).convert("RGB"))
        return {"image": image, "conf": None, "iou": None}
    if content_type == "application/json":
        payload = json.loads(request_body)
        if "image_b64" in payload:
            image = np.array(Image.open(io.BytesIO(
                base64.b64decode(payload["image_b64"]))).convert("RGB"))
        elif "s3_uri" in payload:
            bucket, key = payload["s3_uri"].replace("s3://","").split("/", 1)
            body = boto3.client("s3").get_object(Bucket=bucket, Key=key)["Body"].read()
            image = np.array(Image.open(io.BytesIO(body)).convert("RGB"))
        else:
            raise ValueError("JSON payload needs 'image_b64' or 's3_uri'")
        return {"image": image,
                "conf": _coerce_threshold(payload.get("conf")),
                "iou":  _coerce_threshold(payload.get("iou"))}
    raise ValueError(f"Unsupported content_type: {content_type}")
```

**Required JSON key is `image_b64`** — not `image`. (Real-world bug: first
serverless smoke test used `image` and got `ValueError: ...`.)

#### `predict_fn(data, model)`

Runs **two passes**:
- **Probe pass** at `conf=0.001` → harvest top score per class (so the UI can show "class X scored 0.18" even when nothing clears the user threshold)
- **User pass** at `conf=<user_or_default>` → filtered detections returned to caller

```python
_PROBE_CONF = 0.001

def predict_fn(data, model):
    image = data["image"]
    conf  = data["conf"] or CONF_THRES
    iou   = data["iou"]  or IOU_THRES

    results = model.predict(source=image, conf=_PROBE_CONF, iou=iou, verbose=False)
    class_names, per_class_top, all_boxes = {}, {}, []
    for r in results:
        class_names.update(r.names or {})
        for b in (r.boxes or []):
            cls = int(b.cls.item()); c = float(b.conf.item())
            per_class_top[cls] = max(per_class_top.get(cls, 0.0), c)
            all_boxes.append({"cls": cls, "conf": c, "bbox": b.xyxy[0].tolist()})

    detections = [
        {"class_id": b["cls"], "class_name": class_names.get(b["cls"], str(b["cls"])),
         "confidence": b["conf"],
         "bbox": {"x1": b["bbox"][0], "y1": b["bbox"][1],
                  "x2": b["bbox"][2], "y2": b["bbox"][3]}}
        for b in all_boxes if b["conf"] >= conf
    ]
    class_scores = [
        {"class_id": k, "class_name": class_names.get(k, str(k)),
         "score": per_class_top.get(k, 0.0)}
        for k in sorted(per_class_top)
    ]
    return {"detections": detections, "class_scores": class_scores,
            "conf": conf, "iou": iou, "probe_conf": _PROBE_CONF}
```

#### `output_fn(prediction, accept)`

```python
def output_fn(prediction, accept):
    if accept in ("application/json", "*/*", ""):
        return json.dumps(prediction).encode("utf-8")
    raise ValueError(f"Unsupported accept: {accept}")
```

### 11.2 Response example

```json
{
  "detections": [
    {"class_id": 0, "class_name": "Bad Weld", "confidence": 0.255,
     "bbox": {"x1": 445.3, "y1": 522.7, "x2": 513.5, "y2": 639.7}}
  ],
  "class_scores": [
    {"class_id": 0, "class_name": "Bad Weld",  "score": 0.255},
    {"class_id": 1, "class_name": "Good Weld", "score": 0.084},
    {"class_id": 2, "class_name": "Defect",    "score": 0.039}
  ],
  "conf": 0.25, "iou": 0.45, "probe_conf": 0.001
}
```

### 11.3 Smoke test (PowerShell)

```powershell
$img = ".\test\images\foo.jpg"
$b64 = [Convert]::ToBase64String([IO.File]::ReadAllBytes($img))
$payload = @{ image_b64 = $b64; conf = 0.25 } | ConvertTo-Json -Compress
[IO.File]::WriteAllText("$env:TEMP\p.json", $payload)
aws sagemaker-runtime invoke-endpoint --region ap-south-1 `
  --endpoint-name weld-defect-serverless `
  --content-type application/json `
  --body "fileb://$env:TEMP\p.json" "$env:TEMP\r.json"
Get-Content "$env:TEMP\r.json"
```

Observed latency post-serverless:
- **Cold** (after idle): ~3.95 s
- **Warm**: ~3.4 s (CPU YOLO @ 640 × 640)

---

## 12. Step 9 — Monitoring & Alarms

### 12.1 `scripts/enable_monitoring.py`

Idempotent. Does three things:

1. Clone current EndpointConfig + attach `DataCaptureConfig` + `UpdateEndpoint`
2. Create 3 CloudWatch alarms on the endpoint's built-in metrics
3. (Intentionally skipped) DefaultModelMonitor schedule — tabular-only, ~$0.115/hr; image-model drift is handled by the Ops UI Drift tab

```python
def _new_endpoint_config_with_capture(sm, src_cfg, kms_key_arn, dest_uri, pct):
    new_name = f"{src_cfg['EndpointConfigName']}-cap-{int(time.time())}"
    pv = [{k: v for k, v in p.items()
           if k in ("VariantName","ModelName","InitialInstanceCount",
                    "InstanceType","InitialVariantWeight",
                    "AcceleratorType","ServerlessConfig")}
          for p in src_cfg["ProductionVariants"]]
    capture = {
      "EnableCapture": True,
      "InitialSamplingPercentage": pct,             # default 30
      "DestinationS3Uri": dest_uri,                 # s3://.../monitoring/data-capture
      "CaptureOptions":[{"CaptureMode":"Input"},{"CaptureMode":"Output"}],
      "CaptureContentTypeHeader": {
          "CsvContentTypes":["text/csv"],
          "JsonContentTypes":["application/json"]
      },
    }
    if kms_key_arn:
        capture["KmsKeyId"] = kms_key_arn
    sm.create_endpoint_config(EndpointConfigName=new_name,
                              ProductionVariants=pv,
                              DataCaptureConfig=capture,
                              KmsKeyId=kms_key_arn)
    return new_name
```

### 12.2 The 3 alarms (free-tier friendly: $0.10/mo each)

| Alarm | Metric | Condition |
|---|---|---|
| `weld-defect-serverless-ModelLatencyHigh` | `ModelLatency` (Average, 5 min) | > 2,000,000 µs (= 2 s) |
| `weld-defect-serverless-4XXErrors` | `Invocation4XXErrors` (Sum, 5 min) | ≥ 1 |
| `weld-defect-serverless-5XXErrors` | `Invocation5XXErrors` (Sum, 1 min) | ≥ 1 |

```python
cw.put_metric_alarm(
    AlarmName=name,
    Namespace="AWS/SageMaker",
    MetricName=metric, Statistic=statistic,
    Period=period, EvaluationPeriods=1,
    Threshold=threshold, ComparisonOperator=comparison,
    TreatMissingData="notBreaching",
    Dimensions=[
        {"Name": "EndpointName", "Value": "weld-defect-serverless"},
        {"Name": "VariantName",  "Value": "AllTraffic"},
    ],
    ActionsEnabled=True,
)
```

> **Post-serverless caveat**: Data Capture was disabled when we converted to
> serverless. The 3 alarms remain in place and continue to work (they only
> depend on built-in metrics, not capture).

---

## 13. Step 10 — Ops UI (React + Express on EC2)

### 13.1 Stack

```mermaid
flowchart TB
  subgraph BR[Browser]
    SPA[React + Vite + recharts]
  end
  subgraph VM[EC2 AL2023 t3.micro]
    NGX[nginx :80<br/>Basic Auth realm]
    API[Express + AWS SDK v3<br/>weld-ops.service :5174]
    DIST[/opt/weld-app/app/web/dist/]
  end
  SPA -- /api/* --> NGX
  SPA -- / --> NGX
  NGX -- proxy_pass --> API
  NGX -- static --> DIST
  API -- sagemaker-runtime --> EP[weld-defect-serverless]
  API -- s3 --> S3M[(monitoring/data-capture)]
  API -- cloudwatch --> CWA[Alarms+Metrics]
  API -- cost-explorer --> CE[Cost Explorer<br/>us-east-1 ONLY]
```

### 13.2 The tabs

The SPA mounts 16 tabs (`app/web/src/App.jsx`); the most-used in operations:

| Tab | Backend route | Returns |
|---|---|---|
| **Inference**       | `POST /api/predict`              | Uploads image → InvokeEndpoint → bbox JSON + drawn canvas. Top-of-tab **banner** shows the currently-deployed model's alias, modelKey, training-job name and mAP@50 (from `/api/health.model`). |
| **Validation**      | `POST /api/predict` (batched)    | Score a folder of test images and compute confusion matrix / per-class metrics |
| **Endpoint Health** | `GET /api/health`                | Endpoint status, last-hour latency/invocations/errors, **deployed-model info block** |
| **Data Capture**    | `GET /api/capture`               | List captured JSONL records from S3 (only useful for provisioned endpoints) |
| **Model Drift**     | `GET /api/drift`                 | Per-hour mean top-1 confidence + head-vs-tail delta |
| **Training**        | `GET /api/training`              | Unified list of training + processing jobs. Includes an inline-editable **Alias** column (rename column) backed by `/api/aliases`. |
| **Launch**          | `POST /api/launch`               | Enqueue one or more new training jobs (per-model HP grid, spot, instance type) |
| **Live Training**   | `GET /api/training/:job`         | Per-epoch curves + ETA for an in-flight job |
| **Compare**         | `GET /api/training` + per-job    | Side-by-side metrics tables for completed jobs |
| **Deploy**          | `POST /api/deploy`               | Repack `best.pt` + UpdateEndpoint, with live deploy-log polling |
| **S3 Browser**      | `GET /api/s3`                    | Browse the project bucket |
| **Cost**            | `GET /api/cost`                  | MTD cost via Cost Explorer (pinned `us-east-1`, cached 60 s) |
| **Documents**       | `GET /docs/*.pdf` (static)       | Download generated docs PDFs |
| **Setup Guide**     | (static)                          | Inlined SETUP_GUIDE walkthrough |
| **Architecture**    | (static)                          | Inlined architecture diagram |
| **Dashboard**       | `GET /api/health` + `/api/cost`  | Single-page green/red status summary |

### 13.3 CloudFormation stack `weld-defect-ops-app`

`infra/ops-app.yaml` creates:

- **IAM role** `InstanceRole` (assumed by `ec2.amazonaws.com`):
  - `AmazonSSMManagedInstanceCore` (SSM Session Manager → no SSH needed)
  - `sagemaker:InvokeEndpoint` scoped to the one endpoint ARN
  - `sagemaker:Describe* / List*` for status panels
  - `sagemaker:CreateModel/EndpointConfig/UpdateEndpoint` for the Deploy-from-UI button
  - `iam:PassRole` to `SageMakerExecutionRole-*` (condition: `iam:PassedToService=sagemaker.amazonaws.com`)
  - `cloudwatch:GetMetricStatistics / DescribeAlarms`
  - `ce:GetCostAndUsage`
  - `s3:ListBucket / GetObject / PutObject / DeleteObject` on the project bucket
  - `ssm:GetParameter` on the basic-auth SSM parameter
  - `kms:Decrypt / DescribeKey / GenerateDataKey` on the project KMS key
- **SG** allowing :80 from 0.0.0.0/0 (auth at app layer); all outbound open
- **EC2 instance** (t3.micro, AL2023, 16 GB gp3) — user-data:
  ```bash
  # packages
  dnf -y install nodejs nginx tar gzip
  # fetch app bundle
  aws s3 cp s3://${DataBucket}/${AppBundleKey} /tmp/app-bundle.tar.gz
  tar -xzf /tmp/app-bundle.tar.gz -C /opt/weld-app
  cd /opt/weld-app/app/server
  sudo -u ec2-user npm install --omit=dev --no-audit --no-fund
  # systemd unit weld-ops.service
  cat >/etc/systemd/system/weld-ops.service <<EOF
  [Service]
  Type=simple
  User=ec2-user
  WorkingDirectory=/opt/weld-app/app/server
  Environment=APP_SERVER_PORT=5174
  Environment=AWS_REGION=ap-south-1
  Environment=S3_BUCKET=${DataBucket}
  Environment=APP_BASIC_AUTH_USER=${BasicAuthUser}
  Environment=APP_BASIC_AUTH_PASS=$BA_PASS
  ExecStart=/usr/bin/node src/index.js
  Restart=always
  [Install]
  WantedBy=multi-user.target
  EOF
  systemctl enable --now weld-ops.service
  # WRITE a complete nginx.conf (do NOT sed the default — see §17 #5)
  cat >/etc/nginx/nginx.conf <<'EOF'
  user nginx; worker_processes auto;
  events { worker_connections 1024; }
  http { include /etc/nginx/mime.types; client_max_body_size 20m;
         include /etc/nginx/conf.d/*.conf; }
  EOF
  cat >/etc/nginx/conf.d/weld-ops.conf <<'EOF'
  server {
      listen 80 default_server;
      location / {
          proxy_pass http://127.0.0.1:5174;
          proxy_set_header Host $host;
          proxy_set_header X-Real-IP $remote_addr;
          proxy_read_timeout 120s;
      }
  }
  EOF
  systemctl enable --now nginx
  ```
- **Elastic IP** attached to the instance for a stable URL

### 13.4 `scripts/deploy_app.py` — the deploy launcher

1. `npm install` + `npm run build` in `app/web/` (produces `dist/`)
2. Package `tar.gz`:
   ```
   app/server/...        (source, package.json — node_modules installed on EC2)
   app/web/dist/...      (built React assets)
   config/config.yaml    (so server can read it)
   ```
3. Upload to `s3://<bucket>/app/bundle-<ts>.tar.gz`
4. Generate 24-char URL-safe password (Python `secrets`), store in SSM SecureString `/weld-defect/ops-app/basic-auth-pass`
5. `aws cloudformation deploy` with the bundle key + SSM name as parameters
6. Wait for `CREATE_COMPLETE` / `UPDATE_COMPLETE`
7. Print public URL + credentials

**Important**: CFN does **not** re-run user-data on UpdateStack. To ship new
code you either:
- Terminate the EC2 (CFN auto-recreates and reruns user-data), or
- SSM-push new files into `/opt/weld-app/app/web/dist/` and `systemctl restart weld-ops`

### 13.5 Auth flow

```mermaid
sequenceDiagram
  participant BR as Browser
  participant CF as CloudFront
  participant NX as nginx
  participant AP as Express
  participant SM as SageMaker
  BR->>CF: GET / (no auth)
  CF->>NX: forward
  NX-->>CF: 401 WWW-Authenticate: Basic
  CF-->>BR: 401
  BR->>BR: prompt user
  BR->>CF: GET / Authorization: Basic ...
  CF->>NX: forward (AllViewer policy forwards Authorization)
  NX->>NX: check creds against $APP_BASIC_AUTH_USER/PASS
  NX->>AP: proxy_pass :5174
  AP-->>NX: index.html
  NX-->>CF: 200
  CF-->>BR: 200 (cached: no, see §14)
  BR->>AP: POST /api/predict (image)
  AP->>SM: InvokeEndpoint
  SM-->>AP: detections JSON
  AP-->>BR: JSON
```

---

## 14. Step 11 — CloudFront Distribution (HTTPS + Corporate Proxy Bypass)

### 14.1 Why CloudFront

Corporate Squid proxies often **block raw HTTP to arbitrary EC2 IPs** but
allow `*.cloudfront.net` over HTTPS. CloudFront also gives us:
- Free TLS (CloudFront default cert on `*.cloudfront.net`)
- IPv6
- Global edge presence (PriceClass_100 = US + EU for cost)

### 14.2 `scripts/add_cloudfront.py` — idempotent creation

```python
EC2_DNS    = "ec2-34-195-128-35.compute-1.amazonaws.com"
ORIGIN_ID  = "weld-defect-ec2-origin"
CALLER_REF = "weld-defect-ops-app-cf-1"

def _find_existing(cf):
    for page in cf.get_paginator("list_distributions").paginate():
        for d in page.get("DistributionList", {}).get("Items", []) or []:
            for o in d.get("Origins", {}).get("Items", []):
                if o.get("DomainName") == EC2_DNS:
                    return d
    return None
```

If a distribution already targets the EC2 DNS, the script prints its URL and
exits.

### 14.3 Critical configuration

```python
"DefaultCacheBehavior": {
    "TargetOriginId": ORIGIN_ID,
    "ViewerProtocolPolicy": "redirect-to-https",
    "AllowedMethods": {"Quantity":7, "Items":["GET","HEAD","OPTIONS","PUT","POST","PATCH","DELETE"]},
    "Compress": True,
    # AWS-managed CachingDisabled  → no caching of dynamic API responses
    "CachePolicyId":         "4135ea2d-6df8-44a3-9df3-4b5a84be39ad",
    # AWS-managed AllViewer        → forwards Authorization header end-to-end
    "OriginRequestPolicyId": "216adef6-5c7f-47e4-b989-5492eafa07d3",
}
```

- **CachingDisabled** — API responses must not be cached (image inference, alarm state, costs)
- **AllViewer** — forwards **all** headers/cookies/query strings including `Authorization` — without this Basic Auth would be stripped

### 14.4 Live URL

`https://d155rzbd1q77cg.cloudfront.net/` → distribution `d155rzbd1q77cg`

---

## 15. Step 12 — Cost-Optimisation Strategy

### 15.1 Cost journey

| Stage | Monthly | What changed |
|---|---|---|
| **Initial provisioned + dup endpoints** | ~$54/mo | weld endpoint ml.t2.medium $40 + duplicate toyota/cv endpoints + CV-platform base stack + EC2/EBS/EIP $12.5 + misc |
| **Tier-A cleanup** (delete toyota endpoint, CV stacks, old endpoint-configs/models) | ~$45/mo | Removed orphan endpoints + CFN stacks + secrets |
| **Serverless conversion** (weld endpoint → SageMaker Serverless) | ~$14/mo | $0 idle endpoint, $0.20/1k invocations |
| **EC2 schedule** (11:00–23:00 IST only) | **~$10.50/mo** | Halve EC2 runtime |

### 15.2 Current monthly baseline

| Component | Cost/mo |
|---|---|
| EC2 t3.micro (12 h/day) | $3.80 |
| EBS gp3 16 GB | $1.28 |
| Elastic IP (allocated, $0.005/hr) | $3.65 |
| KMS CMK | $1.00 |
| CloudWatch alarms × 3 | $0.30 |
| S3 storage (~few GB) | $0.30–0.50 |
| CloudFront (light traffic, 1 TB always-free) | ~$0 |
| **SageMaker Serverless (idle)** | **$0** |
| SSM SecureString (Standard) | $0 |
| **Total** | **~$10.50/mo** |

### 15.3 Strategy table

| Knob | Action | Saving |
|---|---|---|
| **Endpoint** | Provisioned `ml.t2.medium` → SageMaker Serverless 3072 MB | -$40/mo |
| **EC2 schedule** | EventBridge Scheduler 11:00–23:00 IST | -$3.80/mo |
| **Duplicate endpoints** | Delete toyota-yolov8-endpoint + cv-platform-base | -$? (removed before tracking) |
| **Old endpoint-configs/models** | Delete (free, but reduces clutter + capture spend) | $0 + cleanliness |
| **CV Platform secret** | `--force-delete-without-recovery` (avoid 30-day retention bill) | -$0.40 |
| **CV Platform S3 bucket** | Empty + delete | -$0.30 |
| **Data Capture** | Disabled at serverless conversion (cannot run on serverless) | -$0.10–1/mo (S3 PUT + storage) |

### 15.4 Serverless config details

```json
{
  "MemorySizeInMB": 3072,
  "MaxConcurrency": 5,
  "ProvisionedConcurrency": 0
}
```

- **Memory**: 3072 MB is the sweet spot for YOLO 8n + Pillow + numpy (loads in ~1 GB; rest is image working memory)
- **MaxConcurrency**: 5 = max simultaneous in-flight requests; cheap to bump
- **No provisioned concurrency** = true scale-to-zero
- **Cold start**: ~3–4 s the first call after idle, then warm
- **Per-call cost**: ~$0.20 / 1,000 invocations + ~$0.0001/call compute

### 15.5 EC2 daily schedule (EventBridge Scheduler)

```mermaid
flowchart LR
  S1[Schedule weld-ec2-start<br/>cron(0 11 * * ? *)<br/>Asia/Kolkata] -- ec2:StartInstances --> I[i-04620ebc0ceb61495]
  S2[Schedule weld-ec2-stop<br/>cron(0 23 * * ? *)<br/>Asia/Kolkata] -- ec2:StopInstances --> I
  R[IAM Role<br/>WeldEc2SchedulerRole] -.- S1
  R -.- S2
```

**IAM trust policy** (`scheduler.amazonaws.com` with `aws:SourceAccount` condition):

```json
{
  "Version": "2012-10-17",
  "Statement": [{
    "Effect": "Allow",
    "Principal": { "Service": "scheduler.amazonaws.com" },
    "Action": "sts:AssumeRole",
    "Condition": { "StringEquals": { "aws:SourceAccount": "488772165650" } }
  }]
}
```

**Permission** (scoped to the single instance ARN):

```json
{
  "Version": "2012-10-17",
  "Statement": [{
    "Effect": "Allow",
    "Action": ["ec2:StartInstances", "ec2:StopInstances"],
    "Resource": "arn:aws:ec2:ap-south-1:488772165650:instance/i-04620ebc0ceb61495"
  }]
}
```

**Schedule body**:

```json
{
  "Name": "weld-ec2-start",
  "ScheduleExpression": "cron(0 11 * * ? *)",
  "ScheduleExpressionTimezone": "Asia/Kolkata",
  "State": "ENABLED",
  "FlexibleTimeWindow": { "Mode": "OFF" },
  "Target": {
    "Arn":     "arn:aws:scheduler:::aws-sdk:ec2:startInstances",
    "RoleArn": "arn:aws:iam::488772165650:role/WeldEc2SchedulerRole",
    "Input":   "{\"InstanceIds\":[\"i-04620ebc0ceb61495\"]}"
  }
}
```

`Asia/Kolkata` timezone is **native** to EventBridge Scheduler — no UTC math.
The systemd `weld-ops.service` + `nginx` are `enable --now` so they
auto-start on boot — UI is live ~30 s after 11:00 IST.

### 15.6 Credit runway

- Issued: $120 ($100 Free Tier + $20 Lambda promo)
- Used (5 days): $47.81 (mostly pre-cleanup endpoint + training jobs)
- **Remaining**: $72.19, expires 09 June 2027
- At new $10.50/mo burn: **6+ months runway**, well within expiry

### 15.7 Optional further savings

- Stop EC2 entirely between demos: $10.50 → ~$5/mo (frees ~14 months runway)
- Release Elastic IP: -$3.65/mo (but loses stable URL behind CloudFront)
- Shrink EBS 16 → 8 GB: -$0.64/mo

---

## 16. Operational Runbook

### 16.1 Restart Ops UI services on EC2

```powershell
aws ssm send-command --region ap-south-1 `
  --instance-ids i-04620ebc0ceb61495 `
  --document-name AWS-RunShellScript `
  --parameters 'commands=["sudo systemctl restart weld-ops && sudo systemctl restart nginx"]'
```

### 16.2 Redeploy a new model

**Preferred** — use the Ops UI **Deploy** tab (pick a completed training job
from the dropdown, click Deploy, watch the in-modal log; takes ~5 s API +
~2 min for the endpoint to come back `InService`).

Programmatic equivalent:

```powershell
$auth = "weldops:<password>"
$body = '{"jobName":"weld-scr-yolov8s-<ts>","enableCapture":false}'
Set-Content $env:TEMP\dep.json $body -Encoding ASCII -NoNewline
curl.exe -u $auth -H "Content-Type: application/json" `
         --data-binary "@$env:TEMP/dep.json" `
         https://d155rzbd1q77cg.cloudfront.net/api/deploy
```

Legacy / local-dev fallback:

```powershell
python -m scripts.deploy_from_pt `
  --pt-s3 s3://weld-defect-detection-echoisoff/outputs/processing-metrics/<job>/weights/best.pt
```

For serverless endpoints the in-place UpdateEndpoint works — only
provisioned↔serverless transitions need delete + recreate.

### 16.3 Force-start/stop EC2 outside schedule

```powershell
aws ec2 start-instances --region ap-south-1 --instance-ids i-04620ebc0ceb61495
aws ec2 stop-instances  --region ap-south-1 --instance-ids i-04620ebc0ceb61495
```

### 16.4 Smoke-test endpoint (PowerShell)

See [§11.3](#113-smoke-test-powershell).

### 16.5 Tail SageMaker logs

```powershell
aws logs tail /aws/sagemaker/ProcessingJobs --region ap-south-1 `
  --follow --since 10m 2>$null > C:\Temp\joblog.txt
Get-Content C:\Temp\joblog.txt -Tail 40
```

> Direct `aws logs tail | Select-Object -Last 40` truncates due to PowerShell's
> charmap encoding — always redirect to file first.

### 16.6 Disable a schedule temporarily

```powershell
# Pull current schedule, flip State, push back
aws scheduler get-schedule --region ap-south-1 --name weld-ec2-stop > $env:TEMP\s.json
# edit "State": "DISABLED"
aws scheduler update-schedule --region ap-south-1 --name weld-ec2-stop `
  --cli-input-json file://$env:TEMP/s.json
```

### 16.7 Local Ops UI dev loop

```bat
bat\13_run_app.bat
REM  -> backend on http://localhost:5174
REM  -> frontend on http://localhost:5173 (Vite proxies /api)
```

### 16.8 SSM port-forward to live EC2 (debug)

```bat
bat\15_open_app_tunnel.bat
REM  -> http://localhost:8080  (forwarded to instance :80)
```

---

## 17. Known Gotchas (Discovered & Solved)

| # | Issue | Symptom | Fix |
|---|---|---|---|
| 1 | AWS CLI default region varies per dev | Resources created/listed in wrong region | All scripts pin `region_name="ap-south-1"` (the only exception: Cost Explorer, pinned to `us-east-1`) |
| 2 | `numpy ≥ 2` breaks PyTorch 2.3 DLC | `RuntimeError: Numpy is not available` at first batch | First line of `requirements-{training,inference}.txt` = `numpy<2,>=1.23.0` |
| 3 | Force-stop doesn't flush `processing-trained/` | `best.pt` missing after MaxRuntime kill | Recover from `processing-metrics/<job>/weights/best.pt` |
| 4 | `register_model` + `deploy()` spawns repack training job (0 quota) | Deploy stuck/failing | Use `scripts/deploy_from_pt.py` or the Ops UI **Deploy** tab (both pre-package the tarball and call the inference DLC directly) |
| 5 | AL2023 `nginx.conf` cannot be `sed -i`'d | `nginx -t` fails: missing `}` | User-data writes a **complete** custom `nginx.conf` |
| 6 | Corporate proxies block raw EC2 IPs | UI loads from home but not office | CloudFront with `CachingDisabled` + `AllViewer` |
| 7 | Systemd unit name is `weld-ops.service`, not `weld-app` | `systemctl restart weld-app` fails | Memorised; all runbooks updated |
| 8 | Cost Explorer client only in `us-east-1` | `BadRequest` from ap-south-1 | Pinned regardless of session region |
| 9 | Serverless does **not** support Data Capture | `ValidationException` on create-endpoint-config | `/api/deploy` detects `enableCapture=true` on serverless, logs a warning and **silently skips** `DataCaptureConfig` instead of failing |
| 10 | Cannot swap provisioned↔serverless via UpdateEndpoint | `Cannot add ServerlessConfig...` | Delete + recreate endpoint (same name preserves consumers) |
| 11 | `AmazonS3FullAccess` does **not** grant KMS Decrypt | SageMaker job fails: `kms:Decrypt access denied` | Inline `BucketKmsAccess` policy on the SageMaker role |
| 12 | `tqdm` writes to stderr | PowerShell flags exit code 1 | Cosmetic; check `$LASTEXITCODE` only where it matters |
| 13 | EIP charged $0.005/hr whether attached or not | Surprise $3.65/mo | Release EIP when not needed; otherwise accept as cost-of-stability |
| 14 | `aws ssm get-parameter` JSON output truncated by PowerShell encoding | Garbled values | Use `--query Parameter.Value --output text` |
| 15 | `PowerShell here-strings` break `aws --cli-input-json` inline JSON | `Invalid JSON: Expecting property name enclosed in double quotes` | Write the JSON to a temp file and pass `--cli-input-json file://...` |

---

## 18. Future Work

- **Training quota approvals** — `ml.g4dn.xlarge` would cut a 30-epoch run from 4+ h to ~30 min
- **CI/CD** — GitHub Actions on `app/**` change → auto-bundle + UpdateStack
- **Auth upgrade** — Cognito user pool or ALB OIDC, retire HTTP Basic Auth
- **Server-side data capture** — log inference results in Express → S3 (so drift dashboards still work post-serverless)
- **Active learning loop** — flag low-confidence captures, queue for relabeling
- **Edge deployment** — export ONNX/TensorRT for in-line factory cameras (no AWS call per frame)
- **Auto-scaling** — wire `autoscaling.*` block in config (currently data-only)
- **Multi-tenant** — separate IAM + bucket per customer, single endpoint

---

## Appendix A — Endpoint URLs

| What | URL |
|---|---|
| Ops UI (public, recommended) | https://d155rzbd1q77cg.cloudfront.net/ |
| Ops UI (origin, blocked by some proxies) | http://35.154.162.47/ |
| SageMaker endpoint | `arn:aws:sagemaker:ap-south-1:488772165650:endpoint/weld-defect-serverless` |
| CloudWatch alarms | https://ap-south-1.console.aws.amazon.com/cloudwatch/home?region=ap-south-1#alarmsV2: |
| Billing credits | https://console.aws.amazon.com/billing/home#/credits |

## Appendix B — Quick reference: file → step

| Step | Primary file(s) |
|---|---|
| 1. Base CFN | [infra/cloudformation.yaml](infra/cloudformation.yaml), [bat/11_cfn_deploy.bat](bat/11_cfn_deploy.bat) |
| 2. Manifests | [scripts/generate_manifest.py](scripts/generate_manifest.py) |
| 3. S3 upload | [scripts/upload_to_s3.py](scripts/upload_to_s3.py) |
| 4. Preprocess | [scripts/preprocess.py](scripts/preprocess.py) |
| 5. Config | [config/config.yaml](config/config.yaml) |
| 6. Training | [scripts/train_via_processing.py](scripts/train_via_processing.py), [scripts/train.py](scripts/train.py) |
| 7. Deploy | [scripts/deploy_from_pt.py](scripts/deploy_from_pt.py) (legacy), [app/server/src/routes/deploy.js](app/server/src/routes/deploy.js) (Ops UI, primary), [app/server/src/lib/repack.js](app/server/src/lib/repack.js), [scripts/inference.py](scripts/inference.py) |
| 8. Monitor | [scripts/enable_monitoring.py](scripts/enable_monitoring.py) |
| 9. Ops UI | [infra/ops-app.yaml](infra/ops-app.yaml), [scripts/deploy_app.py](scripts/deploy_app.py), [app/server/](app/server/), [app/web/](app/web/) |
| 10. CloudFront | [scripts/add_cloudfront.py](scripts/add_cloudfront.py) |
| 11. Serverless + EC2 schedule | (AWS CLI, see §10.4 and §15.5) |

---

*Last updated: 15 June 2026 — in-process Deploy tab + model aliases +
Inference-banner; superseded the Python `deploy_from_pt` spawn from the Ops
UI (the script remains as a local-dev / emergency CLI). All identifiers
refreshed for account 488772165650 in ap-south-1.*
