"""
generate_setup_pdf.py
=====================
Builds `docs/SETUP_GUIDE.pdf` -- a self-contained instruction manual for the
Weld Defect Detection AWS project.

Run it with:
    python -m docs.generate_setup_pdf

Dependencies:  pip install reportlab
"""
from __future__ import annotations

from pathlib import Path
from reportlab.lib.colors import HexColor, black, white
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Paragraph,
    PageBreak,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

# ---------------------------------------------------------------------------
# Styles
# ---------------------------------------------------------------------------
BRAND = HexColor("#0B3D91")
ACCENT = HexColor("#1FA2FF")
GRAY = HexColor("#444444")

styles = getSampleStyleSheet()

styles.add(ParagraphStyle(
    name="Title2", parent=styles["Title"],
    fontSize=26, leading=30, textColor=BRAND, spaceAfter=12,
))
styles.add(ParagraphStyle(
    name="Heading", parent=styles["Heading1"],
    fontSize=18, leading=22, textColor=BRAND, spaceBefore=18, spaceAfter=8,
))
styles.add(ParagraphStyle(
    name="Sub", parent=styles["Heading2"],
    fontSize=14, leading=18, textColor=ACCENT, spaceBefore=10, spaceAfter=6,
))
styles.add(ParagraphStyle(
    name="Body2", parent=styles["BodyText"],
    fontSize=10.5, leading=14, textColor=black, spaceAfter=6, alignment=TA_LEFT,
))
styles.add(ParagraphStyle(
    name="Note", parent=styles["BodyText"],
    fontSize=9.5, leading=12, textColor=GRAY, leftIndent=8, spaceAfter=6,
))
CODE_STYLE = ParagraphStyle(
    name="Code", parent=styles["Code"],
    fontName="Courier", fontSize=9, leading=11, leftIndent=6, rightIndent=6,
    backColor=HexColor("#F4F6F8"), borderColor=HexColor("#D0D7DE"),
    borderWidth=0.5, borderPadding=6, spaceBefore=4, spaceAfter=8,
)


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------
def H1(t):       return Paragraph(t, styles["Heading"])
def H2(t):       return Paragraph(t, styles["Sub"])
def P(t):        return Paragraph(t, styles["Body2"])
def N(t):        return Paragraph(t, styles["Note"])
def Code(t):     return Preformatted(t.strip("\n"), CODE_STYLE)
def Gap(h=6):    return Spacer(1, h)


def file_table(rows):
    t = Table(
        [["File", "Purpose"]] + rows,
        colWidths=[6.5 * cm, 10.5 * cm],
        hAlign="LEFT",
    )
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), BRAND),
        ("TEXTCOLOR",  (0, 0), (-1, 0), white),
        ("FONTNAME",   (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE",   (0, 0), (-1, -1), 9.5),
        ("VALIGN",     (0, 0), (-1, -1), "TOP"),
        ("GRID",       (0, 0), (-1, -1), 0.25, HexColor("#B0B0B0")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [white, HexColor("#F7F9FC")]),
        ("LEFTPADDING",  (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING",   (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING",(0, 0), (-1, -1), 4),
    ]))
    return t


# ---------------------------------------------------------------------------
# Content
# ---------------------------------------------------------------------------
def build_story():
    story = []

    # ===== COVER =====================================================
    story += [
        Spacer(1, 5 * cm),
        Paragraph("Weld Defect Detection", styles["Title2"]),
        Paragraph("End-to-End YOLO Object Detection on AWS SageMaker",
                  styles["Sub"]),
        Gap(20),
        P("This guide explains every component of the project, how the pieces "
          "fit together, and the exact commands required to take the system "
          "from an empty AWS account to a live monitored endpoint."),
        Gap(12),
        P("<b>Quick start (Windows):</b> double-click "
          "<font face='Courier'>start.bat</font> in the project root to get an "
          "interactive menu. Every long-running step shows a progress bar."),
        Gap(12),
        N("Audience: ML / cloud engineers responsible for setup and operation."),
        N("Prerequisites: AWS account with admin rights, Docker, Python 3.10+, "
          "AWS CLI v2 configured."),
        PageBreak(),
    ]

    # ===== 1. ARCHITECTURE ===========================================
    story += [
        H1("1. Architecture overview"),
        P("The system implements the standard AWS reference architecture for "
          "computer vision in production:"),
        Code("""
Raw images (S3 raw zone)
        |
        v
+--------------------+
|  Ground Truth      |    <-- generate_manifest.py builds JSONL manifests
+--------------------+
        |
        v
+--------------------+
|  SageMaker         |    <-- scripts/preprocess.py
|  Processing        |
+--------------------+
        |
        v
+--------------------+
|  SageMaker         |    <-- scripts/train.py (running in ECR container)
|  Training (GPU)    |        Triggered by pipeline/sagemaker_pipeline.py
+--------------------+
        |
        v
+--------------------+
|  Evaluate +        |    <-- scripts/_extract_metrics.py
|  ConditionStep     |        gates on mAP@0.5 threshold
+--------------------+
        |
        v
+--------------------+
|  Model Registry    |    <-- scripts/register_model.py (or step in pipeline)
+--------------------+
        |
        v
+--------------------+
|  SageMaker Endpoint|    <-- scripts/deploy.py (real-time + data capture)
+--------------------+
        |
        v
+--------------------+
|  Model Monitor +   |    <-- scripts/monitor.py
|  CloudWatch alarms |        Drift alarm -> EventBridge -> Lambda -> restart pipeline
+--------------------+
"""),
        N("Everything between Preprocess and Register runs as a single "
          "SageMaker Pipelines DAG, fully in the cloud."),
        PageBreak(),
    ]

    # ===== 2. REPOSITORY LAYOUT ======================================
    story += [
        H1("2. Repository layout"),
        P("All files live in the dataset folder. The most important ones are:"),
        file_table([
            ["config/config.yaml",
             "Single source of truth -- region, bucket, role ARN, hyperparams."],
            [".env.example",
             "Environment variables consumed at runtime; copy to .env."],
            ["scripts/yolo_helpers.py",
             "Pure helpers: YOLO label parsing, bbox conversion."],
            ["scripts/aws_helpers.py",
             "Thin boto3 wrappers: S3, ECR URI, SageMaker client."],
            ["scripts/utils.py",
             "Config loader + logger + path helpers."],
            ["scripts/generate_manifest.py",
             "Step 1: YOLO labels -> Ground Truth JSONL manifest."],
            ["scripts/upload_to_s3.py",
             "Step 2: upload raw data + manifests to S3."],
            ["scripts/preprocess.py",
             "Step 3: runs INSIDE a SageMaker Processing job."],
            ["scripts/train.py",
             "Step 4: runs INSIDE a SageMaker Training container (YOLO)."],
            ["scripts/train_sagemaker.py",
             "One-off launcher for a stand-alone training job."],
            ["pipeline/sagemaker_pipeline.py",
             "End-to-end Pipelines DAG (cloud training orchestration)."],
            ["scripts/_extract_metrics.py",
             "Helper that pulls metrics.json out of model.tar.gz."],
            ["scripts/register_model.py",
             "Step 5: registers model package into Model Registry."],
            ["scripts/deploy.py",
             "Step 6: deploys the latest Approved package."],
            ["scripts/inference.py",
             "model_fn / input_fn / predict_fn / output_fn for the endpoint."],
            ["scripts/monitor.py",
             "Step 7: baseline + monitoring schedule + drift alarm."],
            ["pipeline/lambda_handler.py",
             "EventBridge-triggered Lambda that restarts the pipeline."],
            ["docker/Dockerfile",
             "CUDA + Ultralytics image used for training & inference."],
            ["infra/cloudformation.yaml",
             "S3 + KMS + ECR + IAM + retrain Lambda + schedule."],
            ["infra/iam_policy.json",
             "Tightened reference policy for the SageMaker role."],
            ["Makefile",
             "Convenience commands (make manifest / upload / docker-push / ...)."],
        ]),
        PageBreak(),
    ]

    # ===== 3. ONE-TIME SETUP =========================================
    story += [
        H1("3. One-time setup (AWS account)"),

        H2("3.1  Configure local AWS CLI"),
        Code("""
aws configure
# Provide AccessKey / SecretKey for a principal that can assume admin or
# SageMaker / IAM / S3 / ECR / Lambda permissions.
"""),

        H2("3.2  Edit the central config and env file"),
        P("Open <font face='Courier'>config/config.yaml</font> and fill in:"),
        Code("""
aws:
  region:     us-east-1
  account_id: 123456789012
  role_arn:   arn:aws:iam::123456789012:role/SageMakerExecutionRole
  s3:
    bucket: weld-defect-detection-<your-suffix>   # globally unique
"""),
        P("Then copy and edit the env file:"),
        Code("""
copy .env.example .env
notepad .env
"""),

        H2("3.3  Install local dependencies"),
        Code("""
python -m pip install -r requirements.txt
"""),

        H2("3.4  Deploy base infrastructure"),
        P("This single CloudFormation stack creates the S3 bucket (KMS encrypted), "
          "the ECR repository, the SageMaker execution role, the retrain Lambda "
          "and the weekly EventBridge schedule:"),
        Code("""
aws cloudformation deploy ^
  --stack-name weld-defect-base ^
  --template-file infra/cloudformation.yaml ^
  --capabilities CAPABILITY_NAMED_IAM ^
  --parameter-overrides BucketSuffix=mycompany123 ^
  --region us-east-1
"""),
        N("Note for PowerShell: replace the `^` line-continuations with backticks (`)."),
        PageBreak(),
    ]

    # ===== 4. BUILD THE CONTAINER ====================================
    story += [
        H1("4. Build & push the training/inference container"),
        P("The same Docker image runs YOLO training in SageMaker and serves "
          "predictions at the endpoint."),
        Code("""
# 1. Build locally
docker build -t weld-defect-yolo:latest -f docker/Dockerfile .

# 2. Authenticate to ECR
aws ecr get-login-password --region us-east-1 | `
  docker login --username AWS `
  --password-stdin <ACCT>.dkr.ecr.us-east-1.amazonaws.com

# 3. Tag and push
docker tag weld-defect-yolo:latest `
  <ACCT>.dkr.ecr.us-east-1.amazonaws.com/weld-defect-yolo:latest

docker push <ACCT>.dkr.ecr.us-east-1.amazonaws.com/weld-defect-yolo:latest
"""),
        N("Shortcut: `make docker-push` runs build + ecr login + push in one go."),
        PageBreak(),
    ]

    # ===== 5. DATA INGESTION =========================================
    story += [
        H1("5. Data ingestion"),
        H2("5.1  Generate manifests"),
        P("Convert every YOLO .txt label into a SageMaker augmented manifest line:"),
        Code("""
python -m scripts.generate_manifest --split all
# produces manifests/train.manifest  manifests/val.manifest  manifests/test.manifest
"""),
        H2("5.2  Upload everything to S3"),
        Code("""
python -m scripts.upload_to_s3
# creates the bucket if missing (encrypted + versioned) and uploads
# images, labels, manifests and data.yaml.
"""),
        PageBreak(),
    ]

    # ===== 6. CLOUD TRAINING (THE MAIN POINT) ========================
    story += [
        H1("6. Train in the cloud with SageMaker Pipelines"),
        P("This is the primary way to train the model. The pipeline definition "
          "lives in <font face='Courier'>pipeline/sagemaker_pipeline.py</font> "
          "and runs the full DAG: <b>Preprocess -> Train -> Evaluate -> "
          "ConditionStep -> RegisterModel</b>."),

        H2("6.1  Create or update the pipeline"),
        Code("""
python -m pipeline.sagemaker_pipeline upsert
# Output: 'Upserted pipeline: WeldDefectPipeline'
"""),

        H2("6.2  Start a fresh execution"),
        Code("""
python -m pipeline.sagemaker_pipeline start
# Output: 'Started execution: arn:aws:sagemaker:us-east-1:...:pipeline/...'
"""),

        H2("6.3  Watch progress"),
        P("Open the SageMaker Studio UI -> Pipelines -> WeldDefectPipeline, "
          "or use the CLI:"),
        Code("""
aws sagemaker list-pipeline-executions ^
  --pipeline-name WeldDefectPipeline --region us-east-1
"""),

        H2("6.4  How cloud training works"),
        P("- The pipeline launches a GPU instance (default ml.g4dn.xlarge) only "
          "for the duration of the training job.<br/>"
          "- The container runs <font face='Courier'>scripts/train.py</font>, "
          "which detects the SageMaker environment automatically.<br/>"
          "- After training, <font face='Courier'>metrics.json</font> is written "
          "into <font face='Courier'>SM_MODEL_DIR</font>; SageMaker packages it "
          "inside <font face='Courier'>model.tar.gz</font>.<br/>"
          "- The EvaluateMetrics step extracts it; the ConditionStep checks "
          "mAP@0.5 against <font face='Courier'>evaluation.metric_threshold_map50</font> "
          "from <font face='Courier'>config.yaml</font>.<br/>"
          "- If the gate passes, the model is registered to the Registry as "
          "<i>PendingManualApproval</i>."),
        PageBreak(),
    ]

    # ===== 7. APPROVE & DEPLOY =======================================
    story += [
        H1("7. Approve and deploy"),
        H2("7.1  Approve via SageMaker Studio"),
        P("In SageMaker Studio -> Model Registry -> WeldDefectModelGroup, "
          "select the new version and click <b>Approve</b>. "
          "Or via CLI:"),
        Code("""
aws sagemaker update-model-package ^
  --model-package-arn <ARN> ^
  --model-approval-status Approved ^
  --region us-east-1
"""),

        H2("7.2  Deploy the approved model"),
        Code("""
python -m scripts.deploy
# Creates / updates endpoint 'weld-defect-endpoint' with 30% data capture.
"""),

        H2("7.3  Invoke the endpoint"),
        Code("""
import boto3, json
rt = boto3.client('sagemaker-runtime', region_name='us-east-1')

with open('sample.jpg', 'rb') as f:
    body = f.read()

resp = rt.invoke_endpoint(
    EndpointName='weld-defect-endpoint',
    ContentType='application/x-image',
    Accept='application/json',
    Body=body,
)
print(json.loads(resp['Body'].read()))
"""),
        PageBreak(),
    ]

    # ===== 8. MONITORING =============================================
    story += [
        H1("8. Monitoring & continuous improvement"),
        P("After the endpoint has been serving traffic for a while:"),
        Code("""
python -m scripts.monitor ^
  --baseline-data-s3 s3://<bucket>/processed/baseline.csv
"""),
        P("This creates:"),
        N("- A baseline statistics + constraints file."),
        N("- A recurring DefaultModelMonitor schedule (hourly by default)."),
        N("- A CloudWatch alarm that fires on drift."),
        N("- The alarm can be wired to the retrain Lambda (already created by "
          "the CloudFormation stack) so the pipeline reruns automatically."),
        PageBreak(),
    ]

    # ===== 9. TROUBLESHOOTING ========================================
    story += [
        H1("9. Troubleshooting"),
        H2("9.1  AccessDenied during upload"),
        N("The IAM principal in your AWS CLI profile lacks s3:PutObject on the "
          "bucket. Either attach AmazonS3FullAccess temporarily or use "
          "infra/iam_policy.json as a starting point."),
        H2("9.2  'No GPU available' in training job"),
        N("Set training.instance_type in config.yaml to a GPU class "
          "(ml.g4dn.xlarge / ml.g5.xlarge). Verify your account has the quota."),
        H2("9.3  Pipeline fails at EvaluateMetrics"),
        N("Most often the training job did not write metrics.json. Check "
          "CloudWatch Logs for the training job; ensure ultralytics installed "
          "and validation ran. The training script logs the metrics it computes."),
        H2("9.4  Endpoint InService but predictions wrong"),
        N("Confirm deploy.py picked up the latest approved package: in the "
          "SageMaker console, Endpoint -> Endpoint configuration -> production "
          "variants -> ModelName -> Model URL should point to the new model.tar.gz."),
        PageBreak(),
    ]

    # ===== 10. CHEAT-SHEET ===========================================
    story += [
        H1("10. Command cheat-sheet"),
        Code("""
# Setup
copy .env.example .env
python -m pip install -r requirements.txt
aws cloudformation deploy --stack-name weld-defect-base ...

# Container
make docker-push

# Data
python -m scripts.generate_manifest --split all
python -m scripts.upload_to_s3

# Cloud training (PRIMARY)
python -m pipeline.sagemaker_pipeline upsert
python -m pipeline.sagemaker_pipeline start

# Deploy
python -m scripts.deploy

# Monitor
python -m scripts.monitor --baseline-data-s3 s3://.../baseline.csv

# One-off training (debug)
python -m scripts.train_sagemaker --epochs 5
"""),
        PageBreak(),
    ]

    # ===== 11. WINDOWS .BAT LAUNCHERS ================================
    story += [
        H1("11. Windows .bat launchers"),
        P("Every long-running step has a matching .bat file under "
          "<font face='Courier'>bat\\</font>. Each file activates the venv if "
          "present, loads <font face='Courier'>.env</font>, dispatches to the "
          "Python module, and pauses so you can read the output. All long "
          "operations show a <b>progress bar</b> (tqdm)."),
        H2("Main launcher (double-click)"),
        Code("""
start.bat        Interactive menu -- pick any step from 1 to 12.
"""),
        H2("Individual .bat files"),
        file_table([
            ["bat\\01_setup.bat",             "pip install -r requirements.txt"],
            ["bat\\02_generate_manifest.bat", "YOLO labels -> Ground Truth manifests"],
            ["bat\\03_upload_to_s3.bat",      "Upload dataset + manifests to S3"],
            ["bat\\04_docker_push.bat",       "Build + push container to ECR (PRODUCTION)"],
            ["bat\\05_pipeline_upsert.bat",   "Create / update the SageMaker Pipeline"],
            ["bat\\06_pipeline_start.bat",    "Start cloud pipeline (training in SageMaker)"],
            ["bat\\07_train_sagemaker.bat",   "Stand-alone training job (PRODUCTION mode)"],
            ["bat\\08_deploy.bat",            "Deploy approved model to endpoint (PRODUCTION)"],
            ["bat\\09_monitor.bat",           "Enable Model Monitor + CloudWatch alarm"],
            ["bat\\10_pdf.bat",               "Regenerate this PDF"],
            ["bat\\11_cfn_deploy.bat",        "Deploy base CloudFormation stack"],
            ["bat\\12_train_via_processing.bat", "FREE-TIER: train via Processing job"],
            ["bat\\_common.bat",              "Shared header (do not run directly)"],
        ]),
        Gap(),
        H2("Progress bars"),
        P("- Local loops (manifests, uploads, preprocessing) show a "
          "determinate bar with ETA and rate.<br/>"
          "- Async AWS jobs (training, pipeline executions, endpoint "
          "creation) show an indeterminate bar with elapsed time and the "
          "current AWS status (e.g. <i>InProgress</i>, "
          "<i>Completed</i>, <i>InService</i>).<br/>"
          "- Polling intervals: training 20s, pipeline 30s, endpoint 20s."),
        PageBreak(),
    ]

    # ===== 12. FREE-TIER MODE (NO QUOTAS, NO DOCKER) =================
    story += [
        H1("12. Free-tier mode (fresh AWS account)"),
        P("On a brand-new AWS account the SageMaker training-job quotas default "
          "to <b>0</b> for every instance type, and Docker may not be "
          "available locally. This project includes two helper scripts that "
          "let you train and deploy end-to-end <b>without</b> requesting any "
          "quota and <b>without</b> building a container image."),

        H2("12.1  Why two operating modes exist"),
        Code("""
Mode         Train compute                  Endpoint compute   Hourly cost
-----------  -----------------------------  -----------------  -----------
FREE-TIER    ml.t3.xlarge Processing (CPU)  ml.t2.medium (CPU) ~$0.06 idle
PRODUCTION   ml.g4dn.xlarge Training (GPU)  ml.g4dn.xlarge GPU ~$0.74/hr
"""),
        P("Both modes share the same training script "
          "(<font face='Courier'>scripts/train.py</font>), the same inference "
          "handler (<font face='Courier'>scripts/inference.py</font>), the "
          "same config file, the same CloudFormation stack, and the same "
          "Model Registry. Only the two outer launcher scripts differ."),

        H2("12.2  Train via a Processing job"),
        P("<font face='Courier'>scripts/train_via_processing.py</font> submits "
          "the same <font face='Courier'>train.py</font> as a SageMaker "
          "<b>Processing</b> job (the processing quota for "
          "<font face='Courier'>ml.t3.xlarge</font> defaults to 2, even on a "
          "fresh account). It generates an absolute-path "
          "<font face='Courier'>data.yaml</font>, mounts the raw dataset from "
          "S3, runs the YOLO trainer, and writes "
          "<font face='Courier'>best.pt</font> + "
          "<font face='Courier'>metrics.json</font> back to S3."),
        Code("""
# 1-epoch smoke test (~14 min, ~$0.05)
python -m scripts.train_via_processing --epochs 1 --no-wait

# Full 30-epoch run (~3-4 h, ~$0.60-$0.80)
python -m scripts.train_via_processing --no-wait

# Outputs:
#   s3://<bucket>/outputs/processing-trained/<job-name>/best.pt
#   s3://<bucket>/outputs/processing-metrics/<job-name>/metrics.json
"""),

        H2("12.3  Deploy without Docker, without a repack job"),
        P("<font face='Courier'>scripts/deploy_from_pt.py</font> pre-packages "
          "<font face='Courier'>best.pt</font> + "
          "<font face='Courier'>code/inference.py</font> + "
          "<font face='Courier'>code/requirements.txt</font> into a "
          "<font face='Courier'>model.tar.gz</font> on local disk, uploads it "
          "to S3, then references the official AWS PyTorch DLC inference image "
          "directly. This avoids the SageMaker SDK's automatic repack step "
          "(which would spawn a training job and hit the zero quota)."),
        Code("""
# Deploy a specific training-via-processing run:
python -m scripts.deploy_from_pt --job-name weld-train-proc-<id>

# Or pin to an exact .pt file:
python -m scripts.deploy_from_pt --pt-s3 s3://<bucket>/.../best.pt

# Override endpoint instance type / name:
python -m scripts.deploy_from_pt --job-name weld-... ^
    --endpoint-name weld-defect-test --instance-type ml.t2.large
"""),

        H2("12.4  Known free-tier gotchas (already fixed in the repo)"),
        N("1) <b>numpy &lt; 2 pin</b> -- PyTorch 2.3.0 in the DLC was built "
          "against numpy 1.x. Without an explicit cap, pip resolves "
          "ultralytics transitive deps to numpy 2.x and "
          "<font face='Courier'>torch.from_numpy()</font> crashes with "
          "\"Numpy is not available\". Pinned as the first line of both "
          "<font face='Courier'>scripts/requirements.txt</font> and "
          "<font face='Courier'>scripts/requirements-inference.txt</font>."),
        N("2) <b>KMS Decrypt on the bucket key</b> -- the SageMaker execution "
          "role needs <font face='Courier'>kms:Decrypt</font> + "
          "<font face='Courier'>GenerateDataKey</font> on the bucket's KMS "
          "key, otherwise processing jobs fail with AccessDenied (403) when "
          "downloading inputs. Already in the role's inline "
          "<font face='Courier'>BucketKmsAccess</font> policy in "
          "<font face='Courier'>infra/cloudformation.yaml</font>."),
        N("3) <b>Region pinning</b> -- every boto3 session is pinned to "
          "<font face='Courier'>config[\"aws\"][\"region\"]</font> because "
          "the user's CLI default may be different from the configured "
          "region (e.g. ap-south-1 vs us-east-1)."),
        N("4) <b>data.yaml absolute paths</b> -- the raw "
          "<font face='Courier'>data.yaml</font> uses relative paths like "
          "<font face='Courier'>../train/images</font>; "
          "<font face='Courier'>train_via_processing.py</font> auto-generates "
          "a container-side data.yaml with absolute paths under "
          "<font face='Courier'>/opt/ml/processing/input/data</font>."),
        PageBreak(),
    ]

    # ===== 13. PRODUCTION UPGRADE CHECKLIST ==========================
    story += [
        H1("13. PRODUCTION upgrade checklist"),
        P("When the customer / production AWS account is ready, switch from "
          "the free-tier profile to the GPU production profile <b>without "
          "touching any code</b>:"),

        H2("13.1  Request service-quota increases"),
        Code("""
# GPU training (recommended)
aws service-quotas request-service-quota-increase ^
  --service-code sagemaker --quota-code L-3F53BF0F ^
  --desired-value 1 --region us-east-1

# CPU training fallback (optional)
aws service-quotas request-service-quota-increase ^
  --service-code sagemaker --quota-code L-611FA074 ^
  --desired-value 1 --region us-east-1

# Track the request:
aws service-quotas get-requested-service-quota-change ^
  --request-id <id-returned-above> --region us-east-1
"""),
        N("Typically 24-48 h on a first-time account. Wait until status flips "
          "from CASE_OPENED to APPROVED."),

        H2("13.2  Edit config/config.yaml"),
        P("Every cost knob has a <font face='Courier'># PRODUCTION:</font> "
          "comment next to it. Swap them in:"),
        Table(
            [["Setting", "Free-tier", "PRODUCTION"],
             ["sagemaker.framework.accelerator",      "cpu",          "gpu"],
             ["sagemaker.processing.instance_type",   "ml.t3.medium", "ml.m5.xlarge"],
             ["sagemaker.training.instance_type",     "ml.m5.large",  "ml.g4dn.xlarge"],
             ["sagemaker.endpoint.instance_type",     "ml.t2.medium", "ml.g4dn.xlarge"],
             ["sagemaker.endpoint.autoscaling.enabled","false",       "true"],
             ["model.device",                         "cpu",          "0"],
             ["model.batch",                          "8",            "16"],
             ["model.workers",                        "2",            "4"],
             ["model.epochs",                         "30",           "100"],
             ["model.arch",                           "yolov8n.pt",   "yolov8s.pt / yolov8m.pt"]],
            colWidths=[7 * cm, 4 * cm, 5.5 * cm],
            hAlign="LEFT",
            style=TableStyle([
                ("BACKGROUND",     (0, 0), (-1, 0), BRAND),
                ("TEXTCOLOR",      (0, 0), (-1, 0), white),
                ("FONTNAME",       (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE",       (0, 0), (-1, -1), 9),
                ("VALIGN",         (0, 0), (-1, -1), "TOP"),
                ("GRID",           (0, 0), (-1, -1), 0.25, HexColor("#B0B0B0")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [white, HexColor("#F7F9FC")]),
                ("LEFTPADDING",    (0, 0), (-1, -1), 5),
                ("RIGHTPADDING",   (0, 0), (-1, -1), 5),
                ("TOPPADDING",     (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING",  (0, 0), (-1, -1), 3),
            ]),
        ),
        Gap(8),

        H2("13.3  Build & push the Docker image"),
        P("The free-tier path uses the pre-built PyTorch DLC and needs no "
          "Docker, but the full SageMaker Pipeline and the "
          "<font face='Courier'>register_model</font> / "
          "<font face='Courier'>deploy</font> flow expect a custom image:"),
        Code("""
bat\\04_docker_push.bat
"""),

        H2("13.4  Switch to the standard end-to-end pipeline"),
        Code("""
bat\\05_pipeline_upsert.bat      # python -m pipeline.sagemaker_pipeline upsert
bat\\06_pipeline_start.bat       # python -m pipeline.sagemaker_pipeline start

# After ConditionStep passes the model is registered as PendingManualApproval.
# Approve in SageMaker Studio, then:
bat\\08_deploy.bat               # python -m scripts.deploy
bat\\09_monitor.bat              # python -m scripts.monitor
"""),
        N("After this, the free-tier helper scripts "
          "(<font face='Courier'>train_via_processing.py</font>, "
          "<font face='Courier'>deploy_from_pt.py</font>) become optional - "
          "they remain in the repo for emergencies and for re-onboarding on "
          "a fresh account."),

        H2("13.5  Tighten IAM"),
        P("Replace <font face='Courier'>AmazonSageMakerFullAccess</font> on "
          "the execution role with the scoped policy in "
          "<font face='Courier'>infra/iam_policy.json</font>."),
    ]

    return story


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------
def _on_page(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(GRAY)
    canvas.drawString(2 * cm, 1.2 * cm, "Weld Defect Detection - Setup Guide")
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
    canvas.restoreState()


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "SETUP_GUIDE.pdf"

    doc = SimpleDocTemplate(
        str(out_file), pagesize=A4,
        leftMargin=2 * cm, rightMargin=2 * cm,
        topMargin=2 * cm, bottomMargin=2 * cm,
        title="Weld Defect Detection - Setup Guide",
        author="MLOps Team",
    )
    doc.build(build_story(), onFirstPage=_on_page, onLaterPages=_on_page)
    print(f"PDF written: {out_file}")


if __name__ == "__main__":
    main()
