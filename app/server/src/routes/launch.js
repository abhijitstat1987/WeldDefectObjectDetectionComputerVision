// UI-launched SageMaker training + endpoint deploy.
//
//   POST /api/launch              { models:[{key}], hyperparameters, augmentation, epochs, useSpot }
//                                 → enqueues one TrainingJob per model and starts the queue worker.
//   GET  /api/launch/queue        → current queue + in-flight job
//   POST /api/launch/stop/:name   → StopTrainingJob
//   POST /api/launch/deploy       { modelDataS3, modelKey, endpointName? }
//                                 → CreateModel + CreateEndpointConfig + UpdateEndpoint
//
// Notes
// -----
// * We re-implement the bits of the SageMaker Python SDK we need (DLC URI,
//   HP json-encoding, channel definitions) in JS so the EC2 server can launch
//   jobs without shelling out to Python.
// * Sequential dispatch only (account quota for ml.g4dn.xlarge = 1). The
//   queue worker waits for the previous job to leave InProgress before
//   submitting the next.

import { Router } from "express";
import {
  CreateTrainingJobCommand,
  StopTrainingJobCommand,
  ListTrainingJobsCommand,
  CreateModelCommand,
  CreateEndpointConfigCommand,
  CreateEndpointCommand,
  UpdateEndpointCommand,
  DescribeEndpointCommand,
  DeleteModelCommand,
  DeleteEndpointConfigCommand,
} from "@aws-sdk/client-sagemaker";
import { GetObjectCommand } from "@aws-sdk/client-s3";

import { smClient, s3Client } from "../aws.js";
import { config } from "../config.js";
import { repackModelTarGz } from "../lib/repack.js";

const router = Router();

// ---------------------------------------------------------------------------
// DLC images for SageMaker PyTorch DLCs (account 763104351884 in most regions).
// PyTorch 2.3.0 / py311 — matches config.yaml's framework version.
// ---------------------------------------------------------------------------
const DLC_ACCOUNT = "763104351884";
function trainingImageUri(region) {
  return `${DLC_ACCOUNT}.dkr.ecr.${region}.amazonaws.com/pytorch-training:2.3.0-gpu-py311-cu121-ubuntu20.04-sagemaker`;
}
function inferenceImageUri(region) {
  return `${DLC_ACCOUNT}.dkr.ecr.${region}.amazonaws.com/pytorch-inference:2.3.0-cpu-py311-ubuntu20.04-sagemaker`;
}

const MODEL_REGISTRY = {
  yolov8n:       { adapter: "yolo",        arch: "yolov8n.pt"            },
  yolov8s:       { adapter: "yolo",        arch: "yolov8s.pt"            },
  yolov8m:       { adapter: "yolo",        arch: "yolov8m.pt"            },
  fasterrcnn_r50:{ adapter: "torchvision", arch: "fasterrcnn_resnet50_fpn" },
  retinanet_r50: { adapter: "torchvision", arch: "retinanet_resnet50_fpn"  },
};

// JSON-encode each HP value (SageMaker Python SDK does the same).
function encodeHp(obj) {
  const out = {};
  for (const [k, v] of Object.entries(obj || {})) {
    if (v === undefined || v === null) continue;
    out[k] = JSON.stringify(v);
  }
  return out;
}

async function resolveSourceDirKey() {
  if (config.sourceDirS3Key) return config.sourceDirS3Key;
  // Fallback: read from sources/latest.txt
  try {
    const r = await s3Client.send(new GetObjectCommand({
      Bucket: config.bucket, Key: "sources/latest.txt",
    }));
    const chunks = [];
    for await (const c of r.Body) chunks.push(c);
    return Buffer.concat(chunks).toString("utf8").trim();
  } catch {
    throw new Error("No sourcedir key available. Set SOURCE_DIR_S3_KEY env or run deploy_app.py to upload sources/latest.txt.");
  }
}

function buildHyperparameters({ modelKey, body, sourceDirS3Uri, jobName }) {
  const reg = MODEL_REGISTRY[modelKey];
  if (!reg) throw new Error(`Unknown model key: ${modelKey}`);
  const hp = body.hyperparameters || {};
  const aug = body.augmentation || {};
  const merged = {
    "model-name":    modelKey,
    arch:            reg.arch,
    epochs:          Number(body.epochs ?? hp.epochs ?? 30),
    imgsz:           Number(hp.imgsz   ?? 640),
    batch:           Number(hp.batch   ?? 8),
    workers:         Number(hp.workers ?? 4),
    optimizer:       String(hp.optimizer ?? "AdamW"),
    lr0:             Number(hp.lr0     ?? 0.001),
    momentum:        Number(hp.momentum ?? 0.937),
    "weight-decay":  Number(hp.weight_decay ?? 0.0005),
    "warmup-epochs": Number(hp.warmup_epochs ?? 3),
    patience:        Number(hp.patience ?? 10),
    device:          "0",
    // Augmentation (forwarded to YOLOv8 adapter; ignored by torchvision)
    "hsv-h":     Number(aug.hsv_h     ?? 0.015),
    "hsv-s":     Number(aug.hsv_s     ?? 0.7),
    "hsv-v":     Number(aug.hsv_v     ?? 0.4),
    degrees:     Number(aug.degrees   ?? 0.0),
    translate:   Number(aug.translate ?? 0.1),
    scale:       Number(aug.scale     ?? 0.5),
    shear:       Number(aug.shear     ?? 0.0),
    fliplr:      Number(aug.fliplr    ?? 0.5),
    flipud:      Number(aug.flipud    ?? 0.0),
    mosaic:      Number(aug.mosaic    ?? 1.0),
    mixup:       Number(aug.mixup     ?? 0.0),
    // SageMaker-managed HPs (auto-set by Python SDK; we set them manually)
    sagemaker_submit_directory:     sourceDirS3Uri,
    sagemaker_program:              "train.py",
    sagemaker_container_log_level:  20,
    sagemaker_region:               config.region,
    sagemaker_job_name:             jobName,
  };
  return encodeHp(merged);
}

function buildTrainingChannels() {
  const bucket = config.bucket;
  const rawPrefix = (config.prefixes.raw || "raw/").replace(/\/$/, "") + "/";
  return [
    {
      ChannelName: "training",
      DataSource: {
        S3DataSource: {
          S3DataType: "S3Prefix",
          S3Uri: `s3://${bucket}/${rawPrefix}`,
          S3DataDistributionType: "FullyReplicated",
        },
      },
      InputMode: "File",
    },
    {
      ChannelName: "config",
      DataSource: {
        S3DataSource: {
          S3DataType: "S3Prefix",
          S3Uri: `s3://${bucket}/${rawPrefix}data.yaml`,
          S3DataDistributionType: "FullyReplicated",
        },
      },
      InputMode: "File",
    },
  ];
}

async function submitTrainingJob({ modelKey, body, sourceDirKey }) {
  const ts = Math.floor(Date.now() / 1000);
  const jobName = `weld-scr-${modelKey.replace(/_/g, "-")}-${ts}`;
  const sourceDirS3Uri = `s3://${config.bucket}/${sourceDirKey}`;
  const outputPath = `s3://${config.bucket}/${(config.prefixes.outputs || "outputs/").replace(/\/$/, "")}/screen/${modelKey}`;

  const useSpot     = body.useSpot !== false;
  const instance    = body.instanceType || "ml.g4dn.xlarge";
  const volumeSize  = Number(body.volumeSizeGb || 50);
  const maxRunSec   = Number(body.maxRunSec || 7200);

  const params = {
    TrainingJobName: jobName,
    AlgorithmSpecification: {
      TrainingImage:      trainingImageUri(config.region),
      TrainingInputMode:  "File",
      EnableSageMakerMetricsTimeSeries: true,
    },
    RoleArn: config.sagemakerRoleArn,
    HyperParameters: buildHyperparameters({
      modelKey, body, sourceDirS3Uri, jobName,
    }),
    InputDataConfig: buildTrainingChannels(),
    OutputDataConfig: {
      S3OutputPath: outputPath,
      ...(config.kmsKeyArn ? { KmsKeyId: config.kmsKeyArn } : {}),
    },
    ResourceConfig: {
      InstanceType:    instance,
      InstanceCount:   1,
      VolumeSizeInGB:  volumeSize,
    },
    StoppingCondition: {
      MaxRuntimeInSeconds: maxRunSec,
      ...(useSpot ? { MaxWaitTimeInSeconds: maxRunSec } : {}),
    },
    EnableManagedSpotTraining: useSpot,
    Tags: [
      { Key: "Project",  Value: "weld-defect-detection" },
      { Key: "ModelKey", Value: modelKey },
      { Key: "Source",   Value: "ops-ui" },
    ],
    Environment: { PYTHONUNBUFFERED: "1" },
  };
  await smClient.send(new CreateTrainingJobCommand(params));
  return { jobName, outputPath, useSpot, instance };
}

// ---------------------------------------------------------------------------
// In-memory queue (sequential, GPU quota = 1)
// ---------------------------------------------------------------------------
const queue = [];          // [{ modelKey, body, status, jobName?, error?, queuedAt }]
let worker  = null;
let lastTick = null;

async function countInFlight() {
  const r = await smClient.send(new ListTrainingJobsCommand({
    StatusEquals: "InProgress",
    NameContains: "weld-",
    MaxResults: 50,
  }));
  return (r.TrainingJobSummaries || []).length;
}

async function tick() {
  lastTick = Date.now();
  // 1) Process pending: submit when no in-flight job
  const next = queue.find(q => q.status === "pending");
  if (!next) return;
  try {
    const inflight = await countInFlight();
    if (inflight > 0) {
      next.status = "waiting";
      return;
    }
    const sourceDirKey = await resolveSourceDirKey();
    const r = await submitTrainingJob({
      modelKey: next.modelKey, body: next.body, sourceDirKey,
    });
    next.status   = "submitted";
    next.jobName  = r.jobName;
    next.outputPath = r.outputPath;
    next.useSpot  = r.useSpot;
    next.instance = r.instance;
    next.submittedAt = Date.now();
  } catch (e) {
    next.status = "failed";
    next.error  = e.message;
  }
}

function startWorker() {
  if (worker) return;
  worker = setInterval(() => { tick().catch(() => {}); }, 20_000);
  // Kick once immediately
  tick().catch(() => {});
}
function stopWorker() { if (worker) { clearInterval(worker); worker = null; } }

// ---------------------------------------------------------------------------
// Routes
// ---------------------------------------------------------------------------
router.post("/", async (req, res) => {
  const body = req.body || {};
  const models = Array.isArray(body.models) ? body.models : [];
  if (!models.length) return res.status(400).json({ error: "models[] required" });
  if (!config.sagemakerRoleArn) {
    return res.status(500).json({ error: "SAGEMAKER_ROLE_ARN not configured on the server" });
  }
  const enqueued = [];
  for (const m of models) {
    const key = (m && m.key) || m;
    if (!MODEL_REGISTRY[key]) {
      return res.status(400).json({ error: `Unknown model key: ${key}`, allowed: Object.keys(MODEL_REGISTRY) });
    }
    const item = { modelKey: key, body, status: "pending", queuedAt: Date.now() };
    queue.push(item);
    enqueued.push({ modelKey: key });
  }
  startWorker();
  res.json({ enqueued, queueSize: queue.filter(q => q.status === "pending" || q.status === "waiting" || q.status === "submitted").length });
});

router.get("/queue", (_req, res) => {
  res.json({
    queue: queue.slice(-50).map(q => ({
      modelKey: q.modelKey, status: q.status, jobName: q.jobName || null,
      queuedAt: q.queuedAt, submittedAt: q.submittedAt || null,
      error: q.error || null, useSpot: q.useSpot, instance: q.instance,
      epochs: q.body?.epochs, hyperparameters: q.body?.hyperparameters,
    })),
    lastTick,
    workerRunning: !!worker,
  });
});

router.post("/stop/:name", async (req, res) => {
  try {
    await smClient.send(new StopTrainingJobCommand({ TrainingJobName: req.params.name }));
    res.json({ stopped: req.params.name });
  } catch (err) {
    res.status(500).json({ error: err.name, message: err.message });
  }
});

router.post("/queue/clear", (_req, res) => {
  const removed = queue.filter(q => q.status === "pending").length;
  for (let i = queue.length - 1; i >= 0; i--) {
    if (queue[i].status === "pending") queue.splice(i, 1);
  }
  res.json({ removed });
});

// ---------------------------------------------------------------------------
// Deploy from S3 artifact → update / create the serverless endpoint
// ---------------------------------------------------------------------------
router.post("/deploy", async (req, res) => {
  const { modelDataS3, modelKey, endpointName, memoryMb, maxConcurrency } = req.body || {};
  if (!modelDataS3 || !modelKey) {
    return res.status(400).json({ error: "modelDataS3 and modelKey are required" });
  }
  if (!MODEL_REGISTRY[modelKey]) {
    return res.status(400).json({ error: `Unknown model key: ${modelKey}` });
  }
  if (!config.sagemakerRoleArn) {
    return res.status(500).json({ error: "SAGEMAKER_ROLE_ARN not configured" });
  }
  const epName = endpointName || config.endpointName;
  const ts     = Math.floor(Date.now() / 1000);
  const modelName  = `weld-${modelKey.replace(/_/g, "-")}-${ts}`;
  const configName = `${modelName}-cfg`;

  // Recover the originating training-job name from the S3 path so the
  // deployed Model can be tagged with it.  Path convention:
  //   s3://<bucket>/<prefix>/<kind>/<modelKey>/<jobName>/output/model.tar.gz
  let trainingJobName = null;
  {
    const m = /\/([^/]+)\/output\/[^/]+$/.exec(modelDataS3);
    if (m) trainingJobName = m[1];
  }
  let sourceDirKey;
  try { sourceDirKey = await resolveSourceDirKey(); }
  catch (e) { return res.status(500).json({ error: e.message }); }
  const sourceDirS3Uri = `s3://${config.bucket}/${sourceDirKey}`;

  try {
    // 0) REPACK: training-job model.tar.gz contains best.pt + last.pt + lots
    //    of YOLO artefacts. The pytorch-inference DLC's default handler
    //    refuses >1 .pt file. Build a clean artifact with just `best.pt` plus
    //    `code/inference.py` + `code/requirements.txt` so our custom handler
    //    is auto-loaded.
    let repackedS3;
    try {
      const r = await repackModelTarGz(modelDataS3, { modelKey });
      repackedS3 = r.s3Uri;
    } catch (e) {
      return res.status(500).json({
        error: "RepackFailed",
        message: `Could not repack ${modelDataS3}: ${e.message}`,
      });
    }

    // 1) CreateModel
    await smClient.send(new CreateModelCommand({
      ModelName: modelName,
      ExecutionRoleArn: config.sagemakerRoleArn,
      PrimaryContainer: {
        Image: inferenceImageUri(config.region),
        ModelDataUrl: repackedS3,
        Environment: {
          SAGEMAKER_PROGRAM:           "inference.py",
          // The pytorch-inference DLC does NOT fetch S3 sourcedirs at boot.
          // Our code/ lives INSIDE the repacked model.tar.gz, so point at
          // the local extraction path.
          SAGEMAKER_SUBMIT_DIRECTORY:  "/opt/ml/model/code",
          SAGEMAKER_REGION:            config.region,
          SAGEMAKER_CONTAINER_LOG_LEVEL: "20",
          MODEL_KEY:                   modelKey,
          PYTHONUNBUFFERED:            "1",
        },
      },
      Tags: [
        { Key: "Project",  Value: "weld-defect-detection" },
        { Key: "ModelKey", Value: modelKey },
        { Key: "Source",   Value: "ops-ui" },
        ...(trainingJobName ? [{ Key: "TrainingJobName", Value: trainingJobName }] : []),
      ],
    }));

    // 2) CreateEndpointConfig (serverless)
    await smClient.send(new CreateEndpointConfigCommand({
      EndpointConfigName: configName,
      ProductionVariants: [{
        VariantName: "AllTraffic",
        ModelName:   modelName,
        ServerlessConfig: {
          MemorySizeInMB: Number(memoryMb        || config.serverless.memoryMb),
          MaxConcurrency: Number(maxConcurrency  || config.serverless.maxConcurrency),
        },
      }],
    }));

    // 3) UpdateEndpoint if it exists, else CreateEndpoint
    let exists = false;
    try {
      await smClient.send(new DescribeEndpointCommand({ EndpointName: epName }));
      exists = true;
    } catch { /* not found */ }
    if (exists) {
      await smClient.send(new UpdateEndpointCommand({
        EndpointName: epName, EndpointConfigName: configName,
      }));
    } else {
      await smClient.send(new CreateEndpointCommand({
        EndpointName: epName, EndpointConfigName: configName,
      }));
    }
    res.json({
      endpointName: epName, modelName, configName, modelKey,
      trainingJobName,
      action: exists ? "update" : "create",
    });
  } catch (err) {
    res.status(500).json({ error: err.name, message: err.message });
  }
});

export default router;
