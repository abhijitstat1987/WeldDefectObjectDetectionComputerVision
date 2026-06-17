// Deploy-from-UI: POST /api/deploy  { jobName, enableCapture }
//
// Looks up the training (or processing) job's model artifact, repacks
// model.tar.gz with our inference handler, and updates the serverless
// endpoint — all in-process using the AWS SDK v3.  No Python spawn, no
// dependency on the `scripts/` package being on the EC2 host.
//
// Streams human-readable log lines into an in-memory ring so the UI can
// poll the deploy's progress.
//
// GET /api/deploy/jobs            -> list recent deploys
// GET /api/deploy/jobs/:id        -> status + recent log lines

import { Router } from "express";
import crypto from "node:crypto";
import {
  DescribeTrainingJobCommand,
  DescribeProcessingJobCommand,
  CreateModelCommand,
  CreateEndpointConfigCommand,
  CreateEndpointCommand,
  UpdateEndpointCommand,
  DescribeEndpointCommand,
} from "@aws-sdk/client-sagemaker";

import { smClient } from "../aws.js";
import { config } from "../config.js";
import { repackModelTarGz } from "../lib/repack.js";

const router = Router();

// id -> { id, jobName, enableCapture, status, startedAt, endedAt, exitCode, log: [] }
const deploys = new Map();
const MAX_LOG_LINES = 500;

// PyTorch DLC inference image (matches launch.js)
const DLC_ACCOUNT = "763104351884";
function inferenceImageUri(region) {
  return `${DLC_ACCOUNT}.dkr.ecr.${region}.amazonaws.com/pytorch-inference:2.3.0-cpu-py311-ubuntu20.04-sagemaker`;
}

function pushLog(rec, line) {
  rec.log.push({ t: Date.now(), line });
  if (rec.log.length > MAX_LOG_LINES) rec.log.splice(0, rec.log.length - MAX_LOG_LINES);
}

function isTrainingJobName(n) {
  return /^weld-(scr|tune|fin)-/.test(n);
}

// HyperParameter values come back JSON-encoded (SageMaker SDK convention)
function parseHp(v) {
  if (v == null) return null;
  try { return JSON.parse(v); } catch { return String(v); }
}

async function lookupArtifact(jobName) {
  if (isTrainingJobName(jobName)) {
    const det = await smClient.send(new DescribeTrainingJobCommand({ TrainingJobName: jobName }));
    if (det.TrainingJobStatus !== "Completed") {
      throw new Error(`Training job ${jobName} status is ${det.TrainingJobStatus} (need Completed)`);
    }
    const modelDataS3 = det.ModelArtifacts?.S3ModelArtifacts;
    if (!modelDataS3) throw new Error(`Training job ${jobName} has no ModelArtifacts.S3ModelArtifacts`);
    let modelKey = parseHp(det.HyperParameters?.["model-name"]);
    if (!modelKey) {
      // Fallback: derive from job name (e.g. weld-scr-yolov8s-1781536952 -> yolov8s)
      const m = /^weld-(?:scr|tune|fin)-(.+)-\d+$/.exec(jobName);
      if (m) modelKey = m[1];
    }
    if (!modelKey) modelKey = "yolov8s";
    return { modelDataS3, modelKey };
  }
  // Legacy SageMaker Processing job (train_via_processing.py)
  const det = await smClient.send(new DescribeProcessingJobCommand({ ProcessingJobName: jobName }));
  if (det.ProcessingJobStatus !== "Completed") {
    throw new Error(`Processing job ${jobName} status is ${det.ProcessingJobStatus} (need Completed)`);
  }
  // Convention: outputs/processing-trained/<job>/model.tar.gz
  const prefix = (config.prefixes.outputs || "outputs/");
  const modelDataS3 = `s3://${config.bucket}/${prefix}processing-trained/${jobName}/model.tar.gz`;
  return { modelDataS3, modelKey: "yolov8s" };
}

async function runDeploy(rec) {
  try {
    pushLog(rec, `Looking up job ${rec.jobName} …`);
    const { modelDataS3, modelKey } = await lookupArtifact(rec.jobName);
    pushLog(rec, `  model artifact: ${modelDataS3}`);
    pushLog(rec, `  modelKey:       ${modelKey}`);

    pushLog(rec, `Repacking model.tar.gz (best.pt + code/inference.py) …`);
    const { s3Uri: repackedS3, sizeBytes } = await repackModelTarGz(modelDataS3, { modelKey });
    pushLog(rec, `  -> ${repackedS3}  (${Math.round(sizeBytes / 1024 / 1024)} MB)`);

    const ts         = Math.floor(Date.now() / 1000);
    const modelName  = `weld-${modelKey.replace(/_/g, "-")}-${ts}`;
    const configName = `${modelName}-cfg`;
    const epName     = config.endpointName;

    pushLog(rec, `CreateModel ${modelName}`);
    await smClient.send(new CreateModelCommand({
      ModelName: modelName,
      ExecutionRoleArn: config.sagemakerRoleArn,
      PrimaryContainer: {
        Image: inferenceImageUri(config.region),
        ModelDataUrl: repackedS3,
        Environment: {
          SAGEMAKER_PROGRAM:             "inference.py",
          SAGEMAKER_SUBMIT_DIRECTORY:    "/opt/ml/model/code",
          SAGEMAKER_REGION:              config.region,
          SAGEMAKER_CONTAINER_LOG_LEVEL: "20",
          MODEL_KEY:                     modelKey,
          PYTHONUNBUFFERED:              "1",
        },
      },
      Tags: [
        { Key: "Project",         Value: "weld-defect-detection" },
        { Key: "ModelKey",        Value: modelKey },
        { Key: "Source",          Value: "ops-ui" },
        { Key: "TrainingJobName", Value: rec.jobName },
      ],
    }));

    const epConfig = {
      EndpointConfigName: configName,
      ProductionVariants: [{
        VariantName: "AllTraffic",
        ModelName:   modelName,
        ServerlessConfig: {
          MemorySizeInMB: config.serverless.memoryMb,
          MaxConcurrency: config.serverless.maxConcurrency,
        },
      }],
    };
    if (rec.enableCapture) {
      // SageMaker serverless endpoints DO NOT support DataCaptureConfig (the
      // API returns ValidationException). Our endpoint is serverless, so log
      // a clear warning and skip the capture block rather than fail the deploy.
      pushLog(rec, `WARNING: data capture requested but serverless endpoints do not support DataCaptureConfig — skipping.`);
      pushLog(rec, `         (use a real-time endpoint, or rely on /api/predict request/response logging for drift.)`);
    }
    pushLog(rec, `CreateEndpointConfig ${configName}  (serverless ${config.serverless.memoryMb} MB, max-conc ${config.serverless.maxConcurrency})`);
    await smClient.send(new CreateEndpointConfigCommand(epConfig));

    let exists = false;
    try {
      await smClient.send(new DescribeEndpointCommand({ EndpointName: epName }));
      exists = true;
    } catch { /* not found */ }
    if (exists) {
      pushLog(rec, `UpdateEndpoint ${epName}  (endpoint stays in service)`);
      await smClient.send(new UpdateEndpointCommand({
        EndpointName: epName, EndpointConfigName: configName,
      }));
    } else {
      pushLog(rec, `CreateEndpoint ${epName}`);
      await smClient.send(new CreateEndpointCommand({
        EndpointName: epName, EndpointConfigName: configName,
      }));
    }
    pushLog(rec, `Endpoint ${exists ? "update" : "create"} requested. Console:`);
    pushLog(rec, `  https://${config.region}.console.aws.amazon.com/sagemaker/home?region=${config.region}#/endpoints/${epName}`);
    rec.status   = "SUCCEEDED";
    rec.exitCode = 0;
    rec.endedAt  = Date.now();
  } catch (e) {
    pushLog(rec, `ERROR: ${e.name || "Error"}: ${e.message}`);
    rec.status   = "FAILED";
    rec.exitCode = -1;
    rec.endedAt  = Date.now();
  }
}

router.get("/jobs", (_req, res) => {
  const items = [...deploys.values()]
    .sort((a, b) => b.startedAt - a.startedAt)
    .slice(0, 50)
    .map(d => ({
      id: d.id, jobName: d.jobName, enableCapture: d.enableCapture,
      status: d.status, exitCode: d.exitCode,
      startedAt: d.startedAt, endedAt: d.endedAt,
    }));
  res.json({ deploys: items });
});

router.get("/jobs/:id", (req, res) => {
  const d = deploys.get(req.params.id);
  if (!d) return res.status(404).json({ error: "deploy not found" });
  res.json({
    id: d.id, jobName: d.jobName, enableCapture: d.enableCapture,
    status: d.status, exitCode: d.exitCode,
    startedAt: d.startedAt, endedAt: d.endedAt,
    log: d.log,
  });
});

router.post("/", (req, res) => {
  const { jobName, enableCapture } = req.body || {};
  if (!jobName || typeof jobName !== "string") {
    return res.status(400).json({ error: "jobName is required" });
  }
  if (!/^[A-Za-z0-9-]+$/.test(jobName)) {
    return res.status(400).json({ error: "jobName has invalid characters" });
  }
  if (!config.sagemakerRoleArn) {
    return res.status(500).json({ error: "SAGEMAKER_ROLE_ARN not configured" });
  }

  const id = crypto.randomBytes(6).toString("hex");
  const rec = {
    id, jobName, enableCapture: !!enableCapture,
    status: "RUNNING", exitCode: null,
    startedAt: Date.now(), endedAt: null,
    log: [],
  };
  deploys.set(id, rec);

  // Fire-and-forget; the UI polls /jobs/:id for status + tail.
  runDeploy(rec).catch(() => { /* errors already captured into rec */ });

  res.json({ id, status: rec.status });
});

export default router;
