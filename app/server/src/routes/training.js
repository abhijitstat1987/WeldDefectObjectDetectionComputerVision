// Training-runs route — unified across:
//   • SageMaker Processing jobs  named "weld-train*"   (legacy `train_via_processing.py`)
//   • SageMaker Training   jobs  named "weld-scr*"     (Launch flow)
//   • SageMaker Training   jobs  named "weld-tune*"    (HPO)
//   • SageMaker Training   jobs  named "weld-fin*"     (final-train step)
//
// GET /api/training              → unified list (lite, fast)
// GET /api/training/:job         → describe + per-epoch curves + artifacts

import { Router } from "express";
import {
  DescribeProcessingJobCommand,
  DescribeTrainingJobCommand,
} from "@aws-sdk/client-sagemaker";
import { ListObjectsV2Command, GetObjectCommand } from "@aws-sdk/client-s3";

import { config }       from "../config.js";
import { smClient, s3Client } from "../aws.js";
import {
  listJobHistoryWithMetrics,
  fetchLogEvents,
  parseLastMetricsFromLogs,
} from "../lib/jobHistory.js";
import { getAliasMap, getAlias } from "./aliases.js";

const router = Router();

async function readToString(stream) {
  const chunks = [];
  for await (const c of stream) chunks.push(c);
  return Buffer.concat(chunks).toString("utf8");
}

async function fetchKey(key) {
  try {
    const r = await s3Client.send(new GetObjectCommand({ Bucket: config.bucket, Key: key }));
    return await readToString(r.Body);
  } catch { return null; }
}

async function fetchJobMetrics(jobName) {
  const key = `${config.prefixes.outputs}processing-trained/${jobName}/metrics.json`;
  const body = await fetchKey(key);
  if (!body) return null;
  try { return JSON.parse(body); } catch { return null; }
}

/** Parse YOLO's results.csv into per-epoch records. */
function parseResultsCsv(csv) {
  if (!csv) return null;
  const lines = csv.trim().split(/\r?\n/);
  if (lines.length < 2) return null;
  const header = lines[0].split(",").map(s => s.trim());
  const findCol = (re) => header.findIndex(h => re.test(h));
  const cEpoch = findCol(/^epoch$/i);
  const cBoxL  = findCol(/train\/box_loss/i);
  const cClsL  = findCol(/train\/cls_loss/i);
  const cDflL  = findCol(/train\/dfl_loss/i);
  const cVBoxL = findCol(/val\/box_loss/i);
  const cVClsL = findCol(/val\/cls_loss/i);
  const cVDflL = findCol(/val\/dfl_loss/i);
  const cPrec  = findCol(/metrics\/precision/i);
  const cRec   = findCol(/metrics\/recall/i);
  const cmAP50 = findCol(/metrics\/mAP50\(B\)/i);
  const cmAP   = findCol(/metrics\/mAP50-95\(B\)/i);
  const out = [];
  for (let i = 1; i < lines.length; i++) {
    const cells = lines[i].split(",").map(s => s.trim());
    if (cells.length < header.length) continue;
    const num = (k) => k >= 0 ? Number(cells[k]) : null;
    out.push({
      epoch:     cEpoch >= 0 ? Number(cells[cEpoch]) : i,
      boxLoss:   num(cBoxL),
      clsLoss:   num(cClsL),
      dflLoss:   num(cDflL),
      valBox:    num(cVBoxL),
      valCls:    num(cVClsL),
      valDfl:    num(cVDflL),
      precision: num(cPrec),
      recall:    num(cRec),
      mAP50:     num(cmAP50),
      mAP:       num(cmAP),
    });
  }
  return out.length ? out : null;
}

// ---------------------------------------------------------------------------
// GET /api/training  → unified list
// ---------------------------------------------------------------------------
router.get("/", async (req, res) => {
  try {
    const [{ jobs, best }, aliasMap] = await Promise.all([
      listJobHistoryWithMetrics({ maxPerKind: 30, maxMetricsFetch: 12 }),
      getAliasMap().catch(() => ({})),
    ]);
    for (const j of jobs) {
      if (aliasMap[j.name]) j.alias = aliasMap[j.name];
    }
    res.json({ jobs, best });
  } catch (err) {
    res.status(500).json({ error: err.name, message: err.message });
  }
});

// ---------------------------------------------------------------------------
// GET /api/training/:job  → dispatched by name prefix
// ---------------------------------------------------------------------------
function isTrainingJobName(n) {
  return /^weld-(scr|tune|fin)-/.test(n);
}

router.get("/:job", async (req, res) => {
  const job = req.params.job;
  try {
    if (isTrainingJobName(job)) {
      const det = await smClient.send(new DescribeTrainingJobCommand({ TrainingJobName: job }));
      const events = await fetchLogEvents(job, 500);
      const { metrics, curves } = parseLastMetricsFromLogs(events);

      const modelS3 = det.ModelArtifacts?.S3ModelArtifacts || null;
      let artifacts = [];
      let prefix    = null;
      if (modelS3) {
        // s3://bucket/foo/bar/job/output/model.tar.gz  → list "foo/bar/job/"
        const m = /^s3:\/\/[^/]+\/(.+)\/output\/[^/]+$/.exec(modelS3);
        if (m) {
          prefix = m[1] + "/";
          try {
            const list = await s3Client.send(new ListObjectsV2Command({
              Bucket: config.bucket, Prefix: prefix,
            }));
            artifacts = (list.Contents || []).map(o => ({
              key: o.Key, size: o.Size, lastModified: o.LastModified,
            }));
          } catch { /* ignore */ }
        }
      }

      let etaSec = null;
      if (det.TrainingJobStatus === "InProgress" && det.TrainingStartTime) {
        const elapsedSec  = Math.max(0, (Date.now() - det.TrainingStartTime.getTime()) / 1000);
        const totalEpochs = det.HyperParameters?.epochs
          ? Number(String(det.HyperParameters.epochs).replace(/"/g, ""))
          : null;
        if (curves && curves.length && totalEpochs && curves.length < totalEpochs) {
          const secPerEpoch = elapsedSec / curves.length;
          etaSec = Math.round(secPerEpoch * (totalEpochs - curves.length));
        }
      }

      return res.json({
        name:      job,
        alias:     await getAlias(job).catch(() => null),
        kind:      "training",
        status:    det.TrainingJobStatus,
        secondary: det.SecondaryStatus,
        reason:    det.FailureReason || null,
        instance:  det.ResourceConfig?.InstanceType,
        useSpot:   !!det.EnableManagedSpotTraining,
        createdAt: det.CreationTime,
        startedAt: det.TrainingStartTime,
        endedAt:   det.TrainingEndTime,
        metrics,
        curves,
        etaSec,
        artifacts,
        hasBestPt:   !!modelS3, // model.tar.gz contains best.pt; deploy uses tar URL
        modelDataS3: modelS3,
        artifactS3:  modelS3 || (prefix ? `s3://${config.bucket}/${prefix}` : null),
      });
    }

    // ---------- Legacy Processing job ----------
    const det = await smClient.send(new DescribeProcessingJobCommand({ ProcessingJobName: job }));
    const prefix = `${config.prefixes.outputs}processing-trained/${job}/`;
    const list = await s3Client.send(new ListObjectsV2Command({
      Bucket: config.bucket, Prefix: prefix,
    }));
    const artifacts = (list.Contents || []).map(o => ({
      key: o.Key, size: o.Size, lastModified: o.LastModified,
    }));
    const metrics = det.ProcessingJobStatus === "Completed" ? await fetchJobMetrics(job) : null;

    let curves = null;
    const resultsCsvKey = artifacts.find(a => a.key.endsWith("/results.csv"))?.key;
    if (resultsCsvKey) curves = parseResultsCsv(await fetchKey(resultsCsvKey));

    let etaSec = null;
    if (det.ProcessingJobStatus === "InProgress" && det.ProcessingStartTime) {
      const elapsedSec = Math.max(0, (Date.now() - det.ProcessingStartTime.getTime()) / 1000);
      const totalEpochs = Number(det.AppSpecification?.ContainerArguments?.find?.((_, i, arr) => arr[i-1] === "--epochs")) || null;
      if (curves && curves.length && totalEpochs && curves.length < totalEpochs) {
        const secPerEpoch = elapsedSec / curves.length;
        etaSec = Math.round(secPerEpoch * (totalEpochs - curves.length));
      }
    }

    res.json({
      name:      job,
      alias:     await getAlias(job).catch(() => null),
      kind:      "processing",
      status:    det.ProcessingJobStatus,
      reason:    det.FailureReason || null,
      instance:  det.ProcessingResources?.ClusterConfig?.InstanceType,
      createdAt: det.CreationTime,
      startedAt: det.ProcessingStartTime,
      endedAt:   det.ProcessingEndTime,
      metrics,
      curves,
      etaSec,
      artifacts,
      hasBestPt:  artifacts.some(a => a.key.endsWith("/best.pt")),
      artifactS3: `s3://${config.bucket}/${prefix}`,
    });
  } catch (err) {
    res.status(500).json({ error: err.name, message: err.message });
  }
});

export default router;
