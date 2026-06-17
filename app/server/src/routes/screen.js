// Live multi-model SCREEN / TUNE monitor.
//   GET /api/screen                 → list weld-scr-* / weld-tune-* training jobs
//   GET /api/screen/:name           → describe + parse CloudWatch logs into
//                                     per-epoch loss / mAP curves, plus tail log
//
// The screen_models.py launcher tags jobs `weld-scr-<model>-<ts>` and HPO uses
// `weld-tune-*`. We tail their CloudWatch log stream (group
// `/aws/sagemaker/TrainingJobs`, stream prefix `<job-name>/`) and parse YOLO
// stdout to build live time-series for the dashboard.

import { Router } from "express";
import {
  ListTrainingJobsCommand,
  DescribeTrainingJobCommand,
} from "@aws-sdk/client-sagemaker";
import {
  FilterLogEventsCommand,
  DescribeLogStreamsCommand,
  GetLogEventsCommand,
} from "@aws-sdk/client-cloudwatch-logs";

import { smClient, cwlClient } from "../aws.js";

const router = Router();

// ~$/hr (on-demand) for the instance types our training uses.
const RATE = {
  "ml.g4dn.xlarge":  0.736,
  "ml.g4dn.2xlarge": 0.94,
  "ml.g5.xlarge":    1.006,
  "ml.m5.large":     0.115,
  "ml.m5.xlarge":    0.23,
};
const SPOT_DISCOUNT = 0.7;   // managed Spot is typically ~70% off

function estimateCost(instance, sec, billedSec, useSpot) {
  const rate = RATE[instance];
  if (!rate || !sec) return null;
  const seconds = billedSec ?? sec;
  const discount = useSpot ? (1 - SPOT_DISCOUNT) : 1;
  return Math.round((rate * seconds / 3600) * discount * 10000) / 10000;
}

function inferModelKey(jobName) {
  // weld-scr-yolov8n-1781534898 → "yolov8n"
  // weld-tune-fasterrcnn-r50-xxx → "fasterrcnn-r50"
  const m = /^weld-(?:scr|tune)-(.+?)-(\d{6,})/.exec(jobName);
  return m ? m[1].replace(/-/g, "_") : jobName;
}

// ---------------------------------------------------------------------------
// GET /api/screen  → light-weight list of all weld-scr-* / weld-tune-* jobs
// ---------------------------------------------------------------------------
router.get("/", async (req, res) => {
  const limit = Math.min(parseInt(req.query.limit || "30", 10), 100);
  try {
    const [scrList, tuneList] = await Promise.all([
      smClient.send(new ListTrainingJobsCommand({
        NameContains: "weld-scr",
        SortBy: "CreationTime", SortOrder: "Descending", MaxResults: limit,
      })),
      smClient.send(new ListTrainingJobsCommand({
        NameContains: "weld-tune",
        SortBy: "CreationTime", SortOrder: "Descending", MaxResults: limit,
      })),
    ]);
    const all = [
      ...(scrList.TrainingJobSummaries  || []).map(j => ({ ...j, kind: "screen" })),
      ...(tuneList.TrainingJobSummaries || []).map(j => ({ ...j, kind: "tune" })),
    ].sort((a, b) => new Date(b.CreationTime) - new Date(a.CreationTime));

    // describeTrainingJob in parallel (capped to 8 to be polite to the API)
    const details = [];
    for (let i = 0; i < all.length; i += 8) {
      const batch = all.slice(i, i + 8);
      const ds = await Promise.all(batch.map(j =>
        smClient.send(new DescribeTrainingJobCommand({ TrainingJobName: j.TrainingJobName }))
          .catch(err => ({ _err: err.message, TrainingJobName: j.TrainingJobName }))
      ));
      ds.forEach((d, k) => details.push({ kind: batch[k].kind, ...d }));
    }

    const jobs = details.map(d => {
      if (d._err) return { name: d.TrainingJobName, error: d._err };
      const instance = d.ResourceConfig?.InstanceType;
      const start = d.TrainingStartTime;
      const end   = d.TrainingEndTime || new Date();
      const sec   = start ? Math.max(0, Math.floor((end - start) / 1000)) : 0;
      const useSpot = !!d.EnableManagedSpotTraining;
      const billed = d.BillableTimeInSeconds || null;
      const epochs = d.HyperParameters?.epochs
        ? Number(String(d.HyperParameters.epochs).replace(/"/g, ""))
        : null;
      return {
        kind:        d.kind,
        name:        d.TrainingJobName,
        modelKey:    inferModelKey(d.TrainingJobName),
        status:      d.TrainingJobStatus,
        secondary:   d.SecondaryStatus,
        reason:      d.FailureReason || null,
        instance,
        useSpot,
        epochs,
        createdAt:   d.CreationTime,
        startedAt:   d.TrainingStartTime,
        endedAt:     d.TrainingEndTime,
        durationSec: sec,
        billableSec: billed,
        costUsdEstimate: estimateCost(instance, sec, billed, useSpot),
        modelDataS3: d.ModelArtifacts?.S3ModelArtifacts || null,
      };
    });

    res.json({ jobs });
  } catch (err) {
    res.status(500).json({ error: err.name, message: err.message });
  }
});

// ---------------------------------------------------------------------------
// YOLO log parser
// ---------------------------------------------------------------------------
// Training pass line example (Ultralytics):
//   "      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size"
//   "       1/30      4.41G      1.234      0.567      0.890         15        640: 100%|..."
// Validation "all" row:
//   "                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): ..."
//   "                   all        125        180      0.745      0.689      0.712       0.456"
//
const RE_EPOCH = /^\s*(\d+)\/(\d+)\s+([\d.]+)G\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+\d+\s+\d+:/;
const RE_VAL   = /^\s*all\s+\d+\s+\d+\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s*$/;

// Torchvision adapter writes its own progress lines (one per epoch) like:
//   "[epoch 3/30] train_loss=0.412 val_mAP50=0.612 val_mAP=0.314"
const RE_TV = /\[epoch\s+(\d+)\/(\d+)\]\s+train_loss=([\d.eE+-]+)(?:\s+val_mAP50=([\d.eE+-]+))?(?:\s+val_mAP=([\d.eE+-]+))?/;
// scripts/train.py emits this at the very end (works for ALL YOLO versions):
//   "Training complete. metrics={'mAP50': 0.641, 'mAP50-95': 0.397, ...}"
const RE_FINAL     = /Training complete\.\s*metrics=\{([^}]+)\}/;
// Anything after this marker is the FINAL validation pass, not a new epoch.
const RE_POSTTRAIN = /(epochs completed in|Validating .*best\.pt)/;

function parseLogs(events) {
  const epochs = [];   // { epoch, total, boxLoss, clsLoss, dflLoss, mAP50, mAP, precision, recall, ts }
  let lastEpochIdx = -1;
  let postTrain  = false;
  let finalLine  = null;

  for (const ev of events) {
    const msg = ev.message;
    let m;
    if (RE_POSTTRAIN.test(msg)) { postTrain = true; }
    if ((m = RE_FINAL.exec(msg))) { finalLine = m[1]; continue; }
    if ((m = RE_TV.exec(msg))) {
      epochs.push({
        epoch: Number(m[1]),
        total: Number(m[2]),
        boxLoss: Number(m[3]),
        mAP50:   m[4] != null ? Number(m[4]) : null,
        mAP:     m[5] != null ? Number(m[5]) : null,
        ts:      ev.timestamp,
      });
      lastEpochIdx = epochs.length - 1;
      continue;
    }
    if ((m = RE_EPOCH.exec(msg))) {
      epochs.push({
        epoch:    Number(m[1]),
        total:    Number(m[2]),
        gpuMemGB: Number(m[3]),
        boxLoss:  Number(m[4]),
        clsLoss:  Number(m[5]),
        dflLoss:  Number(m[6]),
        precision: null, recall: null, mAP50: null, mAP: null,
        ts: ev.timestamp,
      });
      lastEpochIdx = epochs.length - 1;
      continue;
    }
    if ((m = RE_VAL.exec(msg))) {
      // Suppress "all ..." rows from the post-training final validation.
      if (postTrain) continue;
      if (lastEpochIdx >= 0 && epochs[lastEpochIdx].mAP50 == null) {
        const e = epochs[lastEpochIdx];
        e.precision = Number(m[1]);
        e.recall    = Number(m[2]);
        e.mAP50     = Number(m[3]);
        e.mAP       = Number(m[4]);
      } else {
        // Ultralytics 8.4.x stopped emitting the "1/100 4.41G ..." line as
        // a discrete CloudWatch event. Synthesize an epoch using positional
        // order so the live chart still gets a data point per epoch.
        epochs.push({
          epoch:   epochs.length + 1,
          precision: Number(m[1]),
          recall:    Number(m[2]),
          mAP50:     Number(m[3]),
          mAP:       Number(m[4]),
          ts:        ev.timestamp,
        });
        lastEpochIdx = epochs.length - 1;
      }
    }
  }
  // Dedupe by epoch number (Ultralytics sometimes re-prints final epoch)
  const seen = new Map();
  for (const e of epochs) seen.set(e.epoch, e);
  const curves = [...seen.values()].sort((a, b) => a.epoch - b.epoch);
  // If we have a "Training complete." line, snap the LAST epoch's metrics
  // to the authoritative values (covers small rounding differences between
  // the tail "all ..." row and the YOLO results.csv).
  if (finalLine && curves.length) {
    try {
      const obj = JSON.parse("{" + finalLine.replace(/'/g, '"') + "}");
      const last = curves[curves.length - 1];
      last.mAP50     = Number(obj.mAP50);
      last.mAP       = Number(obj["mAP50-95"]);
      last.precision = Number(obj.precision);
      last.recall    = Number(obj.recall);
    } catch { /* ignore */ }
  }
  return curves;
}

// Fetch the TAIL of a TrainingJob's log stream. CloudWatch's
// FilterLogEvents paginates from the head, so for jobs with thousands of
// install/setup events the metric lines never get returned in a small
// number of pages. Use DescribeLogStreams + GetLogEvents(startFromHead=
// false) to pull the most recent events directly.
async function tailLogs(jobName, sinceMs, maxEvents = 5000) {
  try {
    const streams = await cwlClient.send(new DescribeLogStreamsCommand({
      logGroupName: "/aws/sagemaker/TrainingJobs",
      logStreamNamePrefix: `${jobName}/`,
      orderBy: "LastEventTime",
      descending: true,
      limit: 4,
    }));
    const out = [];
    for (const s of (streams.logStreams || [])) {
      let token;
      for (let i = 0; i < 8 && out.length < maxEvents; i++) {
        const r = await cwlClient.send(new GetLogEventsCommand({
          logGroupName: "/aws/sagemaker/TrainingJobs",
          logStreamName: s.logStreamName,
          limit: 1000,
          startFromHead: false,
          nextToken: token,
        }));
        if (r.events?.length) out.push(...r.events);
        if (!r.nextBackwardToken || r.nextBackwardToken === token) break;
        token = r.nextBackwardToken;
      }
      if (out.length >= maxEvents) break;
    }
    out.sort((a, b) => a.timestamp - b.timestamp);
    return out;
  } catch {
    // Fallback to FilterLogEvents (older log groups / permission edge cases).
    const params = {
      logGroupName: "/aws/sagemaker/TrainingJobs",
      logStreamNamePrefix: `${jobName}/`,
      limit: 10000,
      startTime: sinceMs,
    };
    const events = [];
    let token;
    for (let i = 0; i < 6 && events.length < maxEvents; i++) {
      const r = await cwlClient.send(new FilterLogEventsCommand({ ...params, nextToken: token }));
      if (r.events?.length) events.push(...r.events);
      token = r.nextToken;
      if (!token) break;
    }
    events.sort((a, b) => a.timestamp - b.timestamp);
    return events;
  }
}

// ---------------------------------------------------------------------------
// GET /api/screen/:name  → describe + per-epoch curves + tail
// ---------------------------------------------------------------------------
router.get("/:name", async (req, res) => {
  const name = req.params.name;
  const tailN = Math.min(parseInt(req.query.tail || "120", 10), 1000);
  try {
    const d = await smClient.send(new DescribeTrainingJobCommand({ TrainingJobName: name }));
    const start = d.TrainingStartTime || d.CreationTime;
    const sinceMs = start ? new Date(start).getTime() : (Date.now() - 24 * 3600 * 1000);

    let events = [];
    try {
      events = await tailLogs(name, sinceMs);
    } catch (e) {
      // Log group not yet provisioned (training hasn't actually started)
      events = [];
    }
    const curves = parseLogs(events);

    // ETA from per-epoch wall time
    let etaSec = null, secPerEpoch = null;
    const epochsTotal = d.HyperParameters?.epochs
      ? Number(String(d.HyperParameters.epochs).replace(/"/g, ""))
      : null;
    if (d.TrainingJobStatus === "InProgress" && curves.length >= 1 && epochsTotal) {
      // Average wall time per epoch from log timestamps
      if (curves.length >= 2) {
        const dt = (curves[curves.length - 1].ts - curves[0].ts) / 1000;
        secPerEpoch = dt / Math.max(1, curves.length - 1);
      } else if (d.TrainingStartTime) {
        secPerEpoch = (Date.now() - new Date(d.TrainingStartTime).getTime()) / 1000;
      }
      if (secPerEpoch && secPerEpoch > 0) {
        etaSec = Math.round(secPerEpoch * (epochsTotal - curves.length));
      }
    }

    const tail = events.slice(-tailN).map(ev => ({
      ts: ev.timestamp, message: ev.message,
    }));

    const instance = d.ResourceConfig?.InstanceType;
    const useSpot  = !!d.EnableManagedSpotTraining;
    const sec      = d.TrainingStartTime
      ? Math.max(0, Math.floor(((d.TrainingEndTime || new Date()) - d.TrainingStartTime) / 1000))
      : 0;

    res.json({
      name,
      kind:      name.startsWith("weld-tune") ? "tune" : "screen",
      modelKey:  inferModelKey(name),
      status:    d.TrainingJobStatus,
      secondary: d.SecondaryStatus,
      reason:    d.FailureReason || null,
      instance,
      useSpot,
      epochsTotal,
      epochsDone: curves.length,
      createdAt: d.CreationTime,
      startedAt: d.TrainingStartTime,
      endedAt:   d.TrainingEndTime,
      durationSec: sec,
      billableSec: d.BillableTimeInSeconds || null,
      costUsdEstimate: estimateCost(instance, sec, d.BillableTimeInSeconds, useSpot),
      modelDataS3: d.ModelArtifacts?.S3ModelArtifacts || null,
      hyperParameters: d.HyperParameters || {},
      etaSec,
      secPerEpoch: secPerEpoch ? Math.round(secPerEpoch) : null,
      curves,
      tail,
    });
  } catch (err) {
    res.status(500).json({ error: err.name, message: err.message });
  }
});

export default router;
