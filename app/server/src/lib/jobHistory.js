// Unified history of training-style jobs used by /api/training and /api/drift.
//
// Pulls three sources and normalises them into a single shape:
//   - SageMaker Processing jobs named "weld-train*"   (legacy `train_via_processing.py`)
//   - SageMaker Training   jobs named "weld-scr*"     (Launch flow)
//   - SageMaker Training   jobs named "weld-tune*"    (HPO)
//
// Metric extraction is best-effort and CHEAP by design:
//   - List/Describe only; we never untar artifacts.
//   - For "Completed" Training jobs we parse the last ~300 CloudWatch log
//     events to recover the final epoch's mAP / precision / recall.
//   - Results are memoised for 10 min so repeated calls (the Training and
//     Drift tab both hit this) don't hammer CloudWatch.
//
import {
  ListProcessingJobsCommand,
  DescribeProcessingJobCommand,
  ListTrainingJobsCommand,
  DescribeTrainingJobCommand,
} from "@aws-sdk/client-sagemaker";
import { FilterLogEventsCommand, DescribeLogStreamsCommand, GetLogEventsCommand } from "@aws-sdk/client-cloudwatch-logs";
import { GetObjectCommand }       from "@aws-sdk/client-s3";

import { smClient, cwlClient, s3Client } from "../aws.js";
import { config } from "../config.js";

// ---------------------------------------------------------------------------
// rate table (mirror of routes/screen.js + routes/training.js)
// ---------------------------------------------------------------------------
const RATE = {
  "ml.t3.medium":    0.05,
  "ml.t3.large":     0.10,
  "ml.t3.xlarge":    0.166,
  "ml.t3.2xlarge":   0.332,
  "ml.m5.large":     0.115,
  "ml.m5.xlarge":    0.23,
  "ml.c5.xlarge":    0.204,
  "ml.g4dn.xlarge":  0.736,
  "ml.g4dn.2xlarge": 0.94,
  "ml.g5.xlarge":    1.006,
};
const SPOT_DISCOUNT = 0.7;

function estimateCost(instance, sec, useSpot) {
  const rate = RATE[instance];
  if (!rate || !sec) return null;
  const discount = useSpot ? (1 - SPOT_DISCOUNT) : 1;
  return Math.round((rate * sec / 3600) * discount * 10000) / 10000;
}

function inferModelKey(jobName) {
  // weld-scr-yolov8n-1781534898       → yolov8n
  // weld-tune-fasterrcnn-r50-xxx      → fasterrcnn_r50
  // weld-train-proc-1234-yolov8n      → yolov8n   (best-effort)
  let m = /^weld-(?:scr|tune|fin)-(.+?)-\d{6,}$/.exec(jobName);
  if (m) return m[1].replace(/-/g, "_");
  m = /(yolov8[nsmlx]|fasterrcnn[_-]r\d{2,3}|retinanet[_-]r\d{2,3})/i.exec(jobName);
  return m ? m[1].toLowerCase().replace(/-/g, "_") : jobName;
}

// ---------------------------------------------------------------------------
// YOLO log parser (subset of routes/screen.js — enough to grab last epoch)
// ---------------------------------------------------------------------------
const RE_EPOCH = /^\s*(\d+)\/(\d+)\s+([\d.]+)G\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+\d+\s+\d+:/;
const RE_VAL   = /^\s*all\s+\d+\s+\d+\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s*$/;
const RE_TV    = /\[epoch\s+(\d+)\/(\d+)\]\s+train_loss=([\d.eE+-]+)(?:\s+val_mAP50=([\d.eE+-]+))?(?:\s+val_mAP=([\d.eE+-]+))?/;
// scripts/train.py emits this at the very end (works for ALL YOLO versions).
//   "Training complete. metrics={'mAP50': 0.641, 'mAP50-95': 0.397, ...}"
const RE_FINAL = /Training complete\.\s*metrics=\{([^}]+)\}/;
// Marker used to detect when the post-training final validation starts —
// any `all ...` rows after this belong to the final validation pass, not a
// new training epoch.
const RE_POSTTRAIN = /(epochs completed in|Validating .*best\.pt)/;

async function fetchLogEvents(jobName, maxEvents = 1000) {
  // Strategy: read FROM THE END so we don't drown in install/setup spam.
  //   1) Resolve the latest log stream(s) under prefix "<jobName>/"
  //   2) GetLogEvents with startFromHead=false  → newest first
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
      if (out.length >= maxEvents) break;
      let token;
      for (let i = 0; i < 6 && out.length < maxEvents; i++) {
        const r = await cwlClient.send(new GetLogEventsCommand({
          logGroupName:  "/aws/sagemaker/TrainingJobs",
          logStreamName: s.logStreamName,
          limit:         Math.min(1000, maxEvents - out.length),
          startFromHead: false,
          ...(token ? { nextToken: token } : {}),
        }));
        if (r.events?.length) out.push(...r.events);
        if (!r.nextBackwardToken || r.nextBackwardToken === token) break;
        token = r.nextBackwardToken;
      }
    }
    out.sort((a, b) => a.timestamp - b.timestamp);
    return out;
  } catch {
    // Fallback to the older filter-based approach
    const events = [];
    let token;
    for (let i = 0; i < 4 && events.length < maxEvents; i++) {
      try {
        const r = await cwlClient.send(new FilterLogEventsCommand({
          logGroupName: "/aws/sagemaker/TrainingJobs",
          logStreamNamePrefix: `${jobName}/`,
          limit: 1000,
          nextToken: token,
        }));
        if (r.events?.length) events.push(...r.events);
        token = r.nextToken;
        if (!token) break;
      } catch { break; }
    }
    events.sort((a, b) => a.timestamp - b.timestamp);
    return events;
  }
}

function parseLastMetricsFromLogs(events) {
  // Walk events, capture per-epoch entries, return the *last* one with mAP filled.
  const epochs = [];
  let last = -1;
  let postTrain = false;          // true once we hit "epochs completed in ..."
  let finalLine = null;           // captured from RE_FINAL when seen
  for (const ev of events) {
    let m;
    if (RE_POSTTRAIN.test(ev.message)) { postTrain = true; }
    if ((m = RE_FINAL.exec(ev.message))) {
      finalLine = m[1];
      continue;
    }
    if ((m = RE_TV.exec(ev.message))) {
      epochs.push({
        epoch: Number(m[1]), total: Number(m[2]),
        boxLoss: Number(m[3]),
        mAP50: m[4] != null ? Number(m[4]) : null,
        mAP:   m[5] != null ? Number(m[5]) : null,
        precision: null, recall: null,
      });
      last = epochs.length - 1;
      continue;
    }
    if ((m = RE_EPOCH.exec(ev.message))) {
      epochs.push({
        epoch: Number(m[1]), total: Number(m[2]),
        boxLoss: Number(m[4]), clsLoss: Number(m[5]), dflLoss: Number(m[6]),
        precision: null, recall: null, mAP50: null, mAP: null,
      });
      last = epochs.length - 1;
      continue;
    }
    if ((m = RE_VAL.exec(ev.message))) {
      // After post-train marker, the "all ..." line belongs to the FINAL
      // validation pass and must NOT create / clobber a new epoch row.
      if (postTrain) continue;
      if (last >= 0 && epochs[last].mAP50 == null) {
        const e = epochs[last];
        e.precision = Number(m[1]);
        e.recall    = Number(m[2]);
        e.mAP50     = Number(m[3]);
        e.mAP       = Number(m[4]);
      } else {
        // No preceding RE_EPOCH line (new Ultralytics no longer emits the
        // "1/100  4.41G  1.234 ..." row as a discrete log event). Synthesize
        // an epoch using positional order so we still get a curve.
        epochs.push({
          epoch: epochs.length + 1,
          precision: Number(m[1]), recall: Number(m[2]),
          mAP50:     Number(m[3]), mAP:    Number(m[4]),
        });
        last = epochs.length - 1;
      }
    }
  }
  // If we have a final "Training complete. metrics={...}" line, prefer it
  // (most accurate, written by scripts/train.py).
  let metricsFromFinal = null;
  if (finalLine) {
    try {
      const j = "{" + finalLine.replace(/'/g, '"') + "}";
      const obj = JSON.parse(j);
      metricsFromFinal = {
        mAP50:      Number(obj.mAP50),
        "mAP50-95": Number(obj["mAP50-95"]),
        precision:  Number(obj.precision),
        recall:     Number(obj.recall),
      };
    } catch { /* ignore */ }
  }
  if (!epochs.length && !metricsFromFinal) return { metrics: null, curves: null };
  // dedupe by epoch
  const seen = new Map();
  for (const e of epochs) seen.set(e.epoch, e);
  const curves = [...seen.values()].sort((a, b) => a.epoch - b.epoch);
  let metrics = metricsFromFinal;
  if (!metrics) {
    let finalRec = null;
    for (let i = curves.length - 1; i >= 0; i--) {
      if (curves[i].mAP50 != null) { finalRec = curves[i]; break; }
    }
    metrics = finalRec ? {
      mAP50:        finalRec.mAP50,
      "mAP50-95":   finalRec.mAP,
      precision:    finalRec.precision,
      recall:       finalRec.recall,
    } : null;
  }
  return { metrics, curves: curves.length ? curves : null };
}

// ---------------------------------------------------------------------------
// Caches (10 min)
// ---------------------------------------------------------------------------
const TTL_MS    = 10 * 60_000;
const cacheBy   = new Map();    // jobName → { ts, value }
function cacheGet(k) { const e = cacheBy.get(k); return e && (Date.now() - e.ts) < TTL_MS ? e.value : null; }
function cacheSet(k, v) { cacheBy.set(k, { ts: Date.now(), value: v }); }

// ---------------------------------------------------------------------------
// Best-pointer (written by Validation "Promote" button)
// ---------------------------------------------------------------------------
async function fetchBestPointer() {
  try {
    const r = await s3Client.send(new GetObjectCommand({
      Bucket: config.bucket, Key: "models/best/pointer.json",
    }));
    const chunks = [];
    for await (const c of r.Body) chunks.push(c);
    return JSON.parse(Buffer.concat(chunks).toString("utf8"));
  } catch { return null; }
}

// ---------------------------------------------------------------------------
// Public: light list (no log parsing)
// ---------------------------------------------------------------------------
export async function listJobHistoryLite({ maxPerKind = 30 } = {}) {
  const [procRes, scrRes, tuneRes, finRes, best] = await Promise.all([
    smClient.send(new ListProcessingJobsCommand({
      NameContains: "weld-train", MaxResults: maxPerKind, SortBy: "CreationTime", SortOrder: "Descending",
    })).catch(() => ({ ProcessingJobSummaries: [] })),
    smClient.send(new ListTrainingJobsCommand({
      NameContains: "weld-scr", MaxResults: maxPerKind, SortBy: "CreationTime", SortOrder: "Descending",
    })).catch(() => ({ TrainingJobSummaries: [] })),
    smClient.send(new ListTrainingJobsCommand({
      NameContains: "weld-tune", MaxResults: maxPerKind, SortBy: "CreationTime", SortOrder: "Descending",
    })).catch(() => ({ TrainingJobSummaries: [] })),
    smClient.send(new ListTrainingJobsCommand({
      NameContains: "weld-fin", MaxResults: maxPerKind, SortBy: "CreationTime", SortOrder: "Descending",
    })).catch(() => ({ TrainingJobSummaries: [] })),
    fetchBestPointer(),
  ]);

  const procs  = procRes.ProcessingJobSummaries || [];
  const trains = [
    ...(scrRes.TrainingJobSummaries  || []).map(j => ({ ...j, kind: "screen" })),
    ...(tuneRes.TrainingJobSummaries || []).map(j => ({ ...j, kind: "tune"   })),
    ...(finRes.TrainingJobSummaries  || []).map(j => ({ ...j, kind: "final"  })),
  ];

  // Describe Processing jobs (limited concurrency)
  const procOut = [];
  for (let i = 0; i < procs.length; i += 6) {
    const batch = procs.slice(i, i + 6);
    const ds = await Promise.all(batch.map(s =>
      smClient.send(new DescribeProcessingJobCommand({ ProcessingJobName: s.ProcessingJobName }))
        .catch(err => ({ _err: err.message, ProcessingJobName: s.ProcessingJobName }))
    ));
    for (const d of ds) {
      if (d._err) continue;
      const start = d.ProcessingStartTime;
      const end   = d.ProcessingEndTime || new Date();
      const sec   = start ? Math.max(0, Math.floor((end - start) / 1000)) : 0;
      const instance = d.ProcessingResources?.ClusterConfig?.InstanceType;
      procOut.push({
        name:        d.ProcessingJobName,
        kind:        "processing",
        modelKey:    inferModelKey(d.ProcessingJobName),
        status:      d.ProcessingJobStatus,
        reason:      d.FailureReason || null,
        instance,
        useSpot:     false,
        createdAt:   d.CreationTime,
        startedAt:   d.ProcessingStartTime,
        endedAt:     d.ProcessingEndTime,
        durationSec: sec,
        costUsdEstimate: estimateCost(instance, sec, false),
        modelDataS3: null,
        artifactS3:  `s3://${config.bucket}/${config.prefixes.outputs}processing-trained/${d.ProcessingJobName}/`,
        isCurrent:   false,
      });
    }
  }

  // Describe Training jobs (limited concurrency)
  const trainOut = [];
  for (let i = 0; i < trains.length; i += 6) {
    const batch = trains.slice(i, i + 6);
    const ds = await Promise.all(batch.map(j =>
      smClient.send(new DescribeTrainingJobCommand({ TrainingJobName: j.TrainingJobName }))
        .then(d => ({ kind: j.kind, ...d }))
        .catch(err => ({ _err: err.message, TrainingJobName: j.TrainingJobName }))
    ));
    for (const d of ds) {
      if (d._err) continue;
      const start = d.TrainingStartTime;
      const end   = d.TrainingEndTime || new Date();
      const sec   = start ? Math.max(0, Math.floor((end - start) / 1000)) : 0;
      const instance = d.ResourceConfig?.InstanceType;
      const useSpot  = !!d.EnableManagedSpotTraining;
      const billed   = d.BillableTimeInSeconds || null;
      const epochs   = d.HyperParameters?.epochs
        ? Number(String(d.HyperParameters.epochs).replace(/"/g, ""))
        : null;
      trainOut.push({
        name:        d.TrainingJobName,
        kind:        d.kind,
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
        costUsdEstimate: estimateCost(instance, billed || sec, useSpot),
        modelDataS3: d.ModelArtifacts?.S3ModelArtifacts || null,
        artifactS3:  d.ModelArtifacts?.S3ModelArtifacts || null,
        isCurrent:   false,
      });
    }
  }

  const all = [...procOut, ...trainOut].sort((a, b) =>
    new Date(b.createdAt) - new Date(a.createdAt));

  if (best && (best.modelDataS3 || best.sourceJob)) {
    for (const j of all) {
      if ((best.sourceJob && j.name === best.sourceJob) ||
          (best.modelDataS3 && j.modelDataS3 === best.modelDataS3)) {
        j.isCurrent = true;
      }
    }
  }
  return { jobs: all, best };
}

// ---------------------------------------------------------------------------
// Public: list + final metrics (Completed only — parses log tail)
// Use sparingly (drift tab); cached for 10 min per job.
// ---------------------------------------------------------------------------
export async function listJobHistoryWithMetrics({ maxPerKind = 30, maxMetricsFetch = 12 } = {}) {
  const { jobs, best } = await listJobHistoryLite({ maxPerKind });

  // Pick completed jobs (most recent first); cap fetch count to avoid CW spam.
  const completed = jobs.filter(j => j.status === "Completed").slice(0, maxMetricsFetch);

  await Promise.all(completed.map(async (j) => {
    const cached = cacheGet(j.name);
    if (cached) { j.metrics = cached.metrics; j.curves = cached.curves; return; }
    if (j.kind === "processing") {
      // metrics.json lives at processing-trained/<job>/metrics.json
      try {
        const r = await s3Client.send(new GetObjectCommand({
          Bucket: config.bucket,
          Key:    `${config.prefixes.outputs}processing-trained/${j.name}/metrics.json`,
        }));
        const chunks = [];
        for await (const c of r.Body) chunks.push(c);
        const metrics = JSON.parse(Buffer.concat(chunks).toString("utf8"));
        j.metrics = metrics;
        cacheSet(j.name, { metrics, curves: null });
      } catch { /* no metrics.json yet */ }
    } else {
      // Training jobs — parse last log events
      try {
        const events = await fetchLogEvents(j.name, 400);
        const { metrics, curves } = parseLastMetricsFromLogs(events);
        j.metrics = metrics;
        j.curves  = curves;
        cacheSet(j.name, { metrics, curves });
      } catch { /* swallow */ }
    }
  }));

  return { jobs, best };
}

// Internal exports for routes that need just the log helper
export { fetchLogEvents, parseLastMetricsFromLogs, inferModelKey };
