// Drift route: GET /api/drift
// Walks the most recent N data-capture JSONL files and computes per-hour:
//   - inference count
//   - mean number of detections per image
//   - mean top-1 confidence
// Then computes a simple drift signal = baseline window vs latest window.
//
// This is a *lightweight* drift signal suited to an image-detection endpoint;
// it complements (does NOT replace) SageMaker Model Monitor.
import { Router } from "express";
import {
  ListObjectsV2Command,
  GetObjectCommand,
} from "@aws-sdk/client-s3";

import { config } from "../config.js";
import { s3Client, smClient } from "../aws.js";
import { DescribeEndpointConfigCommand, DescribeEndpointCommand, DescribeModelCommand } from "@aws-sdk/client-sagemaker";
import { listJobHistoryWithMetrics } from "../lib/jobHistory.js";

const router = Router();

async function currentEndpointModel() {
  const name = config.endpointName;
  if (!name) return null;
  try {
    const ep   = await smClient.send(new DescribeEndpointCommand({ EndpointName: name }));
    const cfg  = await smClient.send(new DescribeEndpointConfigCommand({ EndpointConfigName: ep.EndpointConfigName }));
    const variants = cfg.ProductionVariants || [];
    if (!variants.length) return null;
    const model = await smClient.send(new DescribeModelCommand({ ModelName: variants[0].ModelName }));
    return {
      endpointName:   name,
      endpointStatus: ep.EndpointStatus,
      modelName:      variants[0].ModelName,
      modelDataS3:    model.PrimaryContainer?.ModelDataUrl || null,
      createdAt:      ep.CreationTime,
      lastModifiedAt: ep.LastModifiedTime,
    };
  } catch { return null; }
}

async function readBody(stream) {
  const chunks = [];
  for await (const c of stream) chunks.push(c);
  return Buffer.concat(chunks).toString("utf8");
}

function parseCaptureRecord(line) {
  // SageMaker data-capture line shape:
  //   { captureData: { endpointInput: {...}, endpointOutput: { data: "<base64 or string>" } },
  //     eventMetadata: { inferenceTime: "...", ... } }
  try {
    const rec = JSON.parse(line);
    const outRaw = rec?.captureData?.endpointOutput?.data;
    if (!outRaw) return null;
    let outStr = outRaw;
    // Output is often base64-encoded when binary; try decode then JSON parse.
    if (typeof outStr === "string" && /^[A-Za-z0-9+/=]+$/.test(outStr) && outStr.length % 4 === 0) {
      try { outStr = Buffer.from(outStr, "base64").toString("utf8"); } catch {}
    }
    let parsed = null;
    try { parsed = JSON.parse(outStr); } catch { return null; }
    const detections = Array.isArray(parsed?.detections) ? parsed.detections : [];
    const t = rec?.eventMetadata?.inferenceTime;
    return {
      ts:    t ? new Date(t) : null,
      count: detections.length,
      top1:  detections.length ? Math.max(...detections.map(d => d.confidence || 0)) : 0,
    };
  } catch { return null; }
}

function hourKey(d) {
  const dt = new Date(d);
  dt.setUTCMinutes(0, 0, 0);
  return dt.toISOString();
}

router.get("/", async (req, res) => {
  if (!config.bucket) return res.status(500).json({ error: "S3 bucket not configured" });
  const maxFiles = Math.min(parseInt(req.query.maxFiles || "30", 10), 200);
  const prefix = `${config.prefixes.monitoring}data-capture/`;

  // Run model-history + endpoint lookup in parallel with the capture scan
  const historyP  = listJobHistoryWithMetrics({ maxPerKind: 30, maxMetricsFetch: 15 }).catch(() => ({ jobs: [], best: null }));
  const endpointP = currentEndpointModel();

  try {
    // 1) list capture files (newest first)
    const files = [];
    let token;
    do {
      const r = await s3Client.send(new ListObjectsV2Command({
        Bucket: config.bucket, Prefix: prefix, ContinuationToken: token,
      }));
      for (const o of r.Contents || []) if (o.Key?.endsWith(".jsonl")) files.push(o);
      token = r.IsTruncated ? r.NextContinuationToken : undefined;
    } while (token);
    files.sort((a, b) => (b.LastModified?.getTime() || 0) - (a.LastModified?.getTime() || 0));
    const pick = files.slice(0, maxFiles);

    // 2) download and parse
    const records = [];
    for (const f of pick) {
      try {
        const r = await s3Client.send(new GetObjectCommand({ Bucket: config.bucket, Key: f.Key }));
        const text = await readBody(r.Body);
        for (const line of text.split("\n")) {
          if (!line.trim()) continue;
          const rec = parseCaptureRecord(line);
          if (rec && rec.ts) records.push(rec);
        }
      } catch { /* skip unreadable file */ }
    }

    // 3) bucket by hour
    const buckets = new Map();
    for (const r of records) {
      const k = hourKey(r.ts);
      const b = buckets.get(k) || { hour: k, n: 0, sumCount: 0, sumTop1: 0 };
      b.n += 1;
      b.sumCount += r.count;
      b.sumTop1  += r.top1;
      buckets.set(k, b);
    }
    const series = [...buckets.values()]
      .sort((a, b) => a.hour.localeCompare(b.hour))
      .map(b => ({
        hour:           b.hour,
        n:              b.n,
        meanDetections: b.n ? b.sumCount / b.n : 0,
        meanTop1Conf:   b.n ? b.sumTop1  / b.n : 0,
      }));

    // 4) drift signal: last 25% vs first 25% (if enough data)
    let drift = null;
    if (series.length >= 4) {
      const k = Math.max(1, Math.floor(series.length / 4));
      const head = series.slice(0, k);
      const tail = series.slice(-k);
      const mean = (arr, key) => arr.reduce((s, x) => s + x[key], 0) / arr.length;
      drift = {
        headWindow:        { hours: head.length, meanTop1: mean(head, "meanTop1Conf"), meanDetections: mean(head, "meanDetections") },
        tailWindow:        { hours: tail.length, meanTop1: mean(tail, "meanTop1Conf"), meanDetections: mean(tail, "meanDetections") },
        confidenceDeltaPct: ((mean(tail, "meanTop1Conf") - mean(head, "meanTop1Conf")) / Math.max(mean(head, "meanTop1Conf"), 1e-6)) * 100,
        detectionDeltaPct:  ((mean(tail, "meanDetections") - mean(head, "meanDetections")) / Math.max(mean(head, "meanDetections"), 1e-6)) * 100,
      };
    }

    // 5) model-history (current + old models) — for "all reports" view
    const [{ jobs: histJobs, best }, currentEndpoint] = await Promise.all([historyP, endpointP]);
    const currentS3 = currentEndpoint?.modelDataS3 || null;
    const models = (histJobs || [])
      .filter(j => j.status === "Completed" && j.metrics)
      .map(j => ({
        name:         j.name,
        modelKey:     j.modelKey,
        kind:         j.kind,
        completedAt:  j.endedAt,
        durationSec:  j.durationSec,
        instance:     j.instance,
        costUsdEstimate: j.costUsdEstimate,
        modelDataS3:  j.modelDataS3,
        mAP50:        j.metrics?.mAP50          ?? null,
        mAP:          j.metrics?.["mAP50-95"]   ?? null,
        precision:    j.metrics?.precision      ?? null,
        recall:       j.metrics?.recall         ?? null,
        isCurrent:    !!(currentS3 && j.modelDataS3 && j.modelDataS3 === currentS3) || j.isCurrent,
        isPromoted:   j.isCurrent,
      }))
      .sort((a, b) => new Date(a.completedAt) - new Date(b.completedAt));

    res.json({
      filesScanned: pick.length, recordsParsed: records.length,
      window: series.length ? { from: series[0].hour, to: series[series.length - 1].hour } : null,
      series, drift,
      models,
      currentEndpoint,
      best,
    });
  } catch (err) {
    res.status(500).json({ error: err.name, message: err.message });
  }
});

export default router;
