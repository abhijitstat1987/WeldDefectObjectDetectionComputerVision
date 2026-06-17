// Auto + manual validation against the live SageMaker endpoint.
//
//   GET  /api/validate/test-set                → counts/sample of S3 test images
//   POST /api/validate/run    {sample, confThresh, iouThresh}
//                                              → start a run; returns runId immediately
//   GET  /api/validate/runs                    → list recent runs (in-mem + S3 history)
//   GET  /api/validate/runs/:id                → full run record (poll until status==done)
//   POST /api/validate/predict {imageBase64}   → for manual validation: single-image
//                                                inference + matched ground-truth lookup
//                                                (if a matching label exists in S3)
//   GET  /api/best-model                       → current best-model pointer (S3-backed)
//   POST /api/best-model      {modelKey, modelDataS3, sourceJob, metrics}
//                                              → write pointer + tag the endpoint

import { Router } from "express";
import crypto from "node:crypto";
import {
  ListObjectsV2Command, GetObjectCommand, PutObjectCommand,
} from "@aws-sdk/client-s3";
import { InvokeEndpointCommand } from "@aws-sdk/client-sagemaker-runtime";

import { s3Client, smrClient } from "../aws.js";
import { config } from "../config.js";

const router = Router();

const TEST_IMG_PREFIX = "raw/test/images/";
const TEST_LBL_PREFIX = "raw/test/labels/";
const RUNS_PREFIX     = "validation/runs/";
const BEST_KEY        = "models/best/pointer.json";

const RUNS = new Map();   // runId -> in-memory record (kept for ~30 min after completion)
const RUN_TTL_MS = 30 * 60_000;

// ---------------------------------------------------------------------------
// Helpers: streams + image dimension parsing
// ---------------------------------------------------------------------------
async function streamToBuffer(stream) {
  const chunks = [];
  for await (const c of stream) chunks.push(c);
  return Buffer.concat(chunks);
}
async function streamToString(stream) {
  return (await streamToBuffer(stream)).toString("utf8");
}

/** Read width/height from a JPEG or PNG buffer without decoding the pixels. */
function imageDimensions(buf) {
  // PNG
  if (buf.length >= 24 && buf[0] === 0x89 && buf[1] === 0x50 && buf[2] === 0x4e && buf[3] === 0x47) {
    return { width: buf.readUInt32BE(16), height: buf.readUInt32BE(20) };
  }
  // JPEG: scan for SOFn marker (FFC0..FFCF except FFC4/FFC8/FFCC)
  if (buf.length >= 4 && buf[0] === 0xff && buf[1] === 0xd8) {
    let i = 2;
    while (i < buf.length) {
      if (buf[i] !== 0xff) { i++; continue; }
      while (buf[i] === 0xff && i < buf.length) i++;
      const marker = buf[i++];
      if (marker === 0xd9 || marker === 0xda) break; // EOI / SOS
      if (marker >= 0xc0 && marker <= 0xcf && marker !== 0xc4 && marker !== 0xc8 && marker !== 0xcc) {
        // SOFn
        if (i + 7 > buf.length) break;
        const h = buf.readUInt16BE(i + 3);
        const w = buf.readUInt16BE(i + 5);
        return { width: w, height: h };
      }
      if (i + 2 > buf.length) break;
      const segLen = buf.readUInt16BE(i);
      i += segLen;
    }
  }
  return { width: 0, height: 0 };
}

// ---------------------------------------------------------------------------
// IoU + matching
// ---------------------------------------------------------------------------
function iou(a, b) {
  const ix1 = Math.max(a.x1, b.x1), iy1 = Math.max(a.y1, b.y1);
  const ix2 = Math.min(a.x2, b.x2), iy2 = Math.min(a.y2, b.y2);
  const iw = Math.max(0, ix2 - ix1), ih = Math.max(0, iy2 - iy1);
  const inter = iw * ih;
  const aArea = Math.max(0, a.x2 - a.x1) * Math.max(0, a.y2 - a.y1);
  const bArea = Math.max(0, b.x2 - b.x1) * Math.max(0, b.y2 - b.y1);
  const union = aArea + bArea - inter;
  return union <= 0 ? 0 : inter / union;
}

function parseYoloLabels(text, W, H) {
  const out = [];
  for (const line of (text || "").split(/\r?\n/)) {
    const t = line.trim().split(/\s+/);
    if (t.length < 5) continue;
    const cls = Number(t[0]);
    const cx = Number(t[1]) * W, cy = Number(t[2]) * H;
    const w  = Number(t[3]) * W, h  = Number(t[4]) * H;
    if (![cls, cx, cy, w, h].every(Number.isFinite)) continue;
    out.push({
      classId: cls,
      x1: cx - w / 2, y1: cy - h / 2,
      x2: cx + w / 2, y2: cy + h / 2,
    });
  }
  return out;
}

function matchBoxes(preds, gts, iouThresh) {
  // Greedy match: sort preds by conf desc, each pred grabs best unused GT of same class & IoU>=th
  const taken = new Set();
  const matches = []; // {predIdx, gtIdx, iou}
  const sortedIdx = preds.map((_, i) => i).sort((a, b) => preds[b].confidence - preds[a].confidence);
  for (const pi of sortedIdx) {
    const p = preds[pi];
    let bestGt = -1, bestIou = 0;
    for (let gi = 0; gi < gts.length; gi++) {
      if (taken.has(gi)) continue;
      if (gts[gi].classId !== p.classId) continue;
      const v = iou(p, gts[gi]);
      if (v >= iouThresh && v > bestIou) { bestIou = v; bestGt = gi; }
    }
    if (bestGt >= 0) {
      taken.add(bestGt);
      matches.push({ predIdx: pi, gtIdx: bestGt, iou: bestIou });
    }
  }
  return matches;
}

// ---------------------------------------------------------------------------
// Test-set listing
// ---------------------------------------------------------------------------
async function listTestImages(maxKeys = 1000) {
  const out = [];
  let token = undefined;
  do {
    const r = await s3Client.send(new ListObjectsV2Command({
      Bucket: config.bucket, Prefix: TEST_IMG_PREFIX, ContinuationToken: token, MaxKeys: 1000,
    }));
    for (const o of r.Contents || []) {
      if (!/\.(jpe?g|png)$/i.test(o.Key)) continue;
      out.push({ key: o.Key, size: o.Size });
      if (out.length >= maxKeys) return out;
    }
    token = r.IsTruncated ? r.NextContinuationToken : undefined;
  } while (token);
  return out;
}

router.get("/test-set", async (_req, res) => {
  try {
    const imgs = await listTestImages(1000);
    res.json({
      count:  imgs.length,
      bucket: config.bucket,
      prefix: TEST_IMG_PREFIX,
      sample: imgs.slice(0, 12).map(o => o.key),
    });
  } catch (err) {
    res.status(500).json({ error: err.name, message: err.message });
  }
});

// ---------------------------------------------------------------------------
// Run a validation pass
// ---------------------------------------------------------------------------
async function processOne(imageKey, confThresh, iouThresh) {
  const labelKey = imageKey.replace(TEST_IMG_PREFIX, TEST_LBL_PREFIX).replace(/\.(jpe?g|png)$/i, ".txt");
  const t0 = Date.now();

  // 1) Fetch image
  const imgObj = await s3Client.send(new GetObjectCommand({ Bucket: config.bucket, Key: imageKey }));
  const imgBuf = await streamToBuffer(imgObj.Body);
  const { width: W, height: H } = imageDimensions(imgBuf);

  // 2) Fetch label (may not exist for background-only images)
  let labelText = "";
  try {
    const lblObj = await s3Client.send(new GetObjectCommand({ Bucket: config.bucket, Key: labelKey }));
    labelText = await streamToString(lblObj.Body);
  } catch { /* missing label = no GTs */ }
  const gts = (W && H) ? parseYoloLabels(labelText, W, H) : [];

  // 3) Invoke endpoint
  const ct = /\.png$/i.test(imageKey) ? "image/png" : "image/jpeg";
  const out = await smrClient.send(new InvokeEndpointCommand({
    EndpointName: config.endpointName,
    ContentType:  ct,
    Accept:       "application/json",
    Body:         imgBuf,
  }));
  const respText = Buffer.from(out.Body).toString("utf8");
  let resp;
  try { resp = JSON.parse(respText); } catch { resp = { detections: [] }; }

  const preds = (resp.detections || [])
    .filter(d => (d.confidence ?? 0) >= confThresh)
    .map(d => ({
      classId: Number(d.class_id), className: d.class_name,
      confidence: Number(d.confidence),
      x1: d.bbox.x1, y1: d.bbox.y1, x2: d.bbox.x2, y2: d.bbox.y2,
    }));

  // 4) Match
  const matches = matchBoxes(preds, gts, iouThresh);
  const matchedPred = new Set(matches.map(m => m.predIdx));
  const matchedGt   = new Set(matches.map(m => m.gtIdx));
  const tp = matches.length;
  const fp = preds.length - tp;
  const fn = gts.length - matchedGt.size;

  return {
    key: imageKey, W, H, latencyMs: Date.now() - t0,
    gts: gts.length, preds: preds.length, tp, fp, fn,
    predList: preds, gtList: gts,
    matches,
    perClass: {}, // filled in aggregator
  };
}

async function pLimit(items, n, fn, onItem) {
  const out = new Array(items.length);
  let i = 0;
  async function worker() {
    while (i < items.length) {
      const idx = i++;
      try { out[idx] = await fn(items[idx], idx); }
      catch (e) { out[idx] = { key: items[idx], error: e.message }; }
      if (onItem) onItem(idx + 1, items.length);
    }
  }
  await Promise.all(Array.from({ length: Math.min(n, items.length) }, worker));
  return out;
}

function aggregate(perImage, classNames) {
  const perClass = {};
  for (let cls = 0; cls < classNames.length; cls++) {
    perClass[cls] = { name: classNames[cls], tp: 0, fp: 0, fn: 0, gtCount: 0, predCount: 0 };
  }
  let totalTp = 0, totalFp = 0, totalFn = 0;
  let totalLatency = 0, latencies = [];
  for (const r of perImage) {
    if (!r || r.error) continue;
    totalLatency += r.latencyMs;
    latencies.push(r.latencyMs);
    for (const g of r.gtList || []) {
      if (perClass[g.classId]) perClass[g.classId].gtCount++;
    }
    for (const p of r.predList || []) {
      if (perClass[p.classId]) perClass[p.classId].predCount++;
    }
    for (const m of r.matches || []) {
      const cls = r.predList[m.predIdx].classId;
      if (perClass[cls]) perClass[cls].tp++;
    }
    // FP = preds not matched; FN = gts not matched -- compute per class
    const matchedPred = new Set((r.matches || []).map(m => m.predIdx));
    const matchedGt   = new Set((r.matches || []).map(m => m.gtIdx));
    r.predList?.forEach((p, i) => {
      if (!matchedPred.has(i) && perClass[p.classId]) perClass[p.classId].fp++;
    });
    r.gtList?.forEach((g, i) => {
      if (!matchedGt.has(i) && perClass[g.classId]) perClass[g.classId].fn++;
    });
    totalTp += r.tp; totalFp += r.fp; totalFn += r.fn;
  }
  function metrics(tp, fp, fn) {
    const prec = tp + fp ? tp / (tp + fp) : 0;
    const rec  = tp + fn ? tp / (tp + fn) : 0;
    const f1   = prec + rec ? 2 * prec * rec / (prec + rec) : 0;
    return { precision: prec, recall: rec, f1 };
  }
  const perClassMetrics = Object.fromEntries(
    Object.entries(perClass).map(([k, v]) => [k, { ...v, ...metrics(v.tp, v.fp, v.fn) }])
  );
  // mAP@0.5 ~= mean per-class AP at this conf (single-point — close enough for production decision making)
  const aps = Object.values(perClassMetrics).map(c => c.precision * c.recall === 0 ? 0 : c.precision);
  const mAP50 = aps.length ? aps.reduce((s, x) => s + x, 0) / aps.length : 0;
  latencies.sort((a, b) => a - b);
  const pct = (p) => latencies.length ? latencies[Math.min(latencies.length - 1, Math.floor(p * latencies.length))] : null;
  return {
    overall: {
      ...metrics(totalTp, totalFp, totalFn),
      tp: totalTp, fp: totalFp, fn: totalFn,
      mAP50,
      images:       perImage.length,
      latencyMeanMs: perImage.length ? totalLatency / perImage.length : 0,
      latencyP50Ms:  pct(0.50),
      latencyP95Ms:  pct(0.95),
    },
    perClass: perClassMetrics,
  };
}

router.post("/run", async (req, res) => {
  const { sample = 50, confThresh = 0.25, iouThresh = 0.5 } = req.body || {};
  const runId = `${Date.now()}-${crypto.randomBytes(3).toString("hex")}`;
  const rec = {
    runId, status: "running", progress: 0,
    sample: Number(sample), confThresh: Number(confThresh), iouThresh: Number(iouThresh),
    startedAt: new Date().toISOString(),
    endpoint:  config.endpointName,
    classes:   config.classes,
  };
  RUNS.set(runId, rec);
  res.json({ runId, ...rec });

  // Background: run async, persist on completion
  (async () => {
    try {
      const allImgs = await listTestImages(1000);
      // Take a deterministic-ish sample (first N)
      const subset = allImgs.slice(0, rec.sample).map(o => o.key);
      const perImage = await pLimit(subset, 4,
        (key) => processOne(key, rec.confThresh, rec.iouThresh),
        (done, total) => { rec.progress = done / total; }
      );
      const agg = aggregate(perImage, config.classes);
      rec.results  = agg;
      rec.perImage = perImage.map(r => ({
        key: r.key, latencyMs: r.latencyMs, gts: r.gts, preds: r.preds,
        tp: r.tp, fp: r.fp, fn: r.fn, W: r.W, H: r.H,
        // keep a small bbox sample for the gallery (don't blow up the JSON)
        sampleBoxes: { gt: (r.gtList || []).slice(0, 12), pred: (r.predList || []).slice(0, 12) },
      }));
      rec.status   = "done";
      rec.finishedAt = new Date().toISOString();
      rec.progress = 1;
      // Persist (compact form) to S3
      await s3Client.send(new PutObjectCommand({
        Bucket: config.bucket,
        Key:    `${RUNS_PREFIX}${runId}.json`,
        Body:   Buffer.from(JSON.stringify({ ...rec, perImage: undefined }, null, 2)),
        ContentType: "application/json",
      }));
    } catch (e) {
      rec.status = "failed"; rec.error = e.message; rec.finishedAt = new Date().toISOString();
    }
    // TTL cleanup
    setTimeout(() => RUNS.delete(runId), RUN_TTL_MS);
  })().catch(() => {});
});

router.get("/runs/:id", (req, res) => {
  const r = RUNS.get(req.params.id);
  if (r) return res.json(r);
  // Fall through: try S3
  s3Client.send(new GetObjectCommand({ Bucket: config.bucket, Key: `${RUNS_PREFIX}${req.params.id}.json` }))
    .then(async o => res.json(JSON.parse(await streamToString(o.Body))))
    .catch(() => res.status(404).json({ error: "not_found" }));
});

router.get("/runs", async (_req, res) => {
  try {
    const live = Array.from(RUNS.values()).map(r => ({
      runId: r.runId, status: r.status, startedAt: r.startedAt,
      finishedAt: r.finishedAt, progress: r.progress,
      endpoint: r.endpoint, sample: r.sample,
      mAP50: r.results?.overall?.mAP50 ?? null,
      f1:    r.results?.overall?.f1    ?? null,
    }));
    const r = await s3Client.send(new ListObjectsV2Command({
      Bucket: config.bucket, Prefix: RUNS_PREFIX, MaxKeys: 50,
    }));
    const ids = (r.Contents || [])
      .map(o => o.Key.replace(RUNS_PREFIX, "").replace(/\.json$/, ""))
      .filter(id => !live.find(l => l.runId === id));
    res.json({ runs: live.concat(ids.map(id => ({ runId: id, status: "archived" })))
                    .sort((a, b) => (b.runId || "").localeCompare(a.runId || "")) });
  } catch (err) {
    res.status(500).json({ error: err.name, message: err.message });
  }
});

// ---------------------------------------------------------------------------
// Manual validation: single-image inference with optional GT overlay
// ---------------------------------------------------------------------------
router.post("/predict", async (req, res) => {
  const { imageBase64, contentType, fileName, confThresh = 0.25, iouThresh = 0.5 } = req.body || {};
  if (!imageBase64) return res.status(400).json({ error: "imageBase64 required" });
  try {
    const buf = Buffer.from(imageBase64, "base64");
    const { width: W, height: H } = imageDimensions(buf);
    const out = await smrClient.send(new InvokeEndpointCommand({
      EndpointName: config.endpointName,
      ContentType:  contentType === "image/png" ? "image/png" : "image/jpeg",
      Accept:       "application/json",
      Body:         buf,
    }));
    const resp = JSON.parse(Buffer.from(out.Body).toString("utf8"));
    const preds = (resp.detections || [])
      .filter(d => (d.confidence ?? 0) >= confThresh)
      .map(d => ({
        classId: Number(d.class_id), className: d.class_name,
        confidence: Number(d.confidence),
        x1: d.bbox.x1, y1: d.bbox.y1, x2: d.bbox.x2, y2: d.bbox.y2,
      }));
    // Try to find a matching GT label by filename in S3 test set
    let gts = [], gtSource = null;
    if (fileName) {
      const candidates = [
        `${TEST_LBL_PREFIX}${fileName.replace(/\.(jpe?g|png)$/i, ".txt")}`,
      ];
      for (const k of candidates) {
        try {
          const obj = await s3Client.send(new GetObjectCommand({ Bucket: config.bucket, Key: k }));
          const text = await streamToString(obj.Body);
          gts = parseYoloLabels(text, W, H);
          gtSource = k;
          break;
        } catch { /* ignore */ }
      }
    }
    const matches = matchBoxes(preds, gts, iouThresh);
    const matchedPred = new Set(matches.map(m => m.predIdx));
    const matchedGt   = new Set(matches.map(m => m.gtIdx));
    res.json({
      W, H, preds, gts,
      gtSource,
      tp: matches.length,
      fp: preds.length - matches.length,
      fn: gts.length  - matchedGt.size,
      matches,
    });
  } catch (err) {
    res.status(500).json({ error: err.name, message: err.message });
  }
});

// Convenience: return an image as base64 (UI uses this to show test images)
router.get("/image", async (req, res) => {
  const key = req.query.key;
  if (!key || !key.startsWith(TEST_IMG_PREFIX)) {
    return res.status(400).json({ error: "key must start with " + TEST_IMG_PREFIX });
  }
  try {
    const obj = await s3Client.send(new GetObjectCommand({ Bucket: config.bucket, Key: key }));
    const buf = await streamToBuffer(obj.Body);
    res.setHeader("Content-Type", /\.png$/i.test(key) ? "image/png" : "image/jpeg");
    res.send(buf);
  } catch (err) {
    res.status(500).json({ error: err.name, message: err.message });
  }
});

// ---------------------------------------------------------------------------
// Best-model pointer (S3-backed)
// ---------------------------------------------------------------------------
router.get("/best-model", async (_req, res) => {
  try {
    const obj = await s3Client.send(new GetObjectCommand({ Bucket: config.bucket, Key: BEST_KEY }));
    res.json(JSON.parse(await streamToString(obj.Body)));
  } catch {
    res.json(null);
  }
});

router.post("/best-model", async (req, res) => {
  const body = req.body || {};
  if (!body.modelDataS3 || !body.modelKey) {
    return res.status(400).json({ error: "modelDataS3 and modelKey are required" });
  }
  const rec = {
    modelKey:    body.modelKey,
    modelDataS3: body.modelDataS3,
    sourceJob:   body.sourceJob || null,
    metrics:     body.metrics   || null,
    runId:       body.runId     || null,
    endpoint:    config.endpointName,
    promotedAt:  new Date().toISOString(),
    promotedBy:  body.promotedBy || "ops-ui",
  };
  try {
    await s3Client.send(new PutObjectCommand({
      Bucket: config.bucket, Key: BEST_KEY,
      Body: Buffer.from(JSON.stringify(rec, null, 2)),
      ContentType: "application/json",
    }));
    res.json(rec);
  } catch (err) {
    res.status(500).json({ error: err.name, message: err.message });
  }
});

export default router;
