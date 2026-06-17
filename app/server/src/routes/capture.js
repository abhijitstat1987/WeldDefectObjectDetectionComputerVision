// Data-capture route: GET /api/capture
// Lists JSONL files written under s3://<bucket>/<prefix_monitoring>/data-capture/
// Returns counts/sizes by day. ?sample=<key> returns the parsed first record
// of that capture file (useful for proving end-to-end capture works).
import { Router } from "express";
import {
  ListObjectsV2Command,
  GetObjectCommand,
} from "@aws-sdk/client-s3";

import { config } from "../config.js";
import { s3Client } from "../aws.js";

const router = Router();

async function listAll(bucket, prefix) {
  const out = [];
  let token;
  do {
    const r = await s3Client.send(new ListObjectsV2Command({
      Bucket: bucket, Prefix: prefix, ContinuationToken: token, MaxKeys: 1000,
    }));
    for (const o of r.Contents || []) out.push(o);
    token = r.IsTruncated ? r.NextContinuationToken : undefined;
  } while (token);
  return out;
}

async function readStreamToString(stream) {
  const chunks = [];
  for await (const c of stream) chunks.push(c);
  return Buffer.concat(chunks).toString("utf8");
}

router.get("/", async (req, res) => {
  if (!config.bucket) return res.status(500).json({ error: "S3 bucket not configured" });
  const prefix = `${config.prefixes.monitoring}data-capture/`;

  try {
    if (req.query.sample) {
      const r = await s3Client.send(new GetObjectCommand({
        Bucket: config.bucket, Key: String(req.query.sample),
      }));
      const text = await readStreamToString(r.Body);
      const firstLine = text.split("\n").find(l => l.trim().length > 0) || "";
      let parsed = null;
      try { parsed = JSON.parse(firstLine); } catch {}
      return res.json({ key: req.query.sample, bytes: text.length, firstRecord: parsed, rawFirstLine: firstLine.slice(0, 4000) });
    }

    const objects = await listAll(config.bucket, prefix);
    const byDay   = new Map();
    let total = 0, bytes = 0;
    for (const o of objects) {
      if (!o.Key?.endsWith(".jsonl")) continue;
      total += 1;
      bytes += o.Size || 0;
      const day = (o.LastModified?.toISOString() || "").slice(0, 10);
      const prev = byDay.get(day) || { day, count: 0, bytes: 0 };
      prev.count += 1;
      prev.bytes += o.Size || 0;
      byDay.set(day, prev);
    }
    const days = [...byDay.values()].sort((a, b) => a.day.localeCompare(b.day));
    const latest = objects
      .filter(o => o.Key?.endsWith(".jsonl"))
      .sort((a, b) => (b.LastModified?.getTime() || 0) - (a.LastModified?.getTime() || 0))
      .slice(0, 20)
      .map(o => ({ key: o.Key, size: o.Size, lastModified: o.LastModified }));

    res.json({
      bucket: config.bucket, prefix,
      summary: { totalFiles: total, totalBytes: bytes, days: days.length },
      byDay: days,
      latest,
    });
  } catch (err) {
    res.status(500).json({ error: err.name, message: err.message });
  }
});

export default router;
