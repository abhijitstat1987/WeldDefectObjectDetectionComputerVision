// Model aliases route: keep a single S3-backed JSON map from training-job
// name → friendly name. Survives EC2 restarts and is shared across all UI
// sessions.
//
//   GET    /api/aliases                → { aliases: { "<jobName>": { name, updatedAt } } }
//   PUT    /api/aliases/:jobName       body { name }   → save/overwrite
//   DELETE /api/aliases/:jobName                       → remove
//
// Storage key:  <prefix_models>__meta/aliases.json   (one JSON document).
// In-process cache invalidated on every write so successive reads are O(1).

import { Router } from "express";
import { GetObjectCommand, PutObjectCommand } from "@aws-sdk/client-s3";

import { config } from "../config.js";
import { s3Client } from "../aws.js";

const router = Router();

const PREFIX = (config.prefixes?.models || "models/").replace(/\/?$/, "/");
const ALIASES_KEY = `${PREFIX}__meta/aliases.json`;

let _cache = null;        // { aliases: { jobName: { name, updatedAt } } }
let _cacheLoadedAt = 0;
const CACHE_TTL_MS = 30 * 1000;

async function readToString(stream) {
  const chunks = [];
  for await (const c of stream) chunks.push(c);
  return Buffer.concat(chunks).toString("utf8");
}

async function loadAliases({ force = false } = {}) {
  if (!force && _cache && Date.now() - _cacheLoadedAt < CACHE_TTL_MS) return _cache;
  try {
    const r = await s3Client.send(new GetObjectCommand({
      Bucket: config.bucket, Key: ALIASES_KEY,
    }));
    const body = await readToString(r.Body);
    const parsed = JSON.parse(body);
    _cache = (parsed && typeof parsed === "object" && parsed.aliases) ? parsed : { aliases: {} };
  } catch (err) {
    if (err.name === "NoSuchKey" || err.$metadata?.httpStatusCode === 404) {
      _cache = { aliases: {} };
    } else {
      throw err;
    }
  }
  _cacheLoadedAt = Date.now();
  return _cache;
}

async function saveAliases(doc) {
  await s3Client.send(new PutObjectCommand({
    Bucket:      config.bucket,
    Key:         ALIASES_KEY,
    Body:        JSON.stringify(doc, null, 2),
    ContentType: "application/json",
  }));
  _cache = doc;
  _cacheLoadedAt = Date.now();
}

// Convenience helpers for other routes
export async function getAliasMap() {
  const doc = await loadAliases();
  const flat = {};
  for (const [k, v] of Object.entries(doc.aliases || {})) {
    flat[k] = (v && typeof v === "object") ? v.name : String(v);
  }
  return flat;
}

export async function getAlias(jobName) {
  const map = await getAliasMap();
  return map[jobName] || null;
}

// ---------------- routes ----------------
router.get("/", async (_req, res) => {
  try {
    const doc = await loadAliases();
    res.json({ aliases: doc.aliases || {} });
  } catch (err) {
    res.status(500).json({ error: err.name, message: err.message });
  }
});

router.put("/:jobName", async (req, res) => {
  const jobName = String(req.params.jobName || "").trim();
  if (!jobName) return res.status(400).json({ error: "jobName required" });
  const name = String(req.body?.name ?? "").trim();
  if (!name) return res.status(400).json({ error: "name required (non-empty string)" });
  if (name.length > 80) return res.status(400).json({ error: "name too long (max 80 chars)" });
  try {
    const doc = await loadAliases({ force: true });
    doc.aliases = doc.aliases || {};
    doc.aliases[jobName] = { name, updatedAt: new Date().toISOString() };
    await saveAliases(doc);
    res.json({ jobName, alias: doc.aliases[jobName] });
  } catch (err) {
    res.status(500).json({ error: err.name, message: err.message });
  }
});

router.delete("/:jobName", async (req, res) => {
  const jobName = String(req.params.jobName || "").trim();
  if (!jobName) return res.status(400).json({ error: "jobName required" });
  try {
    const doc = await loadAliases({ force: true });
    doc.aliases = doc.aliases || {};
    if (doc.aliases[jobName]) {
      delete doc.aliases[jobName];
      await saveAliases(doc);
    }
    res.json({ jobName, removed: true });
  } catch (err) {
    res.status(500).json({ error: err.name, message: err.message });
  }
});

export default router;
