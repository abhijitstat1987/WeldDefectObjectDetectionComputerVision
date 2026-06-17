// Inference route: POST /api/inference
//
//   Body modes (we accept both):
//     1) JSON  { "imageBase64": "<b64>", "contentType": "image/jpeg",
//                "conf": 0.05, "iou": 0.45 }     (conf/iou optional)
//        Preferred -- application/json sneaks past corporate DLP proxies that
//        block multipart file uploads to external sites.
//     2) multipart/form-data with field "image"  (legacy / local testing)
//
// When `conf` and/or `iou` are present we forward to SageMaker as a JSON
// envelope ({"image_b64", "conf", "iou"}) so the inference handler can apply
// the per-request thresholds. Without them we keep sending raw image bytes
// (back-compat with older handlers that don't accept JSON).
//
// Returns: { latencyMs, endpoint, contentType, sizeBytes, response }
import { Router } from "express";
import multer from "multer";
import express from "express";
import { InvokeEndpointCommand } from "@aws-sdk/client-sagemaker-runtime";

import { config } from "../config.js";
import { smrClient } from "../aws.js";

const router = Router();

// Up to 15 MB raw (base64 ~= 1.33x of binary, so binary ceiling ~= 11 MB)
router.use(express.json({ limit: "15mb" }));
const upload = multer({ storage: multer.memoryStorage(), limits: { fileSize: 10 * 1024 * 1024 } });

function pickContentType(maybe) {
  return maybe === "image/png" ? "image/png" : "image/jpeg";
}

function clampThreshold(v) {
  if (v === undefined || v === null || v === "") return null;
  const n = Number(v);
  if (!Number.isFinite(n) || n <= 0 || n > 1) return null;
  return n;
}

async function invokeSagemaker(res, sageContentType, body, meta) {
  const cmd = new InvokeEndpointCommand({
    EndpointName: config.endpointName,
    ContentType:  sageContentType,
    Accept:       "application/json",
    Body:         body,
  });
  const t0 = Date.now();
  try {
    const out = await smrClient.send(cmd);
    const latencyMs = Date.now() - t0;
    const bodyOut = Buffer.from(out.Body).toString("utf8");
    let parsed;
    try { parsed = JSON.parse(bodyOut); } catch { parsed = { raw: bodyOut }; }
    res.json({
      latencyMs,
      endpoint:   config.endpointName,
      contentType: meta.imageContentType,
      sizeBytes:  meta.imageBytes,
      conf:       meta.conf,
      iou:        meta.iou,
      response:   parsed,
    });
  } catch (err) {
    res.status(500).json({ error: err.name, message: err.message });
  }
}

// JSON mode (preferred)
router.post("/", async (req, res, next) => {
  const ct = (req.headers["content-type"] || "").toLowerCase();
  if (!ct.startsWith("application/json")) return next();   // fall through to multipart
  const { imageBase64, contentType } = req.body || {};
  const conf = clampThreshold(req.body?.conf);
  const iou  = clampThreshold(req.body?.iou);
  if (!imageBase64) return res.status(400).json({ error: "imageBase64 missing" });
  // Strip any "data:image/...;base64," prefix
  const b64 = String(imageBase64).replace(/^data:[^;]+;base64,/, "");
  let buffer;
  try { buffer = Buffer.from(b64, "base64"); }
  catch { return res.status(400).json({ error: "invalid base64" }); }
  if (buffer.length === 0) return res.status(400).json({ error: "empty image" });

  const imageContentType = pickContentType(contentType);
  const meta = { imageContentType, imageBytes: buffer.length, conf, iou };

  // If the caller passed thresholds, wrap as JSON for the handler;
  // otherwise keep raw bytes (back-compat).
  if (conf !== null || iou !== null) {
    const envelope = { image_b64: b64 };
    if (conf !== null) envelope.conf = conf;
    if (iou  !== null) envelope.iou  = iou;
    return invokeSagemaker(res, "application/json", JSON.stringify(envelope), meta);
  }
  return invokeSagemaker(res, imageContentType, buffer, meta);
});

// Multipart fallback
router.post("/", upload.single("image"), async (req, res) => {
  if (!req.file) return res.status(400).json({ error: "no image uploaded (field name: image)" });
  const conf = clampThreshold(req.body?.conf);
  const iou  = clampThreshold(req.body?.iou);
  const imageContentType = pickContentType(req.file.mimetype);
  const meta = { imageContentType, imageBytes: req.file.buffer.length, conf, iou };
  if (conf !== null || iou !== null) {
    const envelope = { image_b64: req.file.buffer.toString("base64") };
    if (conf !== null) envelope.conf = conf;
    if (iou  !== null) envelope.iou  = iou;
    return invokeSagemaker(res, "application/json", JSON.stringify(envelope), meta);
  }
  return invokeSagemaker(res, imageContentType, req.file.buffer, meta);
});

export default router;


