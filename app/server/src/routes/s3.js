// S3 browser: GET /api/s3?prefix=foo/
//   Returns the prefixes and objects directly under `prefix` (one level deep,
//   like a folder listing). prefix may be empty for the bucket root.

import { Router } from "express";
import { ListObjectsV2Command } from "@aws-sdk/client-s3";
import { config } from "../config.js";
import { s3Client } from "../aws.js";

const router = Router();

router.get("/", async (req, res) => {
  const prefix = String(req.query.prefix || "");
  try {
    const r = await s3Client.send(new ListObjectsV2Command({
      Bucket: config.bucket, Prefix: prefix, Delimiter: "/", MaxKeys: 1000,
    }));
    const folders = (r.CommonPrefixes || []).map(p => p.Prefix);
    const files   = (r.Contents || [])
      .filter(o => o.Key !== prefix)   // hide marker
      .map(o => ({ key: o.Key, size: o.Size, lastModified: o.LastModified }));
    res.json({ bucket: config.bucket, prefix, folders, files });
  } catch (err) {
    res.status(500).json({ error: err.name, message: err.message });
  }
});

export default router;
