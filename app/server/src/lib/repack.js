// Repack a SageMaker training-job model.tar.gz into a deploy-ready artifact.
//
// Training jobs emit a flat tar with multiple files (best.pt, last.pt,
// results.csv, weights/, ...). The SageMaker PyTorch inference DLC's
// default handler refuses to load when it finds more than one .pt file
// ("Exactly one .pth or .pt file is required ..."). To use our custom
// inference.py handler, the artifact must also embed:
//
//     best.pt
//     code/inference.py
//     code/requirements.txt
//
// This module does the repack in-process so the deploy endpoint stays fast
// (no Python spawn, no extra IAM, no extra dep on the EC2 host).
//
// Exports
// -------
//   repackModelTarGz(srcS3Uri, { modelKey, dstPrefix }): { s3Uri, sizeBytes }

import { mkdtemp, rm, copyFile, mkdir, stat } from "node:fs/promises";
import { createReadStream, createWriteStream } from "node:fs";
import { pipeline } from "node:stream/promises";
import path from "node:path";
import os from "node:os";
import { createGunzip } from "node:zlib";
import * as tar from "tar";
import { fileURLToPath } from "node:url";

import { GetObjectCommand, PutObjectCommand } from "@aws-sdk/client-s3";
import { s3Client } from "../aws.js";
import { config } from "../config.js";

const __filename = fileURLToPath(import.meta.url);
// app/server/src/lib/repack.js  →  repo root is 4 levels up
const REPO_ROOT  = path.resolve(path.dirname(__filename), "..", "..", "..", "..");
const SCRIPTS_DIR = path.join(REPO_ROOT, "scripts");

function splitS3(uri) {
  const m = /^s3:\/\/([^/]+)\/(.+)$/.exec(uri);
  if (!m) throw new Error(`Not an S3 URI: ${uri}`);
  return { bucket: m[1], key: m[2] };
}

async function downloadToFile(bucket, key, dst) {
  const r = await s3Client.send(new GetObjectCommand({ Bucket: bucket, Key: key }));
  await pipeline(r.Body, createWriteStream(dst));
}

async function uploadFile(bucket, key, src) {
  const { createReadStream: crs } = await import("node:fs");
  const stats = await stat(src);
  await s3Client.send(new PutObjectCommand({
    Bucket: bucket, Key: key,
    Body: crs(src),
    ContentLength: stats.size,
    ContentType: "application/gzip",
  }));
}

/**
 * Repack a training-job model.tar.gz so SageMaker's pytorch-inference DLC
 * can load it with our custom inference.py.
 *
 * @param {string} srcS3Uri  s3://bucket/.../model.tar.gz  (training output)
 * @param {object} opts
 * @param {string} opts.modelKey   for logging only
 * @param {string} [opts.dstPrefix]  defaults to `<prefix_models>/deploy`
 * @returns {Promise<{s3Uri:string, sizeBytes:number}>}
 */
export async function repackModelTarGz(srcS3Uri, { modelKey, dstPrefix } = {}) {
  const { bucket, key } = splitS3(srcS3Uri);
  const handlerSrc = path.join(SCRIPTS_DIR, "inference.py");
  const reqsSrc    = path.join(SCRIPTS_DIR, "requirements-inference.txt");

  await stat(handlerSrc);  // throws if missing → caller sees clear error
  await stat(reqsSrc);

  const work = await mkdtemp(path.join(os.tmpdir(), "weld-repack-"));
  const srcTar = path.join(work, "model.src.tar.gz");
  const stage  = path.join(work, "stage");
  await mkdir(stage, { recursive: true });
  await mkdir(path.join(stage, "code"), { recursive: true });

  try {
    // 1) Download the original tar from S3
    await downloadToFile(bucket, key, srcTar);

    // 2) Extract only best.pt (fallback to last.pt). Skip everything else —
    //    YOLO writes results.csv, weights/*.pt, plots/* etc. which we don't
    //    need in the inference artifact and which would re-trigger the
    //    "exactly one .pt file" check.
    let foundBest = false;
    let foundLast = false;
    const lastTmp = path.join(work, "_last.pt");
    // tar v7 removed `tar.Parse`; use `tar.t` which auto-gunzips when given
    // a file path and invokes onentry for each member.  We pipe each desired
    // entry to a write stream and collect a finish-promise so the function
    // doesn't resolve until every byte is flushed.
    const writePromises = [];
    const pipeEntry = (entry, dst) => {
      const ws = createWriteStream(dst);
      writePromises.push(new Promise((resolve, reject) => {
        ws.on("finish", resolve);
        ws.on("error", reject);
        entry.on("error", reject);
      }));
      entry.pipe(ws);
    };
    await tar.t({
      file: srcTar,
      onentry(entry) {
        const name = entry.path.replace(/\\/g, "/");
        if (/(^|\/)best\.pt$/.test(name) && !foundBest) {
          foundBest = true;
          pipeEntry(entry, path.join(stage, "best.pt"));
        } else if (/(^|\/)last\.pt$/.test(name) && !foundLast) {
          foundLast = true;
          pipeEntry(entry, lastTmp);
        } else {
          entry.resume();  // drain
        }
      },
    });
    await Promise.all(writePromises);

    if (!foundBest) {
      if (!foundLast) {
        throw new Error(`No best.pt or last.pt found inside ${srcS3Uri}`);
      }
      // Promote last.pt → best.pt so our inference.py can find it
      await copyFile(lastTmp, path.join(stage, "best.pt"));
    }

    // 3) Add code/inference.py + code/requirements.txt
    await copyFile(handlerSrc, path.join(stage, "code", "inference.py"));
    await copyFile(reqsSrc,    path.join(stage, "code", "requirements.txt"));

    // 4) Build new tar.gz
    const outTar = path.join(work, "model.tar.gz");
    await tar.create(
      { gzip: true, cwd: stage, file: outTar, portable: true },
      ["best.pt", "code"],
    );

    // 5) Upload
    const prefix = (dstPrefix || `${(config.prefixes?.models || "models").replace(/\/$/, "")}/deploy`);
    const ts = Math.floor(Date.now() / 1000);
    const dstKey = `${prefix}/${modelKey || "model"}-${ts}/model.tar.gz`;
    await uploadFile(config.bucket, dstKey, outTar);

    const sizeBytes = (await stat(outTar)).size;
    return { s3Uri: `s3://${config.bucket}/${dstKey}`, sizeBytes };
  } finally {
    // Best-effort cleanup
    rm(work, { recursive: true, force: true }).catch(() => {});
  }
}
