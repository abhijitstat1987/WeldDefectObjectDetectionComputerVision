// Express bootstrap. Mounts all /api/* routes.
import path from "node:path";
import url from "node:url";
import fs from "node:fs";
import express from "express";
import cors from "cors";

import { config } from "./config.js";

import inferenceRoute from "./routes/inference.js";
import healthRoute    from "./routes/health.js";
import captureRoute   from "./routes/capture.js";
import jobsRoute      from "./routes/jobs.js";
import costRoute      from "./routes/cost.js";
import driftRoute     from "./routes/drift.js";
import trainingRoute  from "./routes/training.js";
import screenRoute    from "./routes/screen.js";
import s3Route        from "./routes/s3.js";
import metricsRoute   from "./routes/metrics.js";
import deployRoute    from "./routes/deploy.js";
import docsRoute      from "./routes/docs.js";
import launchRoute    from "./routes/launch.js";
import validateRoute  from "./routes/validate.js";
import aliasesRoute  from "./routes/aliases.js";

const __filename = url.fileURLToPath(import.meta.url);
const __dirname  = path.dirname(__filename);

const app = express();
const PORT = parseInt(process.env.APP_SERVER_PORT || "5174", 10);

app.use(cors());
app.use(express.json({ limit: "20mb" }));

// ---- Optional HTTP Basic Auth ------------------------------------------------
// Activated when APP_BASIC_AUTH_USER + APP_BASIC_AUTH_PASS are present.
// Local dev leaves them unset and the gate is a no-op. Constant-time compare
// to avoid trivial timing leaks.
import crypto from "node:crypto";
const BA_USER = process.env.APP_BASIC_AUTH_USER || "";
const BA_PASS = process.env.APP_BASIC_AUTH_PASS || "";
if (BA_USER && BA_PASS) {
  const expected = Buffer.from(`${BA_USER}:${BA_PASS}`);
  app.use((req, res, next) => {
    const hdr = req.headers.authorization || "";
    if (!hdr.startsWith("Basic ")) {
      res.set("WWW-Authenticate", 'Basic realm="Weld Defect Ops"');
      return res.status(401).send("Auth required");
    }
    const got = Buffer.from(hdr.slice(6), "base64");
    const ok  = got.length === expected.length &&
                crypto.timingSafeEqual(got, expected);
    if (!ok) {
      res.set("WWW-Authenticate", 'Basic realm="Weld Defect Ops"');
      return res.status(401).send("Forbidden");
    }
    next();
  });
  console.log("[ops-server] Basic Auth ENABLED");
}

// /api/status -- cheap health check + config echo (no AWS calls)
app.get("/api/status", (req, res) => {
  res.json({
    ok:           true,
    serverTime:   new Date().toISOString(),
    region:       config.region,
    account:      config.account,
    bucket:       config.bucket,
    endpoint:     config.endpointName,
    classes:      config.classes,
    prefixes:     config.prefixes,
  });
});

app.use("/api/inference", inferenceRoute);
app.use("/api/health",    healthRoute);
app.use("/api/capture",   captureRoute);
app.use("/api/jobs",      jobsRoute);
app.use("/api/cost",      costRoute);
app.use("/api/drift",     driftRoute);
app.use("/api/training",  trainingRoute);
app.use("/api/screen",    screenRoute);
app.use("/api/s3",        s3Route);
app.use("/api/metrics",   metricsRoute);
app.use("/api/deploy",    deployRoute);
app.use("/api/docs",      docsRoute);
app.use("/api/launch",    launchRoute);
app.use("/api/validate",  validateRoute);
app.use("/api/aliases",  aliasesRoute);

// ---- Static frontend (production) -------------------------------------------
// In dev the Vite dev server hosts the React app; in prod we serve the built
// assets from ../../web/dist. If the directory doesn't exist (e.g. local
// `node src/index.js` without a build), this is a no-op.
const WEB_DIST = path.resolve(__dirname, "..", "..", "web", "dist");
if (fs.existsSync(WEB_DIST)) {
  app.use(express.static(WEB_DIST));
  // SPA fallback: any non-/api GET returns index.html
  app.get(/^(?!\/api).*/, (req, res) => {
    res.sendFile(path.join(WEB_DIST, "index.html"));
  });
  console.log(`[ops-server] serving static assets from ${WEB_DIST}`);
}

app.use((err, req, res, next) => {
  console.error("Unhandled error:", err);
  res.status(500).json({ error: err.name || "Error", message: err.message || String(err) });
});

app.listen(PORT, () => {
  console.log(`[ops-server] listening on http://localhost:${PORT}`);
  console.log(`[ops-server] region=${config.region} bucket=${config.bucket} endpoint=${config.endpointName}`);
});
