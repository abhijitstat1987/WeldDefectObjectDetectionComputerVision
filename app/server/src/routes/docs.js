// Docs route: GET /api/docs            -> list of downloadable PDFs
//             GET /api/docs/:name      -> stream the PDF as an attachment
//
// Only files in the WHITELIST below are servable. Files are resolved relative
// to <repo>/docs/ (../../../docs from this file). When deployed, the
// hot-reload bundler ships the PDFs into /opt/weld-app/docs/.
import path from "node:path";
import url from "node:url";
import fs from "node:fs";
import { Router } from "express";

const __filename = url.fileURLToPath(import.meta.url);
const __dirname  = path.dirname(__filename);

// __dirname = <root>/app/server/src/routes  -> go up 4 to reach <root>
const DOCS_DIR = path.resolve(__dirname, "..", "..", "..", "..", "docs");

// name -> { file, title, description, category }
const DOCS = {
  "PROJECT_OVERVIEW.pdf": {
    file:        "PROJECT_OVERVIEW.pdf",
    title:       "Project Overview",
    description: "Scope, deliverables, success criteria & team — for sponsors / PMs.",
    category:    "project",
  },
  "ARCHITECTURE.pdf": {
    file:        "ARCHITECTURE.pdf",
    title:       "End-to-End Technical Documentation",
    description: "Complete architecture, training, deployment & runbook (60+ pages).",
    category:    "technical",
  },
  "DEPLOYMENT_GUIDE.pdf": {
    file:        "DEPLOYMENT_GUIDE.pdf",
    title:       "Deployment Guide — New AWS Account",
    description: "Bootstrap the entire stack on a fresh AWS account in ~3-4 hours. Re-use 90% for similar projects.",
    category:    "deployment",
  },
  "GUIDELINES.pdf": {
    file:        "GUIDELINES.pdf",
    title:       "Project Guidelines",
    description: "Coding, security, cost & operational conventions for maintainers.",
    category:    "guidelines",
  },
  "SETUP_GUIDE.pdf": {
    file:        "SETUP_GUIDE.pdf",
    title:       "Setup Guide (quick-start)",
    description: "8-command quick-start to reproduce the stack — for new developers.",
    category:    "setup",
  },
};

const router = Router();

function fileStat(name) {
  const meta = DOCS[name];
  if (!meta) return null;
  const full = path.join(DOCS_DIR, meta.file);
  if (!fs.existsSync(full)) return null;
  return { full, size: fs.statSync(full).size, ...meta };
}

// GET /api/docs  -> { docs: [...] }
router.get("/", (req, res) => {
  const out = Object.keys(DOCS).map(name => {
    const s = fileStat(name);
    return {
      name,
      title:        DOCS[name].title,
      description:  DOCS[name].description,
      category:     DOCS[name].category,
      available:    Boolean(s),
      sizeBytes:    s ? s.size : 0,
      url:          `/api/docs/${name}`,
    };
  });
  res.json({ docs: out, baseDir: DOCS_DIR });
});

// GET /api/docs/:name  -> attachment stream
router.get("/:name", (req, res) => {
  const name = req.params.name;
  // Reject anything not in the whitelist (also blocks path traversal).
  if (!Object.prototype.hasOwnProperty.call(DOCS, name)) {
    return res.status(404).json({ error: "NotFound", message: `Unknown doc: ${name}` });
  }
  const s = fileStat(name);
  if (!s) {
    return res.status(404).json({
      error:   "FileMissing",
      message: `${name} has not been generated yet. Run: python -m docs.generate_architecture_pdf`,
      lookedIn: DOCS_DIR,
    });
  }
  res.setHeader("Content-Type", "application/pdf");
  res.setHeader("Content-Disposition", `attachment; filename="${name}"`);
  res.setHeader("Content-Length", String(s.size));
  fs.createReadStream(s.full).pipe(res);
});

export default router;
