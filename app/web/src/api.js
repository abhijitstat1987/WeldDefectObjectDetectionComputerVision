// Thin axios wrapper. Vite proxies /api/* to the Express backend.
import axios from "axios";

export const api = axios.create({ baseURL: "/api", timeout: 60_000 });

// ---- Reads ------------------------------------------------------------------
export const fetchStatus    = () => api.get("/status").then(r => r.data);
export const fetchHealth    = (hours = 24)   => api.get(`/health?hours=${hours}`).then(r => r.data);
export const fetchCapture   = (sample)       => api.get("/capture",   { params: sample ? { sample } : {} }).then(r => r.data);
export const fetchJobs      = (limit = 20)   => api.get(`/jobs?limit=${limit}`).then(r => r.data);
export const fetchCost      = (days = 7)     => api.get(`/cost?days=${days}`).then(r => r.data);
export const fetchDrift     = (maxFiles=30)  => api.get(`/drift?maxFiles=${maxFiles}`).then(r => r.data);
export const fetchTraining     = ()          => api.get("/training").then(r => r.data);
export const fetchTrainingJob  = (job)       => api.get(`/training/${encodeURIComponent(job)}`).then(r => r.data);
export const fetchScreen       = (limit=30)  => api.get(`/screen?limit=${limit}`).then(r => r.data);
export const fetchScreenJob    = (job, tail=120) => api.get(`/screen/${encodeURIComponent(job)}?tail=${tail}`).then(r => r.data);
export const fetchS3        = (prefix = "")  => api.get(`/s3?prefix=${encodeURIComponent(prefix)}`).then(r => r.data);
export const fetchMetric    = (metric, hours = 24) =>
  api.get(`/metrics?metric=${metric}&hours=${hours}`).then(r => r.data);

// ---- Docs (downloadable PDFs) ----------------------------------------------
export const fetchDocs = () => api.get("/docs").then(r => r.data);
// URL to use directly in an <a download> link. baseURL is /api.
export const docDownloadUrl = (name) => `/api/docs/${encodeURIComponent(name)}`;

// ---- Deploy mutations + polling --------------------------------------------
export const fetchDeployJobs = ()    => api.get("/deploy/jobs").then(r => r.data);
export const fetchDeployJob  = (id)  => api.get(`/deploy/jobs/${id}`).then(r => r.data);
export const postDeploy      = (jobName, enableCapture = true) =>
  api.post("/deploy", { jobName, enableCapture }).then(r => r.data);

// ---- Launch (UI-driven training + endpoint deploy from artifact) -----------
export const postLaunch        = (body)        => api.post("/launch", body).then(r => r.data);
export const fetchLaunchQueue  = ()            => api.get("/launch/queue").then(r => r.data);
export const postLaunchStop    = (jobName)     => api.post(`/launch/stop/${encodeURIComponent(jobName)}`).then(r => r.data);
export const postLaunchClearQueue = ()         => api.post("/launch/queue/clear").then(r => r.data);
export const postDeployArtifact = (body)       => api.post("/launch/deploy", body).then(r => r.data);

// ---- Validation (auto/manual + best-model pointer) ------------------------
export const fetchTestSet      = ()            => api.get("/validate/test-set").then(r => r.data);
export const postValidationRun = (body)        => api.post("/validate/run", body).then(r => r.data);
export const fetchValidationRun = (id)         => api.get(`/validate/runs/${id}`).then(r => r.data);
export const fetchValidationRuns = ()          => api.get("/validate/runs").then(r => r.data);
export const postValidationPredict = (body)    => api.post("/validate/predict", body).then(r => r.data);
export const fetchBestModel    = ()            => api.get("/validate/best-model").then(r => r.data);
export const postBestModel     = (body)        => api.post("/validate/best-model", body).then(r => r.data);
export const validateImageUrl  = (key)         => `/api/validate/image?key=${encodeURIComponent(key)}`;

// ---- Model aliases (friendly names) ----------------------------------------
export const fetchAliases  = ()                  => api.get("/aliases").then(r => r.data);
export const saveAlias     = (jobName, name)     =>
  api.put(`/aliases/${encodeURIComponent(jobName)}`, { name }).then(r => r.data);
export const deleteAlias   = (jobName)           =>
  api.delete(`/aliases/${encodeURIComponent(jobName)}`).then(r => r.data);

// ---- Inference --------------------------------------------------------------
export async function runInference(file, opts = {}) {
  // POST as application/json with base64-encoded image.
  // (Multipart uploads are commonly blocked by corporate DLP proxies; JSON
  // bodies usually pass through.)
  const buf   = await file.arrayBuffer();
  const bytes = new Uint8Array(buf);
  let binary  = "";
  const CHUNK = 0x8000;
  for (let i = 0; i < bytes.length; i += CHUNK) {
    binary += String.fromCharCode.apply(null, bytes.subarray(i, i + CHUNK));
  }
  const imageBase64 = btoa(binary);
  const contentType = file.type === "image/png" ? "image/png" : "image/jpeg";
  const body = { imageBase64, contentType };
  if (typeof opts.conf === "number") body.conf = opts.conf;
  if (typeof opts.iou  === "number") body.iou  = opts.iou;
  const r = await api.post("/inference", body);
  return r.data;
}


