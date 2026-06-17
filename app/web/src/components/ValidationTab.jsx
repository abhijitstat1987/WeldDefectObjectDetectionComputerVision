import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid, Legend,
} from "recharts";
import {
  CheckCircle2, XCircle, RefreshCw, Trophy, Play, Upload, Image as ImageIcon,
  ThumbsUp, ThumbsDown, Rocket, Target, AlertTriangle,
} from "lucide-react";
import {
  fetchScreen, fetchTestSet, postValidationRun, fetchValidationRun, fetchValidationRuns,
  postValidationPredict, fetchBestModel, postBestModel, postDeployArtifact,
  validateImageUrl, fetchStatus,
} from "../api";

const MODEL_COLOR = {
  yolov8n: "#34d399", yolov8s: "#6c8cff", yolov8m: "#a78bfa",
  fasterrcnn_r50: "#fbbf24", retinanet_r50: "#f87171",
};
const CLASS_COLOR = ["#f87171", "#34d399", "#fbbf24", "#6c8cff", "#a78bfa"];

const fmtPct = v => v == null ? "—" : `${(Number(v) * 100).toFixed(2)}%`;
const fmtMs  = v => v == null ? "—" : `${Math.round(v)}ms`;

// --------------------------------------------------------------------------- 
// Canvas overlay: ground truth (green) + prediction (blue/red) bboxes
// ---------------------------------------------------------------------------
function BoxOverlay({ src, W, H, preds = [], gts = [], maxW = 360 }) {
  const canvasRef = useRef(null);
  useEffect(() => {
    if (!src || !W || !H) return;
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      const c = canvasRef.current;
      if (!c) return;
      const scale = Math.min(1, maxW / W);
      c.width = W * scale; c.height = H * scale;
      const ctx = c.getContext("2d");
      ctx.drawImage(img, 0, 0, c.width, c.height);
      // GTs (green)
      ctx.lineWidth = 2; ctx.strokeStyle = "#22c55e"; ctx.font = "11px sans-serif";
      for (const g of gts) {
        const x = g.x1 * scale, y = g.y1 * scale, w = (g.x2 - g.x1) * scale, h = (g.y2 - g.y1) * scale;
        ctx.strokeRect(x, y, w, h);
        ctx.fillStyle = "#22c55e"; ctx.fillRect(x, y - 12, 50, 12);
        ctx.fillStyle = "#000"; ctx.fillText(`GT cls${g.classId}`, x + 2, y - 2);
      }
      // Preds
      for (const p of preds) {
        const x = p.x1 * scale, y = p.y1 * scale, w = (p.x2 - p.x1) * scale, h = (p.y2 - p.y1) * scale;
        ctx.strokeStyle = "#38bdf8"; ctx.strokeRect(x, y, w, h);
        ctx.fillStyle = "#38bdf8"; ctx.fillRect(x, y + h, 90, 12);
        ctx.fillStyle = "#000"; ctx.fillText(`${p.className || "c"+p.classId} ${(p.confidence*100|0)}%`, x + 2, y + h + 10);
      }
    };
    img.src = src;
  }, [src, W, H, JSON.stringify(preds), JSON.stringify(gts)]);
  return <canvas ref={canvasRef} style={{ borderRadius: 6, border: "1px solid var(--bd)", maxWidth: "100%" }} />;
}

// =============================================================================
// Best-Model card
// =============================================================================
function BestModelCard({ best, onRefresh }) {
  return (
    <div className="card">
      <div className="card-row">
        <h2 style={{ margin: 0 }}><Trophy size={16} style={{ color: "#fbbf24" }} /> Final / Best model</h2>
        <button className="btn sm" onClick={onRefresh}><RefreshCw size={11} /> Refresh</button>
      </div>
      {!best && <div className="muted" style={{ marginTop: 8 }}>
        No best model promoted yet. Run validation below, then click <b>Promote &amp; deploy</b> on a model.
      </div>}
      {best && (
        <div style={{ marginTop: 8 }}>
          <div style={{ display: "flex", gap: 12, flexWrap: "wrap" }}>
            <span className="badge" style={{ background: (MODEL_COLOR[best.modelKey] || "#38bdf8") + "22", color: MODEL_COLOR[best.modelKey] || "#38bdf8" }}>{best.modelKey}</span>
            <span className="muted" style={{ fontSize: 11 }}>Source job: <code className="inline">{best.sourceJob || "—"}</code></span>
            <span className="muted" style={{ fontSize: 11 }}>Promoted: {new Date(best.promotedAt).toLocaleString()}</span>
          </div>
          <div className="mono" style={{ fontSize: 11, color: "var(--muted)", marginTop: 4, wordBreak: "break-all" }}>{best.modelDataS3}</div>
          {best.metrics && (
            <div className="grid grid-4" style={{ marginTop: 10 }}>
              <div className="kpi"><div className="label">mAP@0.5</div><div className="value" style={{ color: "var(--good)" }}>{fmtPct(best.metrics.mAP50)}</div></div>
              <div className="kpi"><div className="label">Precision</div><div className="value">{fmtPct(best.metrics.precision)}</div></div>
              <div className="kpi"><div className="label">Recall</div><div className="value">{fmtPct(best.metrics.recall)}</div></div>
              <div className="kpi"><div className="label">F1</div><div className="value">{fmtPct(best.metrics.f1)}</div></div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

// =============================================================================
// Auto-validation panel
// =============================================================================
function AutoValidation({ best, completedJobs, onPromoted }) {
  const [testSet, setTestSet] = useState(null);
  const [sample, setSample]   = useState(50);
  const [conf, setConf]       = useState(0.25);
  const [iouT, setIouT]       = useState(0.5);
  const [runId, setRunId]     = useState(null);
  const [run, setRun]         = useState(null);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError]     = useState(null);
  const [previewKey, setPreviewKey] = useState(null);
  const [previewDetail, setPreviewDetail] = useState(null);
  const [pickedModel, setPickedModel] = useState("");

  useEffect(() => { fetchTestSet().then(setTestSet).catch(e => setError(e.message)); }, []);

  // Poll active run
  useEffect(() => {
    if (!runId) return;
    let cancelled = false;
    async function tick() {
      try {
        const r = await fetchValidationRun(runId);
        if (cancelled) return;
        setRun(r);
        if (r.status === "running") setTimeout(tick, 2000);
      } catch { if (!cancelled) setTimeout(tick, 3000); }
    }
    tick();
    return () => { cancelled = true; };
  }, [runId]);

  async function startRun() {
    setSubmitting(true); setError(null); setRun(null); setRunId(null);
    try {
      // If a different model is picked, deploy it first to the live endpoint
      if (pickedModel) {
        const job = completedJobs.find(j => j.name === pickedModel);
        if (job?.modelDataS3) {
          if (!window.confirm(`Validation runs against the LIVE endpoint. Deploy ${job.modelKey} (${job.name}) first?`)) {
            setSubmitting(false); return;
          }
          await postDeployArtifact({ modelDataS3: job.modelDataS3, modelKey: job.modelKey });
          // Endpoint update takes 2-3 min; warn the user
          alert("Endpoint update launched — may take 2-3 min to be InService before validation reflects the new model.");
        }
      }
      const r = await postValidationRun({ sample: Number(sample), confThresh: Number(conf), iouThresh: Number(iouT) });
      setRunId(r.runId);
    } catch (e) {
      setError(e.response?.data?.message || e.message);
    } finally { setSubmitting(false); }
  }

  async function showPreview(key) {
    setPreviewKey(key); setPreviewDetail(null);
    try {
      // Use the image-byte endpoint via fetch + base64
      const r = await fetch(validateImageUrl(key));
      const blob = await r.blob();
      const fr = new FileReader();
      fr.onload = async () => {
        const dataUrl = fr.result;
        const b64 = dataUrl.split(",")[1];
        const det = await postValidationPredict({
          imageBase64: b64,
          contentType: blob.type,
          fileName:    key.split("/").pop(),
          confThresh:  Number(conf),
          iouThresh:   Number(iouT),
        });
        setPreviewDetail({ ...det, src: dataUrl });
      };
      fr.readAsDataURL(blob);
    } catch (e) { setError(e.message); }
  }

  async function promote(modelDataS3, modelKey, jobName) {
    if (!run?.results?.overall) return;
    if (!window.confirm(`Promote ${modelKey} (${jobName}) to FINAL / Best model? This deploys it to the live endpoint.`)) return;
    try {
      await postDeployArtifact({ modelDataS3, modelKey });
      await postBestModel({
        modelKey, modelDataS3, sourceJob: jobName, runId: run.runId,
        metrics: run.results.overall, promotedBy: "ops-ui",
      });
      onPromoted();
      alert(`Promoted ${modelKey}. Endpoint is updating (2-3 min).`);
    } catch (e) {
      alert(`Promote failed: ${e.response?.data?.message || e.message}`);
    }
  }

  const perClassBars = useMemo(() => {
    if (!run?.results?.perClass) return [];
    return Object.entries(run.results.perClass).map(([id, c]) => ({
      name: c.name || `cls${id}`, tp: c.tp, fp: c.fp, fn: c.fn,
      precision: c.precision, recall: c.recall, f1: c.f1, gt: c.gtCount,
    }));
  }, [run]);

  return (
    <>
      {/* ---- Config ---- */}
      <div className="card">
        <h3 style={{ marginTop: 0 }}><Target size={14} /> Configure auto-validation</h3>
        <div className="grid grid-3" style={{ gap: 12 }}>
          <div>
            <div style={{ fontSize: 11, color: "var(--muted)", marginBottom: 2 }}>Sample size (test images)</div>
            <input className="input" type="number" value={sample} min={1} max={testSet?.count || 1000}
                   onChange={e => setSample(Math.max(1, Math.min(testSet?.count || 1000, Number(e.target.value))))} />
            <div className="muted" style={{ fontSize: 10, marginTop: 2 }}>Test set total: <b>{testSet?.count ?? "…"}</b> images</div>
          </div>
          <div>
            <div style={{ fontSize: 11, color: "var(--muted)", marginBottom: 2 }}>Confidence threshold ({conf})</div>
            <input type="range" min={0.05} max={0.95} step={0.05} value={conf} onChange={e => setConf(Number(e.target.value))} style={{ width: "100%" }} />
          </div>
          <div>
            <div style={{ fontSize: 11, color: "var(--muted)", marginBottom: 2 }}>IoU threshold ({iouT})</div>
            <input type="range" min={0.1} max={0.9} step={0.05} value={iouT} onChange={e => setIouT(Number(e.target.value))} style={{ width: "100%" }} />
          </div>
        </div>
        <div style={{ marginTop: 12 }}>
          <div style={{ fontSize: 11, color: "var(--muted)", marginBottom: 2 }}>
            Model to validate (defaults to currently-live endpoint)
          </div>
          <select className="input" value={pickedModel} onChange={e => setPickedModel(e.target.value)}>
            <option value="">[ Use currently-live endpoint ]</option>
            {completedJobs.map(j => (
              <option key={j.name} value={j.name}>
                {j.modelKey} · {j.name} {j.modelDataS3 ? "" : " (no artifact)"}
              </option>
            ))}
          </select>
          <div className="muted" style={{ fontSize: 10, marginTop: 4 }}>
            Picking a different model will <b>deploy it to the live endpoint first</b> (2-3 min, then validation runs against it).
          </div>
        </div>
        <button className="btn primary" disabled={submitting || run?.status === "running"}
                style={{ marginTop: 14 }} onClick={startRun}>
          <Play size={13} /> {run?.status === "running" ? "Running…" : "Run validation"}
        </button>
        {error && <div className="badge bad" style={{ marginLeft: 8 }}>{error}</div>}
      </div>

      {/* ---- Progress / Results ---- */}
      {run && (
        <div className="card" style={{ marginTop: 16 }}>
          <div className="card-row">
            <h3 style={{ margin: 0 }}>Run <code className="inline">{run.runId}</code></h3>
            <span className={"badge " + (run.status === "done" ? "ok" : run.status === "failed" ? "bad" : "info")}>
              {run.status} {run.status === "running" && `(${Math.round((run.progress || 0) * 100)}%)`}
            </span>
          </div>
          {run.status === "running" && (
            <div style={{ marginTop: 10, background: "var(--bg-2)", height: 8, borderRadius: 4, overflow: "hidden" }}>
              <div style={{
                width: `${(run.progress || 0) * 100}%`, height: "100%",
                background: "linear-gradient(90deg,#34d399,#6c8cff)", transition: "width 0.5s",
              }} />
            </div>
          )}
          {run.error && <div className="badge bad" style={{ marginTop: 10 }}>{run.error}</div>}

          {run.status === "done" && run.results && (
            <>
              <div className="grid grid-4" style={{ marginTop: 12 }}>
                <div className="kpi"><div className="label">mAP@0.5</div>
                  <div className="value" style={{ color: "var(--good)" }}>{fmtPct(run.results.overall.mAP50)}</div></div>
                <div className="kpi"><div className="label">Precision</div>
                  <div className="value">{fmtPct(run.results.overall.precision)}</div></div>
                <div className="kpi"><div className="label">Recall</div>
                  <div className="value">{fmtPct(run.results.overall.recall)}</div></div>
                <div className="kpi"><div className="label">F1</div>
                  <div className="value">{fmtPct(run.results.overall.f1)}</div></div>
              </div>
              <div className="grid grid-4" style={{ marginTop: 8 }}>
                <div className="kpi"><div className="label">Images</div><div className="value">{run.results.overall.images}</div></div>
                <div className="kpi"><div className="label">TP / FP / FN</div>
                  <div className="value" style={{ fontSize: 16 }}>
                    <span style={{ color: "var(--good)" }}>{run.results.overall.tp}</span> /
                    <span style={{ color: "var(--warn)" }}> {run.results.overall.fp}</span> /
                    <span style={{ color: "var(--bad)" }}> {run.results.overall.fn}</span>
                  </div></div>
                <div className="kpi"><div className="label">Latency p50</div><div className="value">{fmtMs(run.results.overall.latencyP50Ms)}</div></div>
                <div className="kpi"><div className="label">Latency p95</div><div className="value">{fmtMs(run.results.overall.latencyP95Ms)}</div></div>
              </div>

              <h3 style={{ marginTop: 18 }}>Per-class metrics</h3>
              <table>
                <thead>
                  <tr><th>Class</th><th>GT</th><th>Pred</th><th>TP</th><th>FP</th><th>FN</th><th>Precision</th><th>Recall</th><th>F1</th></tr>
                </thead>
                <tbody>
                  {perClassBars.map((c, i) => (
                    <tr key={i}>
                      <td><span className="badge" style={{ background: CLASS_COLOR[i] + "22", color: CLASS_COLOR[i] }}>{c.name}</span></td>
                      <td>{c.gt}</td><td>{c.tp + c.fp}</td>
                      <td style={{ color: "var(--good)" }}>{c.tp}</td>
                      <td style={{ color: "var(--warn)" }}>{c.fp}</td>
                      <td style={{ color: "var(--bad)" }}>{c.fn}</td>
                      <td>{fmtPct(c.precision)}</td><td>{fmtPct(c.recall)}</td><td>{fmtPct(c.f1)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>

              <div style={{ width: "100%", height: 220, marginTop: 8 }}>
                <ResponsiveContainer>
                  <BarChart data={perClassBars}>
                    <CartesianGrid strokeDasharray="3 3" />
                    <XAxis dataKey="name" /><YAxis /><Tooltip /><Legend />
                    <Bar dataKey="tp" name="True Positive" fill="#22c55e" stackId="a" />
                    <Bar dataKey="fp" name="False Positive" fill="#fbbf24" stackId="a" />
                    <Bar dataKey="fn" name="False Negative" fill="#f87171" stackId="a" />
                  </BarChart>
                </ResponsiveContainer>
              </div>

              {/* Promote */}
              {pickedModel && (() => {
                const j = completedJobs.find(x => x.name === pickedModel);
                if (!j?.modelDataS3) return null;
                return (
                  <div style={{ marginTop: 14, padding: 12, background: "var(--bg-2)", borderRadius: 6 }}>
                    <Trophy size={14} style={{ color: "#fbbf24" }} /> <b>Promote {j.modelKey}</b> as <i>Final / Best</i> model
                    based on this validation run (mAP@0.5 = {fmtPct(run.results.overall.mAP50)})
                    <button className="btn primary" style={{ marginLeft: 12 }}
                            onClick={() => promote(j.modelDataS3, j.modelKey, j.name)}>
                      <Rocket size={12} /> Promote &amp; deploy
                    </button>
                  </div>
                );
              })()}

              {/* Sample gallery */}
              {run.perImage && (
                <>
                  <h3 style={{ marginTop: 18 }}>Sample images (click for overlay)</h3>
                  <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(160px,1fr))", gap: 8 }}>
                    {run.perImage.slice(0, 24).map(im => (
                      <div key={im.key} onClick={() => showPreview(im.key)}
                           style={{
                             cursor: "pointer", padding: 6, borderRadius: 6, border: "1px solid var(--bd)",
                             background: previewKey === im.key ? "var(--bg-3)" : undefined,
                           }}>
                        <img src={validateImageUrl(im.key)} alt="" style={{ width: "100%", borderRadius: 4 }} />
                        <div style={{ fontSize: 10, marginTop: 4 }}>
                          GT={im.gts} P={im.preds}
                          {im.fp > 0 && <span style={{ color: "var(--warn)" }}> FP={im.fp}</span>}
                          {im.fn > 0 && <span style={{ color: "var(--bad)" }}> FN={im.fn}</span>}
                          {im.tp === im.preds && im.fn === 0 && im.preds > 0 && <CheckCircle2 size={11} style={{ color: "var(--good)" }} />}
                        </div>
                      </div>
                    ))}
                  </div>
                  {previewDetail && (
                    <div className="card" style={{ marginTop: 12 }}>
                      <h3 style={{ marginTop: 0 }}><ImageIcon size={14} /> {previewKey}</h3>
                      <div style={{ display: "flex", gap: 16, flexWrap: "wrap" }}>
                        <BoxOverlay src={previewDetail.src} W={previewDetail.W} H={previewDetail.H}
                                    preds={previewDetail.preds} gts={previewDetail.gts} maxW={500} />
                        <div style={{ minWidth: 220 }}>
                          <div className="kpi"><div className="label">TP / FP / FN</div>
                            <div className="value" style={{ fontSize: 14 }}>
                              <span style={{ color: "var(--good)" }}>{previewDetail.tp}</span> /
                              <span style={{ color: "var(--warn)" }}> {previewDetail.fp}</span> /
                              <span style={{ color: "var(--bad)" }}> {previewDetail.fn}</span>
                            </div></div>
                          <div className="muted" style={{ fontSize: 11, marginTop: 8 }}>
                            <b>GTs:</b> {previewDetail.gts.length}<br />
                            <b>Predictions:</b> {previewDetail.preds.length}<br />
                            <b>GT source:</b> {previewDetail.gtSource || "—"}
                          </div>
                        </div>
                      </div>
                    </div>
                  )}
                </>
              )}
            </>
          )}
        </div>
      )}
    </>
  );
}

// =============================================================================
// Manual validation panel
// =============================================================================
function ManualValidation({ testSet }) {
  const [picks, setPicks]     = useState([]); // [{src, fileName, contentType, base64}]
  const [results, setResults] = useState({}); // fileName -> server response
  const [verdicts, setVerdicts] = useState({}); // fileName -> "good" | "bad"
  const [conf, setConf]       = useState(0.25);
  const [iouT, setIouT]       = useState(0.5);
  const [busy, setBusy]       = useState(false);

  async function fileToBase64(file) {
    return new Promise((resolve, reject) => {
      const fr = new FileReader();
      fr.onload = () => resolve({ src: fr.result, base64: fr.result.split(",")[1], contentType: file.type, fileName: file.name });
      fr.onerror = reject;
      fr.readAsDataURL(file);
    });
  }

  async function onUpload(e) {
    const files = Array.from(e.target.files || []);
    if (!files.length) return;
    const items = await Promise.all(files.map(fileToBase64));
    setPicks(p => [...p, ...items]);
  }

  async function loadFromTestSet() {
    if (!testSet?.sample?.length) return;
    setBusy(true);
    try {
      const items = [];
      for (const key of testSet.sample.slice(0, 6)) {
        const r = await fetch(validateImageUrl(key));
        const blob = await r.blob();
        const fr = await new Promise((resolve, reject) => {
          const f = new FileReader();
          f.onload = () => resolve(f.result); f.onerror = reject;
          f.readAsDataURL(blob);
        });
        items.push({ src: fr, base64: fr.split(",")[1], contentType: blob.type, fileName: key.split("/").pop() });
      }
      setPicks(items);
    } finally { setBusy(false); }
  }

  async function runOne(item) {
    setBusy(true);
    try {
      const r = await postValidationPredict({
        imageBase64: item.base64, contentType: item.contentType,
        fileName: item.fileName, confThresh: Number(conf), iouThresh: Number(iouT),
      });
      setResults(rs => ({ ...rs, [item.fileName]: r }));
    } finally { setBusy(false); }
  }

  async function runAll() {
    for (const p of picks) if (!results[p.fileName]) await runOne(p);
  }

  function mark(name, v) {
    setVerdicts(s => ({ ...s, [name]: v }));
  }

  const tally = useMemo(() => {
    const good = Object.values(verdicts).filter(v => v === "good").length;
    const bad  = Object.values(verdicts).filter(v => v === "bad").length;
    const total = good + bad;
    return { good, bad, total, agree: total ? good / total : null };
  }, [verdicts]);

  return (
    <>
      <div className="card">
        <h3 style={{ marginTop: 0 }}><Upload size={14} /> Manual validation</h3>
        <p className="muted" style={{ marginTop: 0, fontSize: 12 }}>
          Upload images or load from the test set. Inference runs against the <b>live endpoint</b>.
          Inspect detections vs ground truth, then mark each as correct (👍) or incorrect (👎).
        </p>
        <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
          <label className="btn">
            <Upload size={12} /> Upload images
            <input type="file" multiple accept="image/*" onChange={onUpload} style={{ display: "none" }} />
          </label>
          <button className="btn" onClick={loadFromTestSet} disabled={busy}>Load {testSet?.sample?.length || 0} from test set</button>
          <button className="btn primary" onClick={runAll} disabled={busy || !picks.length}>
            <Play size={12} /> Run on all ({picks.length})
          </button>
          <button className="btn" onClick={() => { setPicks([]); setResults({}); setVerdicts({}); }}>Clear</button>
        </div>
        <div className="grid grid-3" style={{ gap: 12, marginTop: 12 }}>
          <div><div style={{ fontSize: 11, color: "var(--muted)" }}>Conf threshold ({conf})</div>
            <input type="range" min={0.05} max={0.95} step={0.05} value={conf} onChange={e => setConf(Number(e.target.value))} style={{ width: "100%" }} /></div>
          <div><div style={{ fontSize: 11, color: "var(--muted)" }}>IoU threshold ({iouT})</div>
            <input type="range" min={0.1} max={0.9} step={0.05} value={iouT} onChange={e => setIouT(Number(e.target.value))} style={{ width: "100%" }} /></div>
        </div>
      </div>

      {tally.total > 0 && (
        <div className="card" style={{ marginTop: 14 }}>
          <div className="grid grid-4">
            <div className="kpi"><div className="label">Reviewed</div><div className="value">{tally.total} / {picks.length}</div></div>
            <div className="kpi"><div className="label">👍 Correct</div><div className="value" style={{ color: "var(--good)" }}>{tally.good}</div></div>
            <div className="kpi"><div className="label">👎 Incorrect</div><div className="value" style={{ color: "var(--bad)" }}>{tally.bad}</div></div>
            <div className="kpi"><div className="label">Agreement</div><div className="value" style={{ color: "var(--good)" }}>{tally.agree != null ? fmtPct(tally.agree) : "—"}</div></div>
          </div>
        </div>
      )}

      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(320px,1fr))", gap: 12, marginTop: 14 }}>
        {picks.map(p => {
          const r = results[p.fileName];
          const v = verdicts[p.fileName];
          return (
            <div key={p.fileName} className="card" style={{
              padding: 12, border: v === "good" ? "2px solid var(--good)" : v === "bad" ? "2px solid var(--bad)" : undefined,
            }}>
              <div className="mono" style={{ fontSize: 11, marginBottom: 6, wordBreak: "break-all" }}>{p.fileName}</div>
              {r ? (
                <BoxOverlay src={p.src} W={r.W} H={r.H} preds={r.preds} gts={r.gts} maxW={400} />
              ) : (
                <img src={p.src} alt="" style={{ width: "100%", borderRadius: 6 }} />
              )}
              <div style={{ marginTop: 8, display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
                {!r && <button className="btn xs" onClick={() => runOne(p)} disabled={busy}><Play size={11} /> Run</button>}
                {r && (
                  <>
                    <span className="badge" title="Predicted boxes">P={r.preds.length}</span>
                    <span className="badge" title="Ground truth boxes">GT={r.gts.length}</span>
                    {r.tp > 0 && <span className="badge ok">TP={r.tp}</span>}
                    {r.fp > 0 && <span className="badge warn">FP={r.fp}</span>}
                    {r.fn > 0 && <span className="badge bad">FN={r.fn}</span>}
                    {!r.gtSource && <span className="badge muted" title="No matching label found in S3 test set">no GT</span>}
                    <span style={{ flex: 1 }} />
                    <button className="btn xs" onClick={() => mark(p.fileName, "good")}><ThumbsUp size={11} /></button>
                    <button className="btn xs" onClick={() => mark(p.fileName, "bad")}><ThumbsDown size={11} /></button>
                  </>
                )}
              </div>
            </div>
          );
        })}
        {!picks.length && (
          <div className="muted" style={{ padding: 20, textAlign: "center" }}>
            Upload images or load from the test set to start.
          </div>
        )}
      </div>
    </>
  );
}

// =============================================================================
// Top-level ValidationTab
// =============================================================================
export default function ValidationTab() {
  const [mode, setMode]   = useState("auto");
  const [best, setBest]   = useState(null);
  const [jobs, setJobs]   = useState([]);
  const [testSet, setTestSet] = useState(null);
  const [error, setError] = useState(null);
  const [status, setStatus] = useState(null);

  async function reload() {
    try {
      const [b, scr, ts, st] = await Promise.all([
        fetchBestModel(), fetchScreen(60), fetchTestSet(), fetchStatus(),
      ]);
      setBest(b);
      setJobs(scr.jobs || []);
      setTestSet(ts);
      setStatus(st);
    } catch (e) { setError(e.message); }
  }
  useEffect(() => { reload(); }, []);

  const completed = useMemo(() => (jobs || []).filter(j => j.status === "Completed"), [jobs]);

  return (
    <>
      <div className="page-head">
        <h1><CheckCircle2 size={18} /> Validation</h1>
        <span className="muted">
          Live endpoint: <code className="inline">{status?.endpoint}</code> ·
          Test set: <b>{testSet?.count ?? "…"}</b> images
        </span>
      </div>

      {error && <div className="card bad">{error}</div>}

      <BestModelCard best={best} onRefresh={reload} />

      <div className="tab-strip" style={{ marginTop: 14, display: "flex", gap: 6 }}>
        <button className={"btn" + (mode === "auto"   ? " primary" : "")} onClick={() => setMode("auto")}>
          <Target size={13} /> Auto validation
        </button>
        <button className={"btn" + (mode === "manual" ? " primary" : "")} onClick={() => setMode("manual")}>
          <ThumbsUp size={13} /> Manual validation
        </button>
      </div>

      <div style={{ marginTop: 14 }}>
        {mode === "auto"   && <AutoValidation best={best} completedJobs={completed} onPromoted={reload} />}
        {mode === "manual" && <ManualValidation testSet={testSet} />}
      </div>
    </>
  );
}
