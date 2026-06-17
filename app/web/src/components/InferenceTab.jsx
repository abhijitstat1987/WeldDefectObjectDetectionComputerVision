import React, { useEffect, useRef, useState } from "react";
import { runInference, fetchHealth } from "../api";

// Class id -> stable colour for bounding box overlays.
const COLOURS = ["#5b8def", "#2ec27e", "#f5a524", "#e5484d", "#a259ff", "#06b6d4"];

export default function InferenceTab() {
  const [file, setFile]       = useState(null);
  const [preview, setPreview] = useState(null);
  const [imgSize, setImgSize] = useState({ w: 0, h: 0 });
  const [result, setResult]   = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError]     = useState(null);
  // per-request thresholds (slider-controlled). null = server default
  const [conf, setConf]       = useState(0.25);
  const [iou,  setIou]        = useState(0.45);
  const [deployed, setDeployed] = useState(null);   // { name, modelKey, trainingJobName, alias, metrics }
  const inputRef = useRef();

  // Fetch deployed-model metadata once (cheap, also refreshed after any run).
  async function loadDeployed() {
    try {
      const h = await fetchHealth(1);
      setDeployed(h.model || null);
    } catch { /* ignore -- banner just won't show */ }
  }
  useEffect(() => { loadDeployed(); }, []);

  function onPick(e) {
    const f = e.target.files?.[0];
    if (!f) return;
    setFile(f); setResult(null); setError(null);
    setPreview(URL.createObjectURL(f));
  }

  function onImgLoad(e) {
    setImgSize({ w: e.target.naturalWidth, h: e.target.naturalHeight });
  }

  async function onRun() {
    if (!file) return;
    setLoading(true); setError(null);
    try {
      const data = await runInference(file, { conf, iou });
      setResult(data);
    } catch (e) {
      setError(e.response?.data?.message || e.message);
    } finally { setLoading(false); }
  }

  const detections   = result?.response?.detections   || [];
  const classScores  = result?.response?.class_scores || [];

  // What model is currently behind the endpoint?
  const modelLabel    = deployed?.alias || deployed?.trainingJobName || deployed?.name || "—";
  const modelSubtitle = [
    deployed?.modelKey ? deployed.modelKey : null,
    deployed?.trainingJobName && deployed?.alias ? deployed.trainingJobName : null,
  ].filter(Boolean).join(" · ");
  const modelMAP50    = deployed?.metrics?.mAP50;

  return (
    <div style={{ display: "grid", gap: 16 }}>
      {/* Deployed-model banner */}
      <div className="card" style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 16, flexWrap: "wrap" }}>
        <div>
          <div className="muted" style={{ fontSize: 11, textTransform: "uppercase", letterSpacing: 0.5 }}>
            Currently deployed model
          </div>
          <div style={{ fontSize: 18, fontWeight: 600, marginTop: 2 }}>
            {modelLabel}
            {deployed?.modelKey && (
              <span className="badge muted" style={{ marginLeft: 8, verticalAlign: "middle" }}>{deployed.modelKey}</span>
            )}
          </div>
          {modelSubtitle && (
            <div className="muted mono" style={{ fontSize: 11, marginTop: 2 }}>{modelSubtitle}</div>
          )}
        </div>
        <div style={{ display: "flex", gap: 18, alignItems: "center" }}>
          {modelMAP50 != null && (
            <div style={{ textAlign: "right" }}>
              <div className="muted" style={{ fontSize: 11, textTransform: "uppercase", letterSpacing: 0.5 }}>mAP50</div>
              <div style={{ fontSize: 18, fontWeight: 600 }}>{(modelMAP50 * 100).toFixed(1)}%</div>
            </div>
          )}
          <button className="ghost" onClick={loadDeployed} title="Refresh deployed-model info">Refresh</button>
        </div>
      </div>

      <div className="grid grid-2" style={{ gap: 16, gridTemplateColumns: "1fr 1fr" }}>
      <div className="card">
        <h2>Upload</h2>
        <div className="dropzone" onClick={() => inputRef.current.click()}>
          <input ref={inputRef} type="file" accept="image/jpeg,image/png"
                 onChange={onPick} />
          {file
            ? <div><b>{file.name}</b><div className="kpi sub">{(file.size/1024).toFixed(1)} KB</div></div>
            : <div>Click to choose a JPEG or PNG to send to the endpoint</div>}
        </div>

        <div style={{ marginTop: 16, display: "grid", gap: 14 }}>
          <div>
            <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12, color: "var(--muted)", marginBottom: 4 }}>
              <span>Confidence threshold</span>
              <span className="mono" style={{ color: "var(--text)" }}>{conf.toFixed(2)}</span>
            </div>
            <input type="range" min="0.01" max="0.95" step="0.01"
                   value={conf} onChange={e => setConf(Number(e.target.value))}
                   style={{ width: "100%" }} />
            <div className="muted" style={{ fontSize: 11 }}>
              Lower = more detections (incl. low-confidence). Useful for under-trained models.
            </div>
          </div>
          <div>
            <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12, color: "var(--muted)", marginBottom: 4 }}>
              <span>IoU (NMS)</span>
              <span className="mono" style={{ color: "var(--text)" }}>{iou.toFixed(2)}</span>
            </div>
            <input type="range" min="0.10" max="0.90" step="0.05"
                   value={iou} onChange={e => setIou(Number(e.target.value))}
                   style={{ width: "100%" }} />
            <div className="muted" style={{ fontSize: 11 }}>
              Lower = more aggressive box deduplication; higher = keeps more overlapping boxes.
            </div>
          </div>
          <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
            <button className="primary" disabled={!file || loading} onClick={onRun}>
              {loading ? "Running…" : "Run inference"}
            </button>
            <button className="ghost" onClick={() => { setConf(0.25); setIou(0.45); }}>
              Reset thresholds
            </button>
            {file && <button className="ghost" onClick={() => { setFile(null); setPreview(null); setResult(null); }}>Clear</button>}
          </div>
        </div>

        {preview && (
          <div className="preview-wrap" style={{ marginTop: 16 }}>
            <img src={preview} onLoad={onImgLoad} alt="preview" />
            {imgSize.w > 0 && detections.length > 0 && (
              <svg viewBox={`0 0 ${imgSize.w} ${imgSize.h}`} preserveAspectRatio="none">
                {detections.map((d, i) => {
                  const colour = COLOURS[d.class_id % COLOURS.length];
                  const { x1, y1, x2, y2 } = d.bbox;
                  return (
                    <g key={i}>
                      <rect x={x1} y={y1} width={x2-x1} height={y2-y1}
                            fill="none" stroke={colour} strokeWidth={Math.max(2, imgSize.w/300)} />
                      <text x={x1} y={Math.max(y1-6, 14)} fill={colour}
                            fontSize={Math.max(14, imgSize.w/40)}
                            fontFamily="monospace"
                            style={{ paintOrder: "stroke", stroke: "#000", strokeWidth: 3 }}>
                        {d.class_name} {(d.confidence*100).toFixed(0)}%
                      </text>
                    </g>
                  );
                })}
              </svg>
            )}
          </div>
        )}
      </div>

      <div className="card">
        <h2>Response</h2>
        {error && <div className="error">{error}</div>}
        {result ? (
          <>
            <div className="grid grid-3" style={{ marginBottom: 16 }}>
              <div className="kpi">
                <div className="label">Latency</div>
                <div className="value">{result.latencyMs} ms</div>
                <div className="sub">round-trip from this browser</div>
              </div>
              <div className="kpi">
                <div className="label">Detections</div>
                <div className="value">{detections.length}</div>
                <div className="sub">{detections.length ? "objects found" : `none ≥ ${(result.conf ?? conf).toFixed(2)} conf`}</div>
              </div>
              <div className="kpi">
                <div className="label">Thresholds used</div>
                <div className="value" style={{ fontSize: 16 }}>
                  conf {(result.response?.conf ?? result.conf ?? conf).toFixed(2)} ·
                  iou {(result.response?.iou ?? result.iou ?? iou).toFixed(2)}
                </div>
                <div className="sub">{(result.sizeBytes/1024).toFixed(1)} KB · {result.contentType}</div>
              </div>
            </div>

            {detections.length === 0 && (
              <div className="notice" style={{ marginBottom: 12 }}>
                No boxes passed the confidence filter ({(result.response?.conf ?? conf).toFixed(2)}). Lower the slider, or deploy a stronger checkpoint from the Training tab.
              </div>
            )}

            {classScores.length > 0 && (
              <div style={{ marginBottom: 16 }}>
                <h3 style={{ margin: "4px 0 8px", fontSize: 14, color: "var(--muted)", textTransform: "uppercase", letterSpacing: 0.5 }}>
                  Per-class probability
                  <span style={{ marginLeft: 8, fontSize: 11, textTransform: "none", letterSpacing: 0 }}>
                    (top box score per class — independent of the conf slider)
                  </span>
                </h3>
                <div style={{ display: "grid", gap: 6 }}>
                  {classScores.map((c) => {
                    const colour = COLOURS[c.class_id % COLOURS.length];
                    const pct    = Math.max(0, Math.min(1, c.score)) * 100;
                    const passes = c.score >= (result.response?.conf ?? conf);
                    return (
                      <div key={c.class_id} style={{ display: "grid", gridTemplateColumns: "140px 1fr 60px", alignItems: "center", gap: 8 }}>
                        <div style={{ fontSize: 13, color: "var(--text)", display: "flex", alignItems: "center", gap: 6 }}>
                          <span style={{ width: 10, height: 10, borderRadius: 2, background: colour }} />
                          {c.class_name}
                        </div>
                        <div style={{ position: "relative", height: 14, background: "var(--card-2, #1b1f27)", borderRadius: 4, overflow: "hidden" }}>
                          <div style={{
                            position: "absolute", inset: 0, width: `${pct}%`,
                            background: colour, opacity: passes ? 1 : 0.45,
                            transition: "width 200ms ease",
                          }} />
                        </div>
                        <div className="mono" style={{ fontSize: 12, textAlign: "right", color: passes ? "var(--text)" : "var(--muted)" }}>
                          {(c.score * 100).toFixed(1)}%
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            )}

            {detections.length > 0 && (
              <table>
                <thead><tr><th>#</th><th>Class</th><th>Confidence</th><th>BBox (x1,y1,x2,y2)</th></tr></thead>
                <tbody>
                  {detections.map((d, i) => (
                    <tr key={i}>
                      <td>{i + 1}</td>
                      <td><span className="badge muted">{d.class_name}</span></td>
                      <td>{(d.confidence * 100).toFixed(1)}%</td>
                      <td style={{ fontFamily: "monospace", fontSize: 12 }}>
                        {d.bbox.x1.toFixed(0)}, {d.bbox.y1.toFixed(0)}, {d.bbox.x2.toFixed(0)}, {d.bbox.y2.toFixed(0)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}

            <details style={{ marginTop: 12 }}>
              <summary style={{ cursor: "pointer", color: "var(--muted)" }}>Raw JSON</summary>
              <pre>{JSON.stringify(result.response, null, 2)}</pre>
            </details>
          </>
        ) : (
          <p style={{ color: "var(--muted)" }}>Run inference to see results.</p>
        )}
      </div>
      </div>
    </div>
  );
}

