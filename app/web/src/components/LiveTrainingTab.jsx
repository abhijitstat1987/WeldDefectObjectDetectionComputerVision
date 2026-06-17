import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  LineChart, Line, XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid, Legend,
} from "recharts";
import {
  RefreshCw, Activity, Clock, Cpu, Zap, TrendingDown, TrendingUp, Terminal, Pause, Play, Rocket,
} from "lucide-react";
import { fetchScreen, fetchScreenJob, postDeployArtifact } from "../api";

const STATUS = { Completed: "ok", InProgress: "info", Stopping: "warn", Failed: "bad", Stopped: "bad" };

const fmtDur = sec => {
  if (sec == null) return "—";
  const h = Math.floor(sec / 3600), m = Math.floor((sec % 3600) / 60), s = sec % 60;
  return h ? `${h}h ${m}m` : m ? `${m}m ${s}s` : `${s}s`;
};
const fmtPct = v => v == null ? "—" : `${(Number(v) * 100).toFixed(1)}%`;
const fmtNum = (v, d = 3) => v == null ? "—" : Number(v).toFixed(d);

const MODEL_COLOR = {
  yolov8n: "#34d399",
  yolov8s: "#6c8cff",
  yolov8m: "#a78bfa",
  fasterrcnn_r50: "#fbbf24",
  retinanet_r50:  "#f87171",
};
const colorFor = key => MODEL_COLOR[key] || "#38bdf8";

export default function LiveTrainingTab() {
  const [list, setList]         = useState(null);
  const [error, setError]       = useState(null);
  const [loading, setLoading]   = useState(false);
  const [selected, setSelected] = useState(null);
  const [detail, setDetail]     = useState(null);
  const [detailLoading, setDetailLoading] = useState(false);
  const [paused, setPaused]     = useState(false);
  const [showAllRunning, setShowAllRunning] = useState(true);
  const [combinedDetails, setCombinedDetails] = useState({}); // { jobName: detail }

  async function loadList() {
    setLoading(true); setError(null);
    try {
      const r = await fetchScreen(30);
      setList(r);
    } catch (e) {
      setError(e.response?.data?.message || e.message);
    } finally { setLoading(false); }
  }
  useEffect(() => { loadList(); }, []);

  // Auto-select most recent job
  useEffect(() => {
    if (!selected && list?.jobs?.length) setSelected(list.jobs[0].name);
  }, [list]);

  async function loadDetail(name) {
    if (!name) return;
    setDetailLoading(true);
    try { setDetail(await fetchScreenJob(name, 200)); }
    catch (e) { setError(e.response?.data?.message || e.message); }
    finally { setDetailLoading(false); }
  }
  useEffect(() => { loadDetail(selected); }, [selected]);

  // Live refresh: list every 30s; selected detail every 15s while InProgress
  useEffect(() => {
    if (paused) return;
    const t = setInterval(loadList, 30_000);
    return () => clearInterval(t);
  }, [paused]);

  useEffect(() => {
    if (paused) return;
    const live = detail?.status === "InProgress";
    if (!live) return;
    const t = setInterval(() => loadDetail(selected), 15_000);
    return () => clearInterval(t);
  }, [detail?.status, selected, paused]);

  // Fetch curves for ALL currently-running jobs so the combined chart works
  useEffect(() => {
    if (!list || paused) return;
    const running = (list.jobs || []).filter(j => j.status === "InProgress");
    let cancelled = false;
    (async () => {
      const next = { ...combinedDetails };
      for (const j of running) {
        try {
          const d = await fetchScreenJob(j.name, 1);
          if (!cancelled) next[j.name] = d;
        } catch { /* ignore */ }
      }
      // drop entries for jobs no longer running
      for (const k of Object.keys(next)) {
        if (!running.find(r => r.name === k)) delete next[k];
      }
      if (!cancelled) setCombinedDetails(next);
    })();
    const t = setInterval(() => {
      // re-run effect by toggling — actually use list refresh which triggers
    }, 30_000);
    return () => { cancelled = true; clearInterval(t); };
  }, [list, paused]);

  const jobs = list?.jobs || [];
  const inProgress = jobs.filter(j => j.status === "InProgress");

  // Combined chart: each running job is a separate series of mAP50 by epoch
  const combinedData = useMemo(() => {
    const maxEpochs = Math.max(
      0, ...Object.values(combinedDetails).map(d => d?.epochsTotal || 0), ...inProgress.map(j => j.epochs || 0)
    );
    if (!maxEpochs) return [];
    const rows = [];
    for (let e = 1; e <= maxEpochs; e++) {
      const row = { epoch: e };
      for (const [jobName, d] of Object.entries(combinedDetails)) {
        const c = d?.curves?.find(c => c.epoch === e);
        if (c) {
          row[`${d.modelKey || jobName}_mAP50`] = c.mAP50;
          row[`${d.modelKey || jobName}_loss`]  = c.boxLoss;
        }
      }
      rows.push(row);
    }
    return rows;
  }, [combinedDetails, inProgress]);

  const curves = detail?.curves || [];
  const lastEpoch  = curves[curves.length - 1];
  const firstEpoch = curves[0];
  const lossDelta  = (firstEpoch?.boxLoss != null && lastEpoch?.boxLoss != null)
    ? ((lastEpoch.boxLoss - firstEpoch.boxLoss) / Math.max(1e-9, firstEpoch.boxLoss)) * 100
    : null;

  // Auto-scroll log to bottom on new tail
  const logRef = useRef(null);
  useEffect(() => {
    if (logRef.current) logRef.current.scrollTop = logRef.current.scrollHeight;
  }, [detail?.tail?.length]);

  return (
    <>
      <div className="card">
        <div className="card-row">
          <h3 style={{ margin: 0 }}>
            <Activity size={16} style={{ verticalAlign: -3, color: "#34d399" }} /> Live training (multi-model SCREEN / HPO)
          </h3>
          <div style={{ display: "flex", gap: 8 }}>
            <button className="ghost" onClick={() => setPaused(p => !p)}>
              {paused ? <><Play size={13} /> Resume</> : <><Pause size={13} /> Pause auto-refresh</>}
            </button>
            <button className="ghost" onClick={loadList} disabled={loading}>
              <RefreshCw size={13} /> {loading ? "…" : "Refresh"}
            </button>
          </div>
        </div>
        {error && <div className="error" style={{ marginTop: 12 }}>{error}</div>}

        <div className="grid grid-4" style={{ marginTop: 16 }}>
          <div className="kpi"><div className="label">Total jobs</div><div className="value">{jobs.length}</div></div>
          <div className="kpi"><div className="label">In progress</div>
            <div className="value" style={{ color: inProgress.length ? "var(--good)" : undefined }}>{inProgress.length}</div></div>
          <div className="kpi"><div className="label">Completed</div>
            <div className="value">{jobs.filter(j => j.status === "Completed").length}</div></div>
          <div className="kpi"><div className="label">Failed / Stopped</div>
            <div className="value" style={{ color: jobs.some(j => j.status === "Failed" || j.status === "Stopped") ? "var(--bad)" : undefined }}>
              {jobs.filter(j => j.status === "Failed" || j.status === "Stopped").length}
            </div></div>
        </div>

        <table style={{ marginTop: 14 }}>
          <thead>
            <tr>
              <th>Job</th><th>Model</th><th>Phase</th><th>Status</th><th>Instance</th>
              <th>Spot</th><th>Epochs</th><th>Duration</th><th>Billed</th><th>Cost est.</th><th>Action</th>
            </tr>
          </thead>
          <tbody>
            {jobs.map(j => (
              <tr key={j.name}
                  onClick={() => setSelected(j.name)}
                  style={{ cursor: "pointer", background: j.name === selected ? "var(--bg-3)" : undefined }}>
                <td className="mono" style={{ fontSize: 11 }}>{j.name}</td>
                <td><span className="badge" style={{ background: colorFor(j.modelKey) + "22", color: colorFor(j.modelKey) }}>{j.modelKey}</span></td>
                <td>{j.kind}</td>
                <td><span className={"badge " + (STATUS[j.status] || "muted")}><span className="dot" />{j.status}{j.secondary ? ` · ${j.secondary}` : ""}</span></td>
                <td>{j.instance}</td>
                <td>{j.useSpot ? <span className="badge ok">spot</span> : <span className="badge muted">on-demand</span>}</td>
                <td>{j.epochs ?? "—"}</td>
                <td>{fmtDur(j.durationSec)}</td>
                <td>{fmtDur(j.billableSec)}</td>
                <td>{j.costUsdEstimate != null ? `$${j.costUsdEstimate.toFixed(4)}` : "—"}</td>
                <td onClick={e => e.stopPropagation()}>
                  <DeployButton job={j} />
                </td>
              </tr>
            ))}
            {jobs.length === 0 && (
              <tr><td colSpan="11" className="muted">No <code className="inline">weld-scr-*</code> / <code className="inline">weld-tune-*</code> training jobs yet.</td></tr>
            )}
          </tbody>
        </table>
      </div>

      {/* Combined chart across all currently-running jobs */}
      {Object.keys(combinedDetails).length > 0 && (
        <div className="card">
          <div className="card-row">
            <h3 style={{ margin: 0 }}>
              <Zap size={14} style={{ verticalAlign: -2, color: "#fbbf24" }} /> All running models — mAP50 per epoch
            </h3>
            <span className="muted" style={{ fontSize: 12 }}>{Object.keys(combinedDetails).length} live</span>
          </div>
          <div style={{ height: 280, marginTop: 12 }}>
            <ResponsiveContainer>
              <LineChart data={combinedData}>
                <CartesianGrid stroke="#262c3a" strokeDasharray="3 3" />
                <XAxis dataKey="epoch" stroke="#8a93a6" fontSize={11} />
                <YAxis stroke="#8a93a6" fontSize={11} domain={[0, 1]} tickFormatter={v => `${(v*100).toFixed(0)}%`} />
                <Tooltip formatter={v => v == null ? "—" : `${(Number(v)*100).toFixed(1)}%`} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                {Object.values(combinedDetails).map(d => (
                  <Line key={d.name} type="monotone" dataKey={`${d.modelKey}_mAP50`}
                        name={d.modelKey} stroke={colorFor(d.modelKey)} strokeWidth={2} dot={false}
                        isAnimationActive={false} connectNulls />
                ))}
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {/* Per-job detail */}
      {selected && detail && (
        <>
          <div className="card">
            <div className="card-row">
              <h3 style={{ margin: 0 }}>
                <Cpu size={15} style={{ verticalAlign: -2 }} />{" "}
                <span style={{ color: colorFor(detail.modelKey) }}>{detail.modelKey}</span>
                {"  "}
                <span className="mono" style={{ fontSize: 11, color: "var(--muted)" }}>{detail.name}</span>{" "}
                <span className={"badge " + (STATUS[detail.status] || "muted")}>
                  <span className="dot" />{detail.status}{detail.secondary ? ` · ${detail.secondary}` : ""}
                </span>
              </h3>
              <div className="muted" style={{ fontSize: 12 }}>
                {detail.instance}{detail.useSpot ? " · spot" : ""}
                {detailLoading && " · refreshing…"}
              </div>
            </div>
            {detail.reason && <div className="error" style={{ marginTop: 12 }}>{detail.reason}</div>}

            <div className="grid grid-4" style={{ marginTop: 16 }}>
              <div className="kpi">
                <div className="label">Epochs</div>
                <div className="value">{detail.epochsDone}/{detail.epochsTotal ?? "?"}</div>
                <div className="sub">{detail.epochsTotal ? `${Math.round(100 * detail.epochsDone / detail.epochsTotal)}%` : ""}</div>
              </div>
              <div className="kpi">
                <div className="label">Best mAP50 so far</div>
                <div className="value" style={{ color: "var(--good)" }}>
                  {fmtPct(Math.max(0, ...curves.map(c => c.mAP50 || 0)))}
                </div>
                <div className="sub">last: {fmtPct(lastEpoch?.mAP50)}</div>
              </div>
              <div className="kpi">
                <div className="label">Latest losses</div>
                <div className="value" style={{ fontSize: 14, lineHeight: 1.4 }}>
                  box {fmtNum(lastEpoch?.boxLoss)}<br/>
                  cls {fmtNum(lastEpoch?.clsLoss)}<br/>
                  dfl {fmtNum(lastEpoch?.dflLoss)}
                </div>
                {lossDelta != null && (
                  <div className="sub" style={{ color: lossDelta < 0 ? "var(--good)" : "var(--warn)" }}>
                    {lossDelta < 0 ? <TrendingDown size={11} /> : <TrendingUp size={11} />} {lossDelta.toFixed(1)}% vs ep1
                  </div>
                )}
              </div>
              <div className="kpi">
                <div className="label"><Clock size={11} /> {detail.status === "InProgress" ? "ETA" : "Duration"}</div>
                <div className="value">
                  {detail.status === "InProgress"
                    ? (detail.etaSec ? fmtDur(detail.etaSec) : "—")
                    : fmtDur(detail.durationSec)}
                </div>
                <div className="sub">
                  {detail.secPerEpoch ? `~${fmtDur(detail.secPerEpoch)}/epoch` : ""}
                  {detail.costUsdEstimate != null ? ` · $${detail.costUsdEstimate.toFixed(4)}` : ""}
                </div>
              </div>
            </div>
          </div>

          {curves.length > 0 ? (
            <>
              <div className="card">
                <h2>Training loss per epoch
                  {lossDelta != null && (
                    <span className={"badge " + (lossDelta < 0 ? "ok" : "warn")}>
                      {lossDelta < 0 ? <TrendingDown size={11} /> : <TrendingUp size={11} />} {lossDelta.toFixed(1)}%
                    </span>
                  )}
                </h2>
                <div style={{ height: 260 }}>
                  <ResponsiveContainer>
                    <LineChart data={curves}>
                      <CartesianGrid stroke="#262c3a" strokeDasharray="3 3" />
                      <XAxis dataKey="epoch" stroke="#8a93a6" fontSize={11} />
                      <YAxis stroke="#8a93a6" fontSize={11} />
                      <Tooltip />
                      <Legend wrapperStyle={{ fontSize: 11 }} />
                      <Line type="monotone" dataKey="boxLoss" stroke="#6c8cff" dot={false} strokeWidth={2} isAnimationActive={false} name="box_loss" />
                      <Line type="monotone" dataKey="clsLoss" stroke="#a78bfa" dot={false} strokeWidth={2} isAnimationActive={false} name="cls_loss" />
                      <Line type="monotone" dataKey="dflLoss" stroke="#38bdf8" dot={false} strokeWidth={2} isAnimationActive={false} name="dfl_loss" />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="card">
                <h2>Validation mAP / precision / recall per epoch</h2>
                <div style={{ height: 260 }}>
                  <ResponsiveContainer>
                    <LineChart data={curves}>
                      <CartesianGrid stroke="#262c3a" strokeDasharray="3 3" />
                      <XAxis dataKey="epoch" stroke="#8a93a6" fontSize={11} />
                      <YAxis stroke="#8a93a6" fontSize={11} domain={[0, 1]} tickFormatter={v => `${(v*100).toFixed(0)}%`} />
                      <Tooltip formatter={v => v == null ? "—" : `${(Number(v)*100).toFixed(1)}%`} />
                      <Legend wrapperStyle={{ fontSize: 11 }} />
                      <Line type="monotone" dataKey="mAP50"     stroke="#34d399" dot={false} strokeWidth={2} isAnimationActive={false} name="mAP50" />
                      <Line type="monotone" dataKey="mAP"       stroke="#fbbf24" dot={false} strokeWidth={2} isAnimationActive={false} name="mAP50-95" />
                      <Line type="monotone" dataKey="precision" stroke="#f87171" dot={false} strokeWidth={1} isAnimationActive={false} name="precision" />
                      <Line type="monotone" dataKey="recall"    stroke="#38bdf8" dot={false} strokeWidth={1} isAnimationActive={false} name="recall" />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="card">
                <h2>Per-epoch table</h2>
                <div style={{ maxHeight: 260, overflow: "auto" }}>
                  <table>
                    <thead><tr>
                      <th>Epoch</th><th>box</th><th>cls</th><th>dfl</th>
                      <th>P</th><th>R</th><th>mAP50</th><th>mAP50-95</th>
                    </tr></thead>
                    <tbody>
                      {[...curves].reverse().map(c => (
                        <tr key={c.epoch}>
                          <td className="mono">{c.epoch}</td>
                          <td>{fmtNum(c.boxLoss)}</td><td>{fmtNum(c.clsLoss)}</td><td>{fmtNum(c.dflLoss)}</td>
                          <td>{fmtPct(c.precision)}</td><td>{fmtPct(c.recall)}</td>
                          <td>{fmtPct(c.mAP50)}</td><td>{fmtPct(c.mAP)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </>
          ) : (
            <div className="card"><p className="muted">
              Waiting for the first epoch to finish (status: {detail.secondary || detail.status}).
              {detail.status === "InProgress" && " Charts will appear automatically — page auto-refreshes every 15s."}
            </p></div>
          )}

          <div className="card">
            <h2><Terminal size={13} /> Live log tail (last {detail.tail?.length || 0} lines)</h2>
            <div ref={logRef} className="scrollbox" style={{
              maxHeight: 320, overflow: "auto", fontFamily: "ui-monospace,Menlo,Consolas,monospace",
              fontSize: 11, background: "var(--bg-2)", padding: 10, borderRadius: 6,
            }}>
              {(detail.tail || []).map((l, i) => (
                <div key={i} style={{ whiteSpace: "pre-wrap", color:
                  /error|fail|exception/i.test(l.message) ? "var(--bad)" :
                  /epoch|map|loss/i.test(l.message)       ? "#cbd5e1" : "var(--muted)" }}>
                  <span style={{ color: "var(--muted)", marginRight: 8 }}>{new Date(l.ts).toLocaleTimeString()}</span>
                  {l.message.trimEnd()}
                </div>
              ))}
              {(!detail.tail || detail.tail.length === 0) && (
                <div className="muted">No log events yet (training instance still being provisioned).</div>
              )}
            </div>
          </div>
        </>
      )}
    </>
  );
}

// --- Deploy-to-endpoint button (one per row) -------------------------------
function DeployButton({ job }) {
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const eligible = job.status === "Completed" && job.modelDataS3;
  if (!eligible) {
    return <span className="muted" style={{ fontSize: 11 }}>—</span>;
  }
  async function doDeploy() {
    if (!window.confirm(`Deploy ${job.modelKey} to the live endpoint?\nArtifact: ${job.modelDataS3}`)) return;
    setBusy(true); setError(null); setResult(null);
    try {
      const r = await postDeployArtifact({
        modelDataS3: job.modelDataS3,
        modelKey:    job.modelKey,
      });
      setResult(r);
    } catch (e) {
      setError(e.response?.data?.message || e.message);
    } finally { setBusy(false); }
  }
  return (
    <>
      <button className="btn xs" disabled={busy} onClick={doDeploy}
              title="Update the live serverless endpoint to use this trained model">
        <Rocket size={11} /> {busy ? "Deploying…" : "Deploy"}
      </button>
      {result && <div className="badge ok" style={{ marginTop: 4, fontSize: 10 }}>{result.action} → {result.endpointName}</div>}
      {error && <div className="badge bad" style={{ marginTop: 4, fontSize: 10 }}>{error}</div>}
    </>
  );
}
