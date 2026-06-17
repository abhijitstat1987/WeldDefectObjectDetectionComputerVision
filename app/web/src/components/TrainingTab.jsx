import React, { useEffect, useMemo, useState } from "react";
import {
  LineChart, Line, XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid, Legend,
} from "recharts";
import {
  RefreshCw, Cpu, TrendingDown, TrendingUp, Rocket, FileText, Download, Clock, Edit2, Check, X,
} from "lucide-react";
import { fetchTraining, fetchTrainingJob, postDeploy, saveAlias } from "../api";

const STATUS = { Completed: "ok", InProgress: "info", Stopping: "warn", Failed: "bad", Stopped: "bad" };
const fmtPct = v => v == null ? "—" : `${(Number(v) * 100).toFixed(1)}%`;
const fmtDur = sec => {
  if (sec == null) return "—";
  const h = Math.floor(sec / 3600), m = Math.floor((sec % 3600) / 60), s = sec % 60;
  return h ? `${h}h ${m}m` : m ? `${m}m ${s}s` : `${s}s`;
};
const fmtSize = b => {
  if (b == null) return "—";
  if (b < 1024) return `${b} B`;
  if (b < 1024 * 1024) return `${(b/1024).toFixed(1)} KB`;
  if (b < 1024 * 1024 * 1024) return `${(b/1024/1024).toFixed(1)} MB`;
  return `${(b/1024/1024/1024).toFixed(2)} GB`;
};

export default function TrainingTab() {
  const [list, setList]       = useState(null);
  const [error, setError]     = useState(null);
  const [loading, setLoading] = useState(false);
  const [selected, setSelected] = useState(null);
  const [detail, setDetail]     = useState(null);
  const [detailLoading, setDetailLoading] = useState(false);
  const [deploying, setDeploying] = useState(false);
  const [deployMsg, setDeployMsg] = useState(null);
  const [editingAlias, setEditingAlias] = useState(null);   // jobName currently being renamed
  const [aliasDraft, setAliasDraft] = useState("");
  const [aliasSaving, setAliasSaving] = useState(false);

  async function load() {
    setLoading(true); setError(null);
    try { setList(await fetchTraining()); }
    catch (e) { setError(e.response?.data?.message || e.message); }
    finally { setLoading(false); }
  }
  useEffect(() => { load(); }, []);

  // Auto-select most recent job
  useEffect(() => {
    if (!selected && list?.jobs?.length) setSelected(list.jobs[0].name);
  }, [list]);

  async function loadDetail(name) {
    if (!name) return;
    setDetailLoading(true); setDetail(null);
    try { setDetail(await fetchTrainingJob(name)); }
    catch (e) { setError(e.response?.data?.message || e.message); }
    finally { setDetailLoading(false); }
  }
  useEffect(() => { loadDetail(selected); }, [selected]);

  // Refresh in-flight detail every 30s
  useEffect(() => {
    if (!detail || detail.status !== "InProgress") return;
    const t = setInterval(() => loadDetail(selected), 30_000);
    return () => clearInterval(t);
  }, [detail?.status, selected]);

  async function onDeploy(jobName) {
    setDeploying(true); setDeployMsg(null);
    try {
      const r = await postDeploy(jobName, true);
      setDeployMsg(`Deploy started (id ${r.id}). Open the Deploy tab to watch the log.`);
    } catch (e) {
      setDeployMsg("Deploy failed: " + (e.response?.data?.message || e.message));
    } finally { setDeploying(false); }
  }

  function startEditAlias(j) {
    setEditingAlias(j.name);
    setAliasDraft(j.alias || "");
  }
  function cancelEditAlias() {
    setEditingAlias(null);
    setAliasDraft("");
  }
  async function commitAlias(jobName) {
    const name = aliasDraft.trim();
    if (!name) { cancelEditAlias(); return; }
    setAliasSaving(true);
    try {
      await saveAlias(jobName, name);
      // Optimistic local update so the table reflects it immediately
      setList(prev => prev ? ({
        ...prev,
        jobs: prev.jobs.map(j => j.name === jobName ? { ...j, alias: name } : j),
      }) : prev);
      cancelEditAlias();
      // Re-fetch in the background so other tabs / health endpoint also pick it up
      load();
    } catch (e) {
      setDeployMsg("Rename failed: " + (e.response?.data?.message || e.message));
    } finally { setAliasSaving(false); }
  }

  const curves = detail?.curves;
  const chartData = useMemo(() => curves || [], [curves]);
  const lossDelta = useMemo(() => {
    if (!chartData.length) return null;
    const head = chartData[0];
    const tail = chartData[chartData.length - 1];
    if (head.boxLoss == null || tail.boxLoss == null) return null;
    return ((tail.boxLoss - head.boxLoss) / Math.max(1e-9, head.boxLoss)) * 100;
  }, [chartData]);

  return (
    <>
      <div className="card">
        <div className="card-row">
          <h3 style={{ margin: 0 }}>Training jobs</h3>
          <button className="ghost" onClick={load} disabled={loading}>
            <RefreshCw size={14} /> {loading ? "…" : "Refresh"}
          </button>
        </div>
        {error && <div className="error" style={{ marginTop: 12 }}>{error}</div>}

        {list && (
          <table style={{ marginTop: 14 }}>
            <thead>
              <tr>
                <th>Job</th><th>Alias</th><th>Kind</th><th>Model</th><th>Status</th><th>Instance</th>
                <th>Started</th><th>Duration</th><th>mAP50</th><th>Cost est.</th><th></th>
              </tr>
            </thead>
            <tbody>
              {list.jobs.map(j => (
                <tr key={j.name}
                    onClick={() => setSelected(j.name)}
                    style={{ cursor: "pointer", background: j.name === selected ? "var(--bg-3)" : undefined }}>
                  <td className="mono" style={{ fontSize: 12 }}>
                    {j.name}
                    {j.isCurrent && <span className="badge ok" style={{ marginLeft: 8 }}>LIVE</span>}
                  </td>
                  <td onClick={(e) => e.stopPropagation()} style={{ fontSize: 13, minWidth: 180 }}>
                    {editingAlias === j.name ? (
                      <div style={{ display: "flex", gap: 4, alignItems: "center" }}>
                        <input
                          autoFocus
                          value={aliasDraft}
                          onChange={e => setAliasDraft(e.target.value)}
                          onKeyDown={e => {
                            if (e.key === "Enter") commitAlias(j.name);
                            else if (e.key === "Escape") cancelEditAlias();
                          }}
                          maxLength={80}
                          placeholder="Friendly name…"
                          style={{ flex: 1, padding: "2px 6px", fontSize: 12 }}
                        />
                        <button className="ghost" disabled={aliasSaving} onClick={() => commitAlias(j.name)} title="Save (Enter)">
                          <Check size={12} />
                        </button>
                        <button className="ghost" disabled={aliasSaving} onClick={cancelEditAlias} title="Cancel (Esc)">
                          <X size={12} />
                        </button>
                      </div>
                    ) : (
                      <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                        <span style={{ color: j.alias ? "var(--text)" : "var(--muted)", fontStyle: j.alias ? "normal" : "italic" }}>
                          {j.alias || "(unnamed)"}
                        </span>
                        <button className="ghost" onClick={() => startEditAlias(j)} title="Rename" style={{ padding: "2px 4px" }}>
                          <Edit2 size={11} />
                        </button>
                      </div>
                    )}
                  </td>
                  <td><span className="badge muted">{j.kind || "—"}</span></td>
                  <td className="mono" style={{ fontSize: 12 }}>{j.modelKey || "—"}</td>
                  <td><span className={"badge " + (STATUS[j.status] || "muted")}><span className="dot" />{j.status}</span></td>
                  <td>{j.instance}</td>
                  <td className="muted" style={{ fontSize: 12 }}>{j.startedAt ? new Date(j.startedAt).toLocaleString() : "—"}</td>
                  <td>{fmtDur(j.durationSec)}</td>
                  <td>{j.metrics?.mAP50 != null ? fmtPct(j.metrics.mAP50) : "—"}</td>
                  <td>{j.costUsdEstimate != null ? `$${j.costUsdEstimate.toFixed(4)}` : "—"}</td>
                  <td>
                    {j.status === "Completed" && (
                      <button className="primary" disabled={deploying}
                              onClick={(e) => { e.stopPropagation(); onDeploy(j.name); }}>
                        <Rocket size={12} /> Deploy
                      </button>
                    )}
                  </td>
                </tr>
              ))}
              {list.jobs.length === 0 && (
                <tr><td colSpan="11" className="muted">
                  No training history yet. Launch a job from the <b>Launch</b> tab — it will show up here when SageMaker accepts it.
                </td></tr>
              )}
            </tbody>
          </table>
        )}

        {deployMsg && <div className={"notice"} style={{ marginTop: 12 }}>{deployMsg}</div>}
      </div>

      {selected && detail && (
        <>
          <div className="card">
            <div className="card-row">
              <h3 style={{ margin: 0 }}>
                <Cpu size={15} style={{ verticalAlign: -2 }} />{" "}
                {detail.alias ? <>{detail.alias} <span className="muted mono" style={{ fontSize: 12, fontWeight: 400 }}>({detail.name})</span></> : detail.name}{" "}
                <span className={"badge " + (STATUS[detail.status] || "muted")}>
                  <span className="dot" />{detail.status}
                </span>
              </h3>
              <div className="muted" style={{ fontSize: 12 }}>{detail.instance}</div>
            </div>
            {detail.reason && <div className="error" style={{ marginTop: 12 }}>{detail.reason}</div>}

            <div className="grid grid-4" style={{ marginTop: 16 }}>
              <div className="kpi">
                <div className="label">mAP50</div>
                <div className="value">{fmtPct(detail.metrics?.mAP50)}</div>
              </div>
              <div className="kpi">
                <div className="label">mAP50-95</div>
                <div className="value">{fmtPct(detail.metrics?.["mAP50-95"])}</div>
              </div>
              <div className="kpi">
                <div className="label">Precision / Recall</div>
                <div className="value" style={{ fontSize: 16 }}>
                  {fmtPct(detail.metrics?.precision)} / {fmtPct(detail.metrics?.recall)}
                </div>
              </div>
              <div className="kpi">
                <div className="label"><Clock size={11} /> {detail.status === "InProgress" ? "ETA" : "Duration"}</div>
                <div className="value">
                  {detail.status === "InProgress"
                    ? (detail.etaSec ? fmtDur(detail.etaSec) : "—")
                    : (detail.startedAt && detail.endedAt
                        ? fmtDur(Math.floor((new Date(detail.endedAt) - new Date(detail.startedAt)) / 1000))
                        : "—")}
                </div>
                <div className="sub">{chartData.length ? `${chartData.length} epochs logged` : "no epoch log yet"}</div>
              </div>
            </div>
          </div>

          {chartData.length > 0 ? (
            <>
              <div className="card">
                <h2>
                  Training loss per epoch
                  {lossDelta != null && (
                    <span className={"badge " + (lossDelta < 0 ? "ok" : "warn")}>
                      {lossDelta < 0 ? <TrendingDown size={11} /> : <TrendingUp size={11} />}
                      {lossDelta.toFixed(1)}%
                    </span>
                  )}
                </h2>
                <div style={{ height: 260 }}>
                  <ResponsiveContainer>
                    <LineChart data={chartData}>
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
                <h2>Validation mAP per epoch</h2>
                <div style={{ height: 260 }}>
                  <ResponsiveContainer>
                    <LineChart data={chartData}>
                      <CartesianGrid stroke="#262c3a" strokeDasharray="3 3" />
                      <XAxis dataKey="epoch" stroke="#8a93a6" fontSize={11} />
                      <YAxis stroke="#8a93a6" fontSize={11} domain={[0, 1]} />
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
            </>
          ) : detail.status === "Completed" ? (
            <div className="card">
              <div className="notice">
                Loss curves require <code className="inline">results.csv</code> in the job output — this artifact is uploaded by newer
                training runs only. <b>Re-train</b> with the patched <code className="inline">scripts/train.py</code> to populate the
                per-epoch chart above.
              </div>
            </div>
          ) : (
            <div className="card"><p className="muted">Loss curves will appear once the first epoch finishes. Refreshes every 30s while the job runs.</p></div>
          )}

          <div className="card">
            <h2><FileText size={13} /> Artifacts ({detail.artifacts.length})</h2>
            <p className="muted" style={{ fontSize: 12 }}>{detail.artifactS3}</p>
            <div className="scrollbox">
              <table>
                <thead><tr><th>Key</th><th>Size</th><th>Modified</th></tr></thead>
                <tbody>
                  {detail.artifacts.map(a => (
                    <tr key={a.key}>
                      <td className="mono">{a.key.replace(/.*\//, "")}</td>
                      <td>{fmtSize(a.size)}</td>
                      <td className="muted" style={{ fontSize: 12 }}>{new Date(a.lastModified).toLocaleString()}</td>
                    </tr>
                  ))}
                  {detail.artifacts.length === 0 && (
                    <tr><td colSpan="3" className="muted">No artifacts yet (job still running).</td></tr>
                  )}
                </tbody>
              </table>
            </div>
            {detail.hasBestPt && detail.status === "Completed" && (
              <div style={{ marginTop: 14 }}>
                <button className="primary" disabled={deploying} onClick={() => onDeploy(detail.name)}>
                  <Rocket size={13} /> Deploy <span className="mono">best.pt</span> to live endpoint
                </button>
              </div>
            )}
          </div>
        </>
      )}
      {selected && detailLoading && <div className="card muted">Loading job detail…</div>}
    </>
  );
}
