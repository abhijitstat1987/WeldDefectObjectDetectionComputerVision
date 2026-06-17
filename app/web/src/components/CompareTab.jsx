import React, { useEffect, useMemo, useState } from "react";
import {
  LineChart, Line, XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid, Legend,
  BarChart, Bar,
} from "recharts";
import {
  GitCompare, RefreshCw, Rocket, Trophy, Zap, Clock, DollarSign,
} from "lucide-react";
import { fetchScreen, fetchScreenJob, postDeployArtifact } from "../api";

const MODEL_COLOR = {
  yolov8n: "#34d399", yolov8s: "#6c8cff", yolov8m: "#a78bfa",
  fasterrcnn_r50: "#fbbf24", retinanet_r50: "#f87171",
};
const colorFor = key => MODEL_COLOR[key] || "#38bdf8";

const fmtPct = v => v == null ? "—" : `${(Number(v) * 100).toFixed(2)}%`;
const fmtNum = (v, d = 3) => v == null ? "—" : Number(v).toFixed(d);
const fmtDur = sec => {
  if (sec == null) return "—";
  const h = Math.floor(sec / 3600), m = Math.floor((sec % 3600) / 60);
  return h ? `${h}h ${m}m` : `${m}m`;
};

const METRICS = [
  { key: "mAP50",     label: "mAP50",      better: "max" },
  { key: "mAP",       label: "mAP50-95",   better: "max" },
  { key: "precision", label: "Precision",  better: "max" },
  { key: "recall",    label: "Recall",     better: "max" },
  { key: "total",     label: "Train loss", better: "min" },
];

function best(curves, key, better) {
  const vals = (curves || []).map(c => c[key]).filter(v => v != null && isFinite(v));
  if (!vals.length) return null;
  return better === "min" ? Math.min(...vals) : Math.max(...vals);
}

export default function CompareTab() {
  const [list, setList]         = useState(null);
  const [loading, setLoading]   = useState(false);
  const [error, setError]       = useState(null);
  const [selected, setSelected] = useState([]);    // [jobName]
  const [details, setDetails]   = useState({});    // { jobName: detail }
  const [metric, setMetric]     = useState("mAP50");
  const [filter, setFilter]     = useState("Completed");

  async function loadList() {
    setLoading(true); setError(null);
    try {
      const r = await fetchScreen(50);
      setList(r);
    } catch (e) {
      setError(e.response?.data?.message || e.message);
    } finally { setLoading(false); }
  }
  useEffect(() => { loadList(); }, []);

  // Default-select the latest Completed jobs (one per model) once on first load
  useEffect(() => {
    if (selected.length || !list?.jobs?.length) return;
    const seen = new Set();
    const pick = [];
    for (const j of list.jobs) {
      if (j.status !== "Completed") continue;
      if (seen.has(j.modelKey)) continue;
      seen.add(j.modelKey);
      pick.push(j.name);
      if (pick.length >= 4) break;
    }
    if (pick.length) setSelected(pick);
  }, [list]);

  // Lazy-load details for every selected job
  useEffect(() => {
    let cancelled = false;
    (async () => {
      const next = { ...details };
      let changed = false;
      for (const name of selected) {
        if (next[name]) continue;
        try {
          next[name] = await fetchScreenJob(name, 0);
          changed = true;
        } catch { /* ignore */ }
      }
      // Drop unselected
      for (const k of Object.keys(next)) {
        if (!selected.includes(k)) { delete next[k]; changed = true; }
      }
      if (!cancelled && changed) setDetails(next);
    })();
    return () => { cancelled = true; };
  }, [selected]);

  const filteredJobs = useMemo(() => {
    if (!list?.jobs) return [];
    if (filter === "All") return list.jobs;
    return list.jobs.filter(j => j.status === filter);
  }, [list, filter]);

  function toggle(name) {
    setSelected(s => s.includes(name) ? s.filter(x => x !== name) : [...s, name]);
  }

  // Build overlay data: x = epoch, y = metric for each selected job
  const overlayData = useMemo(() => {
    const maxEpochs = Math.max(0, ...Object.values(details).map(d => d?.curves?.length || 0));
    const rows = [];
    for (let e = 1; e <= maxEpochs; e++) {
      const row = { epoch: e };
      for (const [name, d] of Object.entries(details)) {
        const c = d?.curves?.[e - 1];
        if (c && c[metric] != null) row[name] = c[metric];
      }
      rows.push(row);
    }
    return rows;
  }, [details, metric]);

  // Summary table — one row per selected job, with best metrics, time, cost
  const summary = useMemo(() => {
    return selected.map(name => {
      const j = list?.jobs?.find(x => x.name === name);
      const d = details[name];
      return {
        name,
        modelKey:    j?.modelKey || d?.modelKey,
        status:      j?.status,
        epochs:      j?.epochs ?? d?.epochsTotal,
        durationSec: j?.durationSec,
        billableSec: j?.billableSec,
        cost:        j?.costUsdEstimate,
        useSpot:     j?.useSpot,
        modelDataS3: j?.modelDataS3,
        instance:    j?.instance,
        bestMap50:   best(d?.curves, "mAP50",     "max"),
        bestMap:     best(d?.curves, "mAP",       "max"),
        bestPrec:    best(d?.curves, "precision", "max"),
        bestRec:     best(d?.curves, "recall",    "max"),
        finalLoss:   d?.curves?.length ? d.curves[d.curves.length - 1].total : null,
      };
    });
  }, [selected, details, list]);

  // Find winner per metric (for highlighting)
  function winnerFor(field, better) {
    const vals = summary.map(s => s[field]).filter(v => v != null);
    if (!vals.length) return null;
    return better === "min" ? Math.min(...vals) : Math.max(...vals);
  }
  const winMap50 = winnerFor("bestMap50",  "max");
  const winMap   = winnerFor("bestMap",    "max");
  const winPrec  = winnerFor("bestPrec",   "max");
  const winRec   = winnerFor("bestRec",    "max");
  const winLoss  = winnerFor("finalLoss",  "min");
  const winCost  = winnerFor("cost",       "min");
  const winTime  = winnerFor("durationSec","min");

  // Bar chart data (best mAP50 + mAP per selected job)
  const barData = useMemo(() => summary.map(s => ({
    name: `${s.modelKey}\n${s.name.slice(-10)}`,
    mAP50: s.bestMap50,
    mAP:   s.bestMap,
    fill:  colorFor(s.modelKey),
  })), [summary]);

  async function deploy(s) {
    if (!s.modelDataS3) return;
    if (!window.confirm(`Deploy ${s.modelKey} (${s.name}) to the live endpoint?`)) return;
    try {
      const r = await postDeployArtifact({ modelDataS3: s.modelDataS3, modelKey: s.modelKey });
      alert(`${r.action} → ${r.endpointName}`);
    } catch (e) {
      alert(`Deploy failed: ${e.response?.data?.message || e.message}`);
    }
  }

  return (
    <>
      <div className="page-head">
        <h1><GitCompare size={18} /> Compare models</h1>
        <span className="muted">
          Pick 2+ training jobs to overlay metric curves, see best-epoch winners and one-click deploy the best one.
        </span>
      </div>

      {error && <div className="card bad">{error}</div>}

      {/* ---- Job picker ---- */}
      <div className="card">
        <div className="card-row">
          <h3 style={{ margin: 0 }}>1. Select training jobs ({selected.length} selected)</h3>
          <div>
            <select className="input" value={filter} onChange={e => setFilter(e.target.value)} style={{ marginRight: 8 }}>
              <option>Completed</option><option>InProgress</option><option>All</option>
            </select>
            <button className="btn sm" onClick={loadList} disabled={loading}>
              <RefreshCw size={11} /> Reload
            </button>
            {selected.length > 0 && (
              <button className="btn sm" style={{ marginLeft: 6 }} onClick={() => setSelected([])}>Clear</button>
            )}
          </div>
        </div>
        <div style={{ maxHeight: 280, overflowY: "auto", marginTop: 10 }}>
          <table>
            <thead>
              <tr>
                <th></th><th>Job</th><th>Model</th><th>Status</th>
                <th>Epochs</th><th>Duration</th><th>Cost est.</th>
              </tr>
            </thead>
            <tbody>
              {filteredJobs.map(j => (
                <tr key={j.name}
                    onClick={() => toggle(j.name)}
                    style={{
                      cursor: "pointer",
                      background: selected.includes(j.name) ? "var(--bg-3)" : undefined,
                    }}>
                  <td><input type="checkbox" checked={selected.includes(j.name)} readOnly /></td>
                  <td className="mono" style={{ fontSize: 11 }}>{j.name}</td>
                  <td><span className="badge" style={{ background: colorFor(j.modelKey) + "22", color: colorFor(j.modelKey) }}>{j.modelKey}</span></td>
                  <td>{j.status}</td>
                  <td>{j.epochs ?? "—"}</td>
                  <td>{fmtDur(j.durationSec)}</td>
                  <td>{j.costUsdEstimate != null ? `$${j.costUsdEstimate.toFixed(4)}` : "—"}</td>
                </tr>
              ))}
              {!filteredJobs.length && (
                <tr><td colSpan="7" className="muted">No jobs match filter <code className="inline">{filter}</code>.</td></tr>
              )}
            </tbody>
          </table>
        </div>
      </div>

      {selected.length === 0 && (
        <div className="card muted" style={{ textAlign: "center" }}>
          Select at least one job above to start comparing.
        </div>
      )}

      {selected.length > 0 && (
        <>
          {/* ---- Summary table ---- */}
          <div className="card" style={{ marginTop: 16 }}>
            <h3 style={{ marginTop: 0 }}><Trophy size={14} /> 2. Best-epoch summary</h3>
            <table>
              <thead>
                <tr>
                  <th>Model</th><th>Job</th>
                  <th>Best mAP50</th><th>Best mAP50-95</th>
                  <th>Best Prec.</th><th>Best Recall</th>
                  <th>Final loss</th>
                  <th>Duration</th><th>Cost</th><th>Deploy</th>
                </tr>
              </thead>
              <tbody>
                {summary.map(s => (
                  <tr key={s.name}>
                    <td><span className="badge" style={{ background: colorFor(s.modelKey) + "22", color: colorFor(s.modelKey) }}>{s.modelKey}</span></td>
                    <td className="mono" style={{ fontSize: 11 }}>{s.name.slice(-18)}</td>
                    <td style={{ fontWeight: s.bestMap50 === winMap50 ? 700 : 400, color: s.bestMap50 === winMap50 ? "var(--good)" : undefined }}>
                      {fmtPct(s.bestMap50)} {s.bestMap50 === winMap50 && winMap50 != null && <Trophy size={11} />}
                    </td>
                    <td style={{ fontWeight: s.bestMap === winMap ? 700 : 400, color: s.bestMap === winMap ? "var(--good)" : undefined }}>
                      {fmtPct(s.bestMap)}
                    </td>
                    <td style={{ color: s.bestPrec === winPrec ? "var(--good)" : undefined }}>{fmtPct(s.bestPrec)}</td>
                    <td style={{ color: s.bestRec  === winRec  ? "var(--good)" : undefined }}>{fmtPct(s.bestRec)}</td>
                    <td style={{ color: s.finalLoss === winLoss ? "var(--good)" : undefined }}>{fmtNum(s.finalLoss)}</td>
                    <td style={{ color: s.durationSec === winTime ? "var(--good)" : undefined }}>{fmtDur(s.durationSec)}</td>
                    <td style={{ color: s.cost === winCost ? "var(--good)" : undefined }}>
                      {s.cost != null ? `$${s.cost.toFixed(4)}` : "—"}
                    </td>
                    <td>
                      {s.modelDataS3
                        ? <button className="btn xs" onClick={() => deploy(s)}><Rocket size={11} /> Deploy</button>
                        : <span className="muted" style={{ fontSize: 11 }}>—</span>}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
            <div className="muted" style={{ fontSize: 11, marginTop: 6 }}>
              Bold + <Trophy size={10} /> marks the best value per metric. Lower is better for loss / duration / cost.
            </div>
          </div>

          {/* ---- Bar: best mAP per model ---- */}
          <div className="card" style={{ marginTop: 16 }}>
            <h3 style={{ marginTop: 0 }}><Zap size={14} /> 3. Best mAP per model</h3>
            <div style={{ width: "100%", height: 240 }}>
              <ResponsiveContainer>
                <BarChart data={barData}>
                  <CartesianGrid strokeDasharray="3 3" />
                  <XAxis dataKey="name" interval={0} tick={{ fontSize: 10 }} />
                  <YAxis domain={[0, 1]} tickFormatter={v => `${(v * 100).toFixed(0)}%`} />
                  <Tooltip formatter={v => fmtPct(v)} />
                  <Legend />
                  <Bar dataKey="mAP50" name="best mAP50" fill="#34d399" />
                  <Bar dataKey="mAP"   name="best mAP50-95" fill="#6c8cff" />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* ---- Overlay line chart ---- */}
          <div className="card" style={{ marginTop: 16 }}>
            <div className="card-row">
              <h3 style={{ margin: 0 }}><Zap size={14} /> 4. Per-epoch overlay</h3>
              <select className="input" value={metric} onChange={e => setMetric(e.target.value)}>
                {METRICS.map(m => <option key={m.key} value={m.key}>{m.label}</option>)}
              </select>
            </div>
            <div style={{ width: "100%", height: 320, marginTop: 8 }}>
              <ResponsiveContainer>
                <LineChart data={overlayData}>
                  <CartesianGrid strokeDasharray="3 3" />
                  <XAxis dataKey="epoch" />
                  <YAxis domain={metric === "total" ? ["auto", "auto"] : [0, 1]}
                         tickFormatter={v => metric === "total" ? v.toFixed(2) : `${(v * 100).toFixed(0)}%`} />
                  <Tooltip formatter={v => metric === "total" ? fmtNum(v) : fmtPct(v)} />
                  <Legend />
                  {selected.map(name => {
                    const j = list?.jobs?.find(x => x.name === name);
                    const color = colorFor(j?.modelKey);
                    return (
                      <Line key={name} type="monotone" dataKey={name}
                            name={`${j?.modelKey || ""} · ${name.slice(-10)}`}
                            stroke={color} strokeWidth={2} dot={false} connectNulls />
                    );
                  })}
                </LineChart>
              </ResponsiveContainer>
            </div>
            {overlayData.length === 0 && (
              <div className="muted" style={{ textAlign: "center", padding: 20 }}>
                No epoch metrics parsed yet for the selected jobs.
              </div>
            )}
          </div>

          {/* ---- KPI: time vs cost ---- */}
          <div className="grid grid-3" style={{ marginTop: 16 }}>
            <div className="kpi">
              <div className="label"><Clock size={11} /> Total compute time</div>
              <div className="value">{fmtDur(summary.reduce((s, x) => s + (x.durationSec || 0), 0))}</div>
            </div>
            <div className="kpi">
              <div className="label"><DollarSign size={11} /> Total cost (est.)</div>
              <div className="value">${summary.reduce((s, x) => s + (x.cost || 0), 0).toFixed(3)}</div>
            </div>
            <div className="kpi">
              <div className="label"><Trophy size={11} /> Best mAP50</div>
              <div className="value" style={{ color: "var(--good)" }}>
                {winMap50 != null ? fmtPct(winMap50) : "—"}
              </div>
            </div>
          </div>
        </>
      )}
    </>
  );
}
