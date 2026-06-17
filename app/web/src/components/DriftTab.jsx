import React, { useEffect, useMemo, useState } from "react";
import {
  LineChart, Line, XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid, Legend,
  BarChart, Bar, Cell,
} from "recharts";
import { fetchDrift } from "../api";

function shortHour(iso) { return new Date(iso).toISOString().slice(5, 13).replace("T", " "); }
const fmtPct = v => v == null ? "—" : `${(Number(v) * 100).toFixed(1)}%`;
const fmtDur = sec => {
  if (sec == null) return "—";
  const h = Math.floor(sec / 3600), m = Math.floor((sec % 3600) / 60), s = sec % 60;
  return h ? `${h}h ${m}m` : m ? `${m}m ${s}s` : `${s}s`;
};

function DeltaBadge({ pct }) {
  if (pct == null || isNaN(pct)) return <span className="badge muted">n/a</span>;
  const abs = Math.abs(pct);
  const cls = abs < 5 ? "ok" : abs < 20 ? "warn" : "bad";
  const sign = pct >= 0 ? "+" : "";
  return <span className={"badge " + cls}>{sign}{pct.toFixed(1)}%</span>;
}

export default function DriftTab() {
  const [data, setData]       = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError]     = useState(null);

  async function load() {
    setLoading(true); setError(null);
    try { setData(await fetchDrift(50)); }
    catch (e) { setError(e.response?.data?.message || e.message); }
    finally { setLoading(false); }
  }
  useEffect(() => { load(); }, []);

  const d = data;

  return (
    <>
      <div className="card">
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <h3 style={{ margin: 0 }}>Model output drift (from data capture)</h3>
          <button className="ghost" onClick={load} disabled={loading}>{loading ? "…" : "Refresh"}</button>
        </div>
        <p style={{ color: "var(--muted)", fontSize: 13 }}>
          Lightweight drift signal derived directly from the JSONL responses captured by the endpoint.
          Compares the most recent quartile of inference windows against the earliest quartile.
          This complements (and is cheaper than) a full SageMaker Model Monitor schedule.
        </p>
        {error && <div className="error">{error}</div>}

        {d && (
          <div className="grid grid-3" style={{ marginTop: 16 }}>
            <div className="kpi">
              <div className="label">Files scanned / records</div>
              <div className="value">{d.filesScanned} / {d.recordsParsed}</div>
            </div>
            <div className="kpi">
              <div className="label">Confidence drift (tail vs head)</div>
              <div className="value"><DeltaBadge pct={d.drift?.confidenceDeltaPct} /></div>
              <div className="sub">
                {d.drift ? `${(d.drift.headWindow.meanTop1*100).toFixed(1)}% → ${(d.drift.tailWindow.meanTop1*100).toFixed(1)}%` : "need more data"}
              </div>
            </div>
            <div className="kpi">
              <div className="label">Detection-rate drift</div>
              <div className="value"><DeltaBadge pct={d.drift?.detectionDeltaPct} /></div>
              <div className="sub">
                {d.drift ? `${d.drift.headWindow.meanDetections.toFixed(2)} → ${d.drift.tailWindow.meanDetections.toFixed(2)} per image` : "need more data"}
              </div>
            </div>
          </div>
        )}
      </div>

      {d && d.series.length > 0 ? (
        <>
          <div className="card">
            <h2>Mean top-1 confidence (per hour)</h2>
            <div style={{ height: 220 }}>
              <ResponsiveContainer>
                <LineChart data={d.series}>
                  <CartesianGrid stroke="#262c3a" strokeDasharray="3 3" />
                  <XAxis dataKey="hour" tickFormatter={shortHour} stroke="#8a93a6" fontSize={11} />
                  <YAxis stroke="#8a93a6" fontSize={11} domain={[0, 1]} />
                  <Tooltip contentStyle={{ background: "#1d2230", border: "1px solid #262c3a", borderRadius: 6 }}
                           labelFormatter={shortHour}
                           formatter={v => v == null ? "—" : `${(Number(v)*100).toFixed(1)}%`} />
                  <Line type="monotone" dataKey="meanTop1Conf" stroke="#2ec27e" dot={false} strokeWidth={2} isAnimationActive={false} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
          <div className="card">
            <h2>Mean detections per image (per hour)</h2>
            <div style={{ height: 220 }}>
              <ResponsiveContainer>
                <LineChart data={d.series}>
                  <CartesianGrid stroke="#262c3a" strokeDasharray="3 3" />
                  <XAxis dataKey="hour" tickFormatter={shortHour} stroke="#8a93a6" fontSize={11} />
                  <YAxis stroke="#8a93a6" fontSize={11} />
                  <Tooltip contentStyle={{ background: "#1d2230", border: "1px solid #262c3a", borderRadius: 6 }}
                           labelFormatter={shortHour}
                           formatter={v => Number(v).toFixed(2)} />
                  <Line type="monotone" dataKey="meanDetections" stroke="#5b8def" dot={false} strokeWidth={2} isAnimationActive={false} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
        </>
      ) : d && (
        <div className="card">
          <p style={{ color: "var(--muted)" }}>
            No parsed capture records yet. Invoke the endpoint several times from the Inference tab; capture is asynchronous and lands in S3 within ~1 min.
          </p>
        </div>
      )}

      <ModelHistory models={d?.models} currentEndpoint={d?.currentEndpoint} />
    </>
  );
}

// ---------------------------------------------------------------------------
// Model performance history — current + old completed training jobs
// ---------------------------------------------------------------------------
function ModelHistory({ models, currentEndpoint }) {
  const [metric, setMetric] = useState("mAP50");
  const list = models || [];

  const chartData = useMemo(
    () => list.map(m => ({
      name: m.name.replace(/^weld-(scr|tune|fin|train-proc)-?/, ""),
      fullName: m.name,
      isCurrent: !!m.isCurrent,
      mAP50: m.mAP50,
      mAP:   m.mAP,
      precision: m.precision,
      recall:    m.recall,
    })),
    [list]
  );

  const bestRow = useMemo(() => {
    let row = null;
    for (const m of list) {
      const v = m[metric];
      if (v == null) continue;
      if (!row || v > row[metric]) row = m;
    }
    return row;
  }, [list, metric]);

  return (
    <div className="card">
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 16 }}>
        <h3 style={{ margin: 0 }}>Model performance history <span className="muted" style={{ fontWeight: 400, fontSize: 12 }}>({list.length} completed)</span></h3>
        <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
          <span className="muted" style={{ fontSize: 12 }}>Metric</span>
          <select value={metric} onChange={e => setMetric(e.target.value)} className="ghost" style={{ padding: "4px 8px" }}>
            <option value="mAP50">mAP@0.5</option>
            <option value="mAP">mAP@0.5:0.95</option>
            <option value="precision">Precision</option>
            <option value="recall">Recall</option>
          </select>
        </div>
      </div>
      <p style={{ color: "var(--muted)", fontSize: 13, marginTop: 6 }}>
        Final validation metric from each completed training job (parsed from CloudWatch logs and S3 <code className="inline">metrics.json</code>).
        Compare the <b>current live model</b> against every previously-trained candidate to spot regression or selection bias.
      </p>

      {currentEndpoint && (
        <div className="notice" style={{ marginTop: 12 }}>
          <b>Live endpoint:</b> <code className="inline">{currentEndpoint.endpointName}</code> ({currentEndpoint.endpointStatus})
          {currentEndpoint.modelDataS3 && (
            <> &middot; model: <span className="mono" style={{ fontSize: 11 }}>{currentEndpoint.modelDataS3}</span></>
          )}
        </div>
      )}

      {list.length === 0 ? (
        <p className="muted" style={{ marginTop: 16 }}>No completed training jobs found yet. Run one from the <b>Launch</b> tab.</p>
      ) : (
        <>
          <div style={{ height: 280, marginTop: 16 }}>
            <ResponsiveContainer>
              <BarChart data={chartData} margin={{ top: 8, right: 8, left: 0, bottom: 60 }}>
                <CartesianGrid stroke="#262c3a" strokeDasharray="3 3" />
                <XAxis dataKey="name" stroke="#8a93a6" fontSize={10} interval={0} angle={-30} textAnchor="end" height={70} />
                <YAxis stroke="#8a93a6" fontSize={11} domain={[0, 1]} tickFormatter={v => `${(v*100).toFixed(0)}%`} />
                <Tooltip
                  contentStyle={{ background: "#1d2230", border: "1px solid #262c3a", borderRadius: 6 }}
                  formatter={v => v == null ? "—" : `${(Number(v)*100).toFixed(1)}%`}
                  labelFormatter={(_, payload) => payload?.[0]?.payload?.fullName || ""}
                />
                <Bar dataKey={metric} name={metric}>
                  {chartData.map((d, i) => (
                    <Cell key={i} fill={d.isCurrent ? "#34d399" : "#5b8def"} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>

          {bestRow && (
            <div className="notice" style={{ marginTop: 8 }}>
              <b>Best so far ({metric}):</b> <span className="mono">{bestRow.name}</span> → {fmtPct(bestRow[metric])}
              {bestRow.isCurrent
                ? <span className="badge ok" style={{ marginLeft: 8 }}>LIVE</span>
                : <span className="badge warn" style={{ marginLeft: 8 }}>not deployed</span>}
            </div>
          )}

          <div className="scrollbox" style={{ marginTop: 16 }}>
            <table>
              <thead>
                <tr>
                  <th>Job</th><th>Model</th><th>Kind</th>
                  <th>mAP@0.5</th><th>mAP@0.5:0.95</th>
                  <th>Precision</th><th>Recall</th>
                  <th>Duration</th><th>Cost</th><th>Completed</th>
                </tr>
              </thead>
              <tbody>
                {[...list].sort((a, b) => new Date(b.completedAt) - new Date(a.completedAt)).map(m => (
                  <tr key={m.name} style={{ background: m.isCurrent ? "rgba(52,211,153,0.08)" : undefined }}>
                    <td className="mono" style={{ fontSize: 11 }}>
                      {m.name}
                      {m.isCurrent  && <span className="badge ok"   style={{ marginLeft: 6 }}>LIVE</span>}
                      {m.isPromoted && !m.isCurrent && <span className="badge info" style={{ marginLeft: 6 }}>promoted</span>}
                    </td>
                    <td className="mono" style={{ fontSize: 11 }}>{m.modelKey}</td>
                    <td><span className="badge muted">{m.kind}</span></td>
                    <td>{fmtPct(m.mAP50)}</td>
                    <td>{fmtPct(m.mAP)}</td>
                    <td>{fmtPct(m.precision)}</td>
                    <td>{fmtPct(m.recall)}</td>
                    <td>{fmtDur(m.durationSec)}</td>
                    <td>{m.costUsdEstimate != null ? `$${m.costUsdEstimate.toFixed(4)}` : "—"}</td>
                    <td className="muted" style={{ fontSize: 12 }}>{m.completedAt ? new Date(m.completedAt).toLocaleString() : "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </div>
  );
}
