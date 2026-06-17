import React, { useEffect, useState } from "react";
import {
  LineChart, Line, XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid, BarChart, Bar,
} from "recharts";
import { fetchHealth } from "../api";

const ALARM_BADGE = { OK: "ok", ALARM: "bad", INSUFFICIENT_DATA: "warn" };

function shortTime(iso) { return new Date(iso).toISOString().slice(11, 16); }

function Chart({ data, dataKey, color, label, unit }) {
  return (
    <div className="card">
      <h2>{label}</h2>
      <div style={{ height: 200 }}>
        <ResponsiveContainer>
          <LineChart data={data}>
            <CartesianGrid stroke="#262c3a" strokeDasharray="3 3" />
            <XAxis dataKey="t" tickFormatter={shortTime} stroke="#8a93a6" fontSize={11} />
            <YAxis stroke="#8a93a6" fontSize={11} />
            <Tooltip contentStyle={{ background: "#1d2230", border: "1px solid #262c3a", borderRadius: 6 }}
                     labelFormatter={shortTime}
                     formatter={(v) => v == null ? "—" : `${Number(v).toFixed(2)} ${unit || ""}`} />
            <Line type="monotone" dataKey={dataKey} stroke={color} dot={false} strokeWidth={2} isAnimationActive={false} />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}

export default function HealthTab() {
  const [data, setData]     = useState(null);
  const [hours, setHours]   = useState(24);
  const [error, setError]   = useState(null);
  const [loading, setLoading] = useState(false);

  async function load() {
    setLoading(true); setError(null);
    try { setData(await fetchHealth(hours)); }
    catch (e) { setError(e.response?.data?.message || e.message); }
    finally { setLoading(false); }
  }
  useEffect(() => { load(); /* eslint-disable-next-line */ }, [hours]);

  return (
    <>
      <div className="card">
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <h3 style={{ margin: 0 }}>Endpoint</h3>
          <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
            <span style={{ color: "var(--muted)", fontSize: 12 }}>window:</span>
            {[1, 6, 24, 72].map(h => (
              <button key={h} className={h === hours ? "primary" : "ghost"} onClick={() => setHours(h)}>{h}h</button>
            ))}
            <button className="ghost" onClick={load} disabled={loading}>{loading ? "…" : "Refresh"}</button>
          </div>
        </div>

        {error && <div className="error" style={{ marginTop: 12 }}>{error}</div>}

        {data && (
          <div className="grid grid-4" style={{ marginTop: 16 }}>
            <div className="kpi">
              <div className="label">Status</div>
              <div className="value">
                <span className={"badge " + (data.endpoint.status === "InService" ? "ok" : "warn")}>
                  {data.endpoint.status}
                </span>
              </div>
              <div className="sub">{data.endpoint.instanceType} × {data.endpoint.instanceCount}</div>
            </div>
            <div className="kpi">
              <div className="label">Data capture</div>
              <div className="value">
                {data.endpoint.dataCapture?.enabled
                  ? <span className="badge ok">ENABLED</span>
                  : <span className="badge muted">OFF</span>}
              </div>
              <div className="sub">{data.endpoint.dataCapture?.samplingPct ?? 0}% sampling</div>
            </div>
            <div className="kpi">
              <div className="label">Created</div>
              <div className="value" style={{ fontSize: 14 }}>{new Date(data.endpoint.createdAt).toLocaleString()}</div>
              <div className="sub">last modified {new Date(data.endpoint.lastModifiedAt).toLocaleString()}</div>
            </div>
            <div className="kpi">
              <div className="label">Endpoint config</div>
              <div className="value" style={{ fontSize: 13, fontFamily: "monospace" }}>{data.endpoint.configName}</div>
              <div className="sub">{data.endpoint.dataCapture?.destinationS3Uri || "—"}</div>
            </div>
          </div>
        )}
      </div>

      {data && (
        <div className="card">
          <h2>CloudWatch alarms</h2>
          {data.alarms.length === 0 ? (
            <p style={{ color: "var(--muted)" }}>No alarms found. Run <code>python -m scripts.enable_monitoring</code>.</p>
          ) : (
            <table>
              <thead><tr><th>Alarm</th><th>State</th><th>Metric</th><th>Reason</th></tr></thead>
              <tbody>
                {data.alarms.map(a => (
                  <tr key={a.name}>
                    <td style={{ fontFamily: "monospace" }}>{a.name}</td>
                    <td><span className={"badge " + (ALARM_BADGE[a.state] || "muted")}>{a.state}</span></td>
                    <td>{a.metric}</td>
                    <td style={{ color: "var(--muted)", fontSize: 12 }}>{a.reason}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      )}

      {data && (
        <div className="grid grid-2">
          <Chart data={data.metrics.invocations}    dataKey="v" color="#5b8def" label="Invocations (sum / 5min)" unit="req" />
          <Chart data={data.metrics.modelLatencyMs} dataKey="v" color="#2ec27e" label="Model latency (avg)"      unit="ms" />
          <Chart data={data.metrics.errors4xx}      dataKey="v" color="#f5a524" label="4XX errors"               unit="" />
          <Chart data={data.metrics.errors5xx}      dataKey="v" color="#e5484d" label="5XX errors"               unit="" />
          <Chart data={data.metrics.cpuPct}         dataKey="v" color="#a259ff" label="CPU utilisation"          unit="%" />
          <Chart data={data.metrics.memPct}         dataKey="v" color="#06b6d4" label="Memory utilisation"       unit="%" />
        </div>
      )}
    </>
  );
}
