import React, { useEffect, useState } from "react";
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid, Legend } from "recharts";
import { fetchCost } from "../api";

const COLOURS = ["#5b8def", "#2ec27e", "#f5a524", "#e5484d", "#a259ff", "#06b6d4", "#ec4899"];

export default function CostTab() {
  const [data, setData]       = useState(null);
  const [days, setDays]       = useState(7);
  const [loading, setLoading] = useState(false);
  const [error, setError]     = useState(null);

  async function load() {
    setLoading(true); setError(null); setData(null);
    try { setData(await fetchCost(days)); }
    catch (e) { setError(e.response?.data?.message || e.response?.data?.hint || e.message); }
    finally { setLoading(false); }
  }
  useEffect(() => { load(); /* eslint-disable-next-line */ }, [days]);

  // Build the recharts dataset: rows = day, columns = usage types
  const usageTypes = new Set();
  (data?.byDay || []).forEach(d => d.groups.forEach(g => usageTypes.add(g.usageType)));
  const chartData = (data?.byDay || []).map(d => {
    const row = { date: d.date };
    for (const u of usageTypes) {
      row[u] = d.groups.find(g => g.usageType === u)?.amount || 0;
    }
    return row;
  });
  const types = [...usageTypes];

  return (
    <>
      <div className="card">
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <h3 style={{ margin: 0 }}>Amazon SageMaker cost</h3>
          <div style={{ display: "flex", gap: 8 }}>
            {[7, 14, 30, 90].map(d => (
              <button key={d} className={d === days ? "primary" : "ghost"} onClick={() => setDays(d)}>{d}d</button>
            ))}
            <button className="ghost" onClick={load} disabled={loading}>{loading ? "…" : "Refresh"}</button>
          </div>
        </div>
        {error && <div className="error" style={{ marginTop: 12 }}>{error}</div>}
        {data && (
          <div className="grid grid-3" style={{ marginTop: 16 }}>
            <div className="kpi"><div className="label">Window</div><div className="value" style={{ fontSize: 14 }}>{data.window.start} → {data.window.end}</div></div>
            <div className="kpi"><div className="label">Total spend</div><div className="value">${data.grandTotalUsd.toFixed(2)}</div><div className="sub">unblended USD</div></div>
            <div className="kpi"><div className="label">Days with charges</div><div className="value">{(data.byDay || []).filter(d => d.total > 0).length}</div></div>
          </div>
        )}
      </div>

      {data && chartData.length > 0 && (
        <div className="card">
          <h2>Daily spend (stacked by usage type)</h2>
          <div style={{ height: 280 }}>
            <ResponsiveContainer>
              <BarChart data={chartData}>
                <CartesianGrid stroke="#262c3a" strokeDasharray="3 3" />
                <XAxis dataKey="date" stroke="#8a93a6" fontSize={11} />
                <YAxis stroke="#8a93a6" fontSize={11} />
                <Tooltip contentStyle={{ background: "#1d2230", border: "1px solid #262c3a", borderRadius: 6 }}
                         formatter={v => `$${Number(v).toFixed(4)}`} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                {types.map((t, i) => (
                  <Bar key={t} dataKey={t} stackId="a" fill={COLOURS[i % COLOURS.length]} />
                ))}
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {data && (
        <div className="card">
          <h2>Breakdown by day</h2>
          <table>
            <thead><tr><th>Date</th><th>Total</th><th>Top usage type</th></tr></thead>
            <tbody>
              {(data.byDay || []).map(d => (
                <tr key={d.date}>
                  <td>{d.date}</td>
                  <td>${d.total.toFixed(4)}</td>
                  <td style={{ color: "var(--muted)", fontSize: 12 }}>
                    {d.groups[0] ? `${d.groups[0].usageType} — $${d.groups[0].amount.toFixed(4)}` : "—"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </>
  );
}
