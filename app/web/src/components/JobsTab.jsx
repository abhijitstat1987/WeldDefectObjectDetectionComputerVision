import React, { useEffect, useState } from "react";
import { fetchJobs } from "../api";

const STATUS_BADGE = {
  Completed: "ok", InProgress: "warn", Stopping: "warn",
  Failed: "bad", Stopped: "bad",
};

function fmtDur(sec) {
  if (sec == null) return "—";
  const h = Math.floor(sec / 3600);
  const m = Math.floor((sec % 3600) / 60);
  const s = sec % 60;
  return h > 0 ? `${h}h ${m}m` : m > 0 ? `${m}m ${s}s` : `${s}s`;
}

export default function JobsTab() {
  const [data, setData]       = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError]     = useState(null);

  async function load() {
    setLoading(true); setError(null);
    try { setData(await fetchJobs(20)); }
    catch (e) { setError(e.response?.data?.message || e.message); }
    finally { setLoading(false); }
  }
  useEffect(() => { load(); }, []);

  return (
    <>
      <div className="card">
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <h3 style={{ margin: 0 }}>Recent training-via-processing jobs</h3>
          <button className="ghost" onClick={load} disabled={loading}>{loading ? "…" : "Refresh"}</button>
        </div>
        {error && <div className="error" style={{ marginTop: 12 }}>{error}</div>}

        {data && (
          <table style={{ marginTop: 16 }}>
            <thead>
              <tr>
                <th>Job name</th><th>Status</th><th>Instance</th>
                <th>Started</th><th>Duration</th><th>Est. cost</th>
              </tr>
            </thead>
            <tbody>
              {data.jobs.map(j => (
                <tr key={j.name}>
                  <td style={{ fontFamily: "monospace", fontSize: 12 }}>{j.name}</td>
                  <td><span className={"badge " + (STATUS_BADGE[j.status] || "muted")}>{j.status}</span></td>
                  <td>{j.instance}</td>
                  <td style={{ color: "var(--muted)", fontSize: 12 }}>
                    {j.startedAt ? new Date(j.startedAt).toLocaleString() : "—"}
                  </td>
                  <td>{fmtDur(j.durationSec)}</td>
                  <td>{j.costUsdEstimate != null ? `$${j.costUsdEstimate.toFixed(4)}` : "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
        {data && data.jobs.length === 0 && (
          <p style={{ color: "var(--muted)" }}>No <code>weld-train-proc-*</code> jobs found yet.</p>
        )}
      </div>

      {data && data.trainingJobs.length > 0 && (
        <div className="card">
          <h2>Native SageMaker training jobs</h2>
          <table>
            <thead><tr><th>Name</th><th>Status</th><th>Created</th><th>Ended</th></tr></thead>
            <tbody>
              {data.trainingJobs.map(t => (
                <tr key={t.name}>
                  <td style={{ fontFamily: "monospace", fontSize: 12 }}>{t.name}</td>
                  <td><span className={"badge " + (STATUS_BADGE[t.status] || "muted")}>{t.status}</span></td>
                  <td style={{ color: "var(--muted)", fontSize: 12 }}>{new Date(t.createdAt).toLocaleString()}</td>
                  <td style={{ color: "var(--muted)", fontSize: 12 }}>{t.endedAt ? new Date(t.endedAt).toLocaleString() : "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </>
  );
}
