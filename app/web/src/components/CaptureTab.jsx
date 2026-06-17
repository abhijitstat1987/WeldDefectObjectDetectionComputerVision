import React, { useEffect, useState } from "react";
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid } from "recharts";
import { fetchCapture } from "../api";

export default function CaptureTab() {
  const [data, setData]       = useState(null);
  const [sample, setSample]   = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError]     = useState(null);

  async function load() {
    setLoading(true); setError(null);
    try { setData(await fetchCapture()); }
    catch (e) { setError(e.response?.data?.message || e.message); }
    finally { setLoading(false); }
  }
  useEffect(() => { load(); }, []);

  async function viewSample(key) {
    setLoading(true);
    try { setSample(await fetchCapture(key)); }
    catch (e) { setError(e.response?.data?.message || e.message); }
    finally { setLoading(false); }
  }

  return (
    <>
      <div className="card">
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <h3 style={{ margin: 0 }}>SageMaker data capture</h3>
          <button className="ghost" onClick={load} disabled={loading}>{loading ? "…" : "Refresh"}</button>
        </div>
        {error && <div className="error" style={{ marginTop: 12 }}>{error}</div>}
        {data && (
          <>
            <div className="grid grid-3" style={{ marginTop: 16 }}>
              <div className="kpi"><div className="label">Total capture files</div><div className="value">{data.summary.totalFiles}</div></div>
              <div className="kpi"><div className="label">Total bytes</div><div className="value">{(data.summary.totalBytes / 1024).toFixed(1)} KB</div></div>
              <div className="kpi"><div className="label">Days with data</div><div className="value">{data.summary.days}</div></div>
            </div>
            <div className="kpi sub" style={{ marginTop: 8 }}>
              s3://{data.bucket}/{data.prefix}
            </div>
          </>
        )}
      </div>

      {data && data.byDay.length > 0 && (
        <div className="card">
          <h2>Captures per day</h2>
          <div style={{ height: 200 }}>
            <ResponsiveContainer>
              <BarChart data={data.byDay}>
                <CartesianGrid stroke="#262c3a" strokeDasharray="3 3" />
                <XAxis dataKey="day" stroke="#8a93a6" fontSize={11} />
                <YAxis stroke="#8a93a6" fontSize={11} />
                <Tooltip contentStyle={{ background: "#1d2230", border: "1px solid #262c3a", borderRadius: 6 }} />
                <Bar dataKey="count" fill="#5b8def" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {data && (
        <div className="card">
          <h2>Latest capture files</h2>
          {data.latest.length === 0 ? (
            <p style={{ color: "var(--muted)" }}>
              No captures yet. Invoke the endpoint a few times (Inference tab) and the next sampling window will land here.
              Capture is asynchronous — give it ~1 minute after the first invocation.
            </p>
          ) : (
            <table>
              <thead><tr><th>Key</th><th>Size</th><th>Modified</th><th></th></tr></thead>
              <tbody>
                {data.latest.map(f => (
                  <tr key={f.key}>
                    <td style={{ fontFamily: "monospace", fontSize: 12 }}>{f.key}</td>
                    <td>{f.size} B</td>
                    <td style={{ color: "var(--muted)", fontSize: 12 }}>{new Date(f.lastModified).toLocaleString()}</td>
                    <td><button className="ghost" onClick={() => viewSample(f.key)}>Inspect</button></td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      )}

      {sample && (
        <div className="card">
          <h2>Sample record</h2>
          <div className="kpi sub" style={{ marginBottom: 8 }}>{sample.key} — {sample.bytes} B</div>
          <pre>{sample.firstRecord
            ? JSON.stringify(sample.firstRecord, null, 2)
            : sample.rawFirstLine}</pre>
        </div>
      )}
    </>
  );
}
