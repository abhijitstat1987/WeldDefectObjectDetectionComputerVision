import React, { useEffect, useState } from "react";
import { Rocket, RefreshCw, Terminal, CheckCircle2, XCircle, Loader2 } from "lucide-react";
import { fetchTraining, fetchDeployJobs, fetchDeployJob, postDeploy } from "../api";

const STATUS = { SUCCEEDED: "ok", RUNNING: "info", FAILED: "bad" };

function fmtAgo(ts) {
  if (!ts) return "—";
  const s = Math.floor((Date.now() - ts) / 1000);
  if (s < 60) return `${s}s ago`;
  if (s < 3600) return `${Math.floor(s/60)}m ago`;
  if (s < 86400) return `${Math.floor(s/3600)}h ago`;
  return `${Math.floor(s/86400)}d ago`;
}

export default function DeployTab() {
  const [trainList, setTrainList] = useState(null);
  const [deploys, setDeploys]     = useState(null);
  const [selectedJob, setSelectedJob] = useState("");
  const [enableCapture, setEnableCapture] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);
  const [openLogId, setOpenLogId] = useState(null);
  const [openLog, setOpenLog] = useState(null);

  async function load() {
    setError(null);
    try {
      const [t, d] = await Promise.all([fetchTraining(), fetchDeployJobs()]);
      setTrainList(t);
      setDeploys(d);
    } catch (e) { setError(e.response?.data?.message || e.message); }
  }
  useEffect(() => { load(); const t = setInterval(load, 10_000); return () => clearInterval(t); }, []);

  // Live-tail log of an open deploy
  useEffect(() => {
    if (!openLogId) { setOpenLog(null); return; }
    let cancelled = false;
    const tick = async () => {
      try {
        const d = await fetchDeployJob(openLogId);
        if (!cancelled) setOpenLog(d);
      } catch {}
    };
    tick();
    const t = setInterval(tick, 2_500);
    return () => { cancelled = true; clearInterval(t); };
  }, [openLogId]);

  const completedJobs = (trainList?.jobs || []).filter(j => j.status === "Completed");

  async function onLaunch() {
    if (!selectedJob) return;
    setBusy(true); setError(null);
    try {
      const r = await postDeploy(selectedJob, enableCapture);
      setOpenLogId(r.id);
      await load();
    } catch (e) {
      setError(e.response?.data?.message || e.message);
    } finally { setBusy(false); }
  }

  return (
    <>
      <div className="card">
        <h2><Rocket size={13} /> Ship a checkpoint to the live endpoint</h2>
        <p className="muted" style={{ fontSize: 13 }}>
          Picks <code className="inline">best.pt</code> from the chosen training job, packages it as a SageMaker
          model tar, and calls <code className="inline">UpdateEndpoint</code> on
          <code className="inline"> weld-defect-endpoint</code>. The endpoint stays in service throughout.
        </p>

        <div className="grid grid-3" style={{ marginTop: 16 }}>
          <div>
            <div className="kpi"><div className="label">Checkpoint</div></div>
            <select value={selectedJob} onChange={e => setSelectedJob(e.target.value)} style={{ width: "100%", marginTop: 4 }}>
              <option value="">— pick a completed training job —</option>
              {completedJobs.map(j => (
                <option key={j.name} value={j.name}>
                  {j.name} · mAP50 {j.metrics?.mAP50 != null ? `${(j.metrics.mAP50*100).toFixed(1)}%` : "n/a"}
                </option>
              ))}
            </select>
          </div>
          <div>
            <div className="kpi"><div className="label">Data capture</div></div>
            <label style={{ display: "flex", alignItems: "center", gap: 8, marginTop: 8 }}>
              <input type="checkbox" checked={enableCapture} onChange={e => setEnableCapture(e.target.checked)} />
              <span>Enable 30% sampling</span>
            </label>
          </div>
          <div style={{ alignSelf: "end" }}>
            <button className="primary" disabled={!selectedJob || busy} onClick={onLaunch}>
              {busy ? <span className="spinner" /> : <Rocket size={13} />}
              Deploy
            </button>
          </div>
        </div>

        {error && <div className="error" style={{ marginTop: 12 }}>{error}</div>}
      </div>

      <div className="card">
        <div className="card-row">
          <h3 style={{ margin: 0 }}>Recent deploys</h3>
          <button className="ghost" onClick={load}><RefreshCw size={13} /> Refresh</button>
        </div>
        {!deploys ? <p className="muted">loading…</p> :
         deploys.deploys.length === 0 ? <p className="muted">No deploy attempts yet. Launch one above.</p> :
         <table style={{ marginTop: 12 }}>
           <thead>
             <tr><th>ID</th><th>Job</th><th>Capture</th><th>Status</th><th>Started</th><th>Took</th><th></th></tr>
           </thead>
           <tbody>
             {deploys.deploys.map(d => (
               <tr key={d.id}>
                 <td className="mono">{d.id}</td>
                 <td className="mono">{d.jobName}</td>
                 <td>{d.enableCapture ? "yes" : "no"}</td>
                 <td>
                   <span className={"badge " + (STATUS[d.status] || "muted")}>
                     <span className="dot" />
                     {d.status === "RUNNING" && <Loader2 size={11} className="spinner" />}
                     {d.status === "SUCCEEDED" && <CheckCircle2 size={11} />}
                     {d.status === "FAILED" && <XCircle size={11} />}
                     {d.status}
                   </span>
                 </td>
                 <td className="muted" style={{ fontSize: 12 }}>{fmtAgo(d.startedAt)}</td>
                 <td>{d.endedAt ? `${Math.round((d.endedAt - d.startedAt)/1000)}s` : "—"}</td>
                 <td>
                   <button className="ghost" onClick={() => setOpenLogId(d.id)}>
                     <Terminal size={12} /> Log
                   </button>
                 </td>
               </tr>
             ))}
           </tbody>
         </table>}
      </div>

      {openLogId && openLog && (
        <div className="modal-backdrop" onClick={(e) => { if (e.target.className === "modal-backdrop") setOpenLogId(null); }}>
          <div className="modal">
            <div className="modal-head">
              <h3>
                <Terminal size={15} style={{ verticalAlign: -2 }} /> Deploy {openLog.id}{" "}
                <span className={"badge " + (STATUS[openLog.status] || "muted")}>{openLog.status}</span>
              </h3>
              <button className="ghost" onClick={() => setOpenLogId(null)}>Close</button>
            </div>
            <div className="modal-body">
              <div className="muted" style={{ fontSize: 12, marginBottom: 10 }}>
                Job: <span className="mono">{openLog.jobName}</span> · capture: {openLog.enableCapture ? "on" : "off"}
              </div>
              <div className="log-stream">
                {openLog.log.length === 0 ? "Waiting for output…" : openLog.log.map((l, i) => (
                  <div key={i} className="log-line">{l.line}</div>
                ))}
              </div>
            </div>
          </div>
        </div>
      )}
    </>
  );
}
