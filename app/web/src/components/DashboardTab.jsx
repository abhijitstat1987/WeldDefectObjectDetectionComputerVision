import React, { useEffect, useState } from "react";
import {
  Activity, CheckCircle2, AlertTriangle, XCircle, Server,
  Database, Cpu, DollarSign, Bell, Box, ExternalLink,
} from "lucide-react";
import { fetchStatus, fetchHealth, fetchCapture, fetchTraining, fetchCost } from "../api";

function StatusPill({ state }) {
  const map = { OK: "ok", InService: "ok", Completed: "ok",
                ALARM: "bad", Failed: "bad",
                InProgress: "info", Stopping: "warn", INSUFFICIENT_DATA: "warn" };
  const cls = map[state] || "muted";
  return <span className={"badge " + cls}><span className="dot" />{state || "—"}</span>;
}

function Tile({ icon: Icon, label, value, sub, accent, action }) {
  return (
    <div className="card tight">
      <div className="kpi">
        <div className="label">
          <Icon size={13} /> {label}
        </div>
        <div className="value" style={accent ? { color: `var(--${accent})` } : undefined}>{value}</div>
        {sub && <div className="sub">{sub}</div>}
        {action}
      </div>
    </div>
  );
}

export default function DashboardTab() {
  const [status, setStatus]     = useState(null);
  const [health, setHealth]     = useState(null);
  const [capture, setCapture]   = useState(null);
  const [training, setTraining] = useState(null);
  const [cost, setCost]         = useState(null);
  const [errors, setErrors]     = useState({});
  const [loading, setLoading]   = useState(false);

  async function load() {
    setLoading(true);
    const tasks = [
      ["status",   fetchStatus()],
      ["health",   fetchHealth(24)],
      ["capture",  fetchCapture()],
      ["training", fetchTraining()],
      ["cost",     fetchCost(7)],
    ];
    const errs = {};
    const setters = { status: setStatus, health: setHealth, capture: setCapture, training: setTraining, cost: setCost };
    await Promise.all(tasks.map(async ([k, p]) => {
      try { setters[k](await p); }
      catch (e) { errs[k] = e.response?.data?.message || e.message; }
    }));
    setErrors(errs);
    setLoading(false);
  }
  useEffect(() => { load(); }, []);

  const inService = health?.endpoint?.status === "InService";
  const alarmsBad = (health?.alarms || []).filter(a => a.state === "ALARM").length;
  const alarmsOk  = (health?.alarms || []).filter(a => a.state === "OK").length;
  const captureFiles = capture?.summary?.totalFiles ?? 0;
  const captureKB    = ((capture?.summary?.totalBytes ?? 0) / 1024).toFixed(1);
  const allJobs   = training?.jobs || [];
  const runningJob = allJobs.find(j => j.status === "InProgress");
  const lastDone  = allJobs.find(j => j.status === "Completed");
  const totalCost = cost?.grandTotalUsd ?? 0;
  const lastInvCount = (health?.metrics?.invocations || []).reduce((a, b) => a + (b.v || 0), 0);

  return (
    <>
      <div className="grid grid-4">
        <Tile icon={Server}    label="Endpoint"
              value={inService ? "Healthy" : (health?.endpoint?.status || "—")}
              accent={inService ? "good" : "bad"}
              sub={health ? `${health.endpoint.instanceType} × ${health.endpoint.instanceCount}` : "loading…"} />
        <Tile icon={Bell}      label="Alarms"
              value={alarmsBad ? `${alarmsBad} ALARM` : `${alarmsOk} OK`}
              accent={alarmsBad ? "bad" : "good"}
              sub={`${(health?.alarms || []).length} configured`} />
        <Tile icon={Database}  label="Data capture"
              value={captureFiles}
              sub={`${captureKB} KB across ${capture?.summary?.days || 0} day(s)`} />
        <Tile icon={Activity}  label="Invocations (24h)"
              value={lastInvCount}
              sub="Sum across all 5-min buckets" />
        <Tile icon={Cpu}       label="Training jobs"
              value={allJobs.length}
              sub={runningJob ? `${runningJob.name.slice(-12)} running` : (lastDone ? `last: ${lastDone.name.slice(-12)}` : "no jobs yet")} />
        <Tile icon={Box}       label="Model"
              value={lastDone?.metrics?.mAP50 != null ? `mAP50 ${(lastDone.metrics.mAP50*100).toFixed(1)}%` : "—"}
              sub={lastDone ? `from ${lastDone.name.slice(-12)}` : "no completed runs"} />
        <Tile icon={DollarSign} label="Cost (7d)"
              value={`$${totalCost.toFixed(2)}`}
              sub={cost?.window ? `${cost.window.start} → ${cost.window.end}` : "—"} />
        <Tile icon={CheckCircle2} label="Bucket"
              value={status?.bucket ? "Connected" : "—"}
              accent="good"
              sub={<span className="mono" style={{ fontSize: 11 }}>{status?.bucket || ""}</span>} />
      </div>

      <div className="card">
        <h2><Activity size={13} /> Component status</h2>
        <table>
          <thead><tr><th>Component</th><th>State</th><th>Detail</th></tr></thead>
          <tbody>
            <tr>
              <td><b>SageMaker endpoint</b></td>
              <td><StatusPill state={health?.endpoint?.status} /></td>
              <td className="muted">
                {health ? `${health.endpoint.configName} · capture ${health.endpoint.dataCapture?.enabled ? `${health.endpoint.dataCapture.samplingPct}%` : "off"}` : errors.health || "—"}
              </td>
            </tr>
            {(health?.alarms || []).map(a => (
              <tr key={a.name}>
                <td className="mono">{a.name}</td>
                <td><StatusPill state={a.state} /></td>
                <td className="muted">{a.metric}</td>
              </tr>
            ))}
            <tr>
              <td><b>Data capture pipeline</b></td>
              <td>{captureFiles > 0 ? <StatusPill state="OK" /> : <span className="badge muted"><span className="dot"/>NO DATA</span>}</td>
              <td className="muted">{capture ? `${captureFiles} JSONL files in s3://${capture.bucket}/${capture.prefix}` : errors.capture || "—"}</td>
            </tr>
            <tr>
              <td><b>Training (in flight)</b></td>
              <td>{runningJob ? <StatusPill state="InProgress" /> : <span className="badge muted"><span className="dot"/>IDLE</span>}</td>
              <td className="muted">{runningJob ? `${runningJob.name} · ${runningJob.instance}` : (lastDone ? `last completed ${new Date(lastDone.endedAt).toLocaleString()}` : "—")}</td>
            </tr>
            <tr>
              <td><b>Cost Explorer</b></td>
              <td>{cost ? <StatusPill state="OK" /> : <span className="badge muted"><span className="dot"/>—</span>}</td>
              <td className="muted">{cost ? `last 7 days · $${totalCost.toFixed(2)}` : errors.cost || "Enable Cost Explorer in the AWS console once"}</td>
            </tr>
            <tr>
              <td><b>S3 bucket</b></td>
              <td><StatusPill state="OK" /></td>
              <td className="muted mono">{status?.bucket || "—"}</td>
            </tr>
            <tr>
              <td><b>CloudFront edge</b></td>
              <td><StatusPill state="OK" /></td>
              <td className="muted">{typeof window !== "undefined" ? window.location.host : "—"}</td>
            </tr>
          </tbody>
        </table>
      </div>

      <div className="grid grid-2">
        <div className="card">
          <h2><Cpu size={13} /> Latest training jobs</h2>
          {!training ? <p className="muted">{errors.training || "loading…"}</p> :
           allJobs.length === 0 ? <p className="muted">No <code className="inline">weld-train-proc-*</code> jobs yet.</p> :
           <table>
             <thead><tr><th>Name</th><th>Status</th><th>mAP50</th></tr></thead>
             <tbody>
               {allJobs.slice(0, 5).map(j => (
                 <tr key={j.name}>
                   <td className="mono">…{j.name.slice(-18)}</td>
                   <td><StatusPill state={j.status} /></td>
                   <td>{j.metrics?.mAP50 != null ? `${(j.metrics.mAP50*100).toFixed(1)}%` : "—"}</td>
                 </tr>
               ))}
             </tbody>
           </table>}
        </div>

        <div className="card">
          <h2><Bell size={13} /> Quick actions</h2>
          <p className="muted">From the sidebar:</p>
          <ul style={{ paddingLeft: 18, lineHeight: 1.9, color: "var(--muted)", fontSize: 13 }}>
            <li><b style={{ color: "var(--text)" }}>Inference</b> — send a JPEG / PNG to the endpoint.</li>
            <li><b style={{ color: "var(--text)" }}>Training</b> — inspect loss curves + mAP per job.</li>
            <li><b style={{ color: "var(--text)" }}>Deploy</b> — ship any completed checkpoint live.</li>
            <li><b style={{ color: "var(--text)" }}>S3 Browser</b> — walk the project bucket.</li>
            <li><b style={{ color: "var(--text)" }}>Architecture / Setup</b> — system map + how to reproduce.</li>
          </ul>
          <button className="ghost" onClick={load} disabled={loading} style={{ marginTop: 10 }}>
            {loading ? <span className="spinner" /> : null} Refresh all
          </button>
        </div>
      </div>
    </>
  );
}
