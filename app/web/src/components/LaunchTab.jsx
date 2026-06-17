import React, { useEffect, useMemo, useState } from "react";
import {
  Rocket, Settings, Image as ImageIcon, RefreshCw, Trash2, StopCircle, Activity,
} from "lucide-react";
import { postLaunch, fetchLaunchQueue, postLaunchStop, postLaunchClearQueue } from "../api";

const MODELS = [
  { key: "yolov8n",        label: "YOLOv8 Nano",     family: "yolo" },
  { key: "yolov8s",        label: "YOLOv8 Small",    family: "yolo" },
  { key: "yolov8m",        label: "YOLOv8 Medium",   family: "yolo" },
  { key: "fasterrcnn_r50", label: "Faster R-CNN R50", family: "torchvision" },
  { key: "retinanet_r50",  label: "RetinaNet R50",    family: "torchvision" },
];

const INSTANCES = [
  { value: "ml.g4dn.xlarge",  label: "ml.g4dn.xlarge  (T4 16GB)  $0.736/h" },
  { value: "ml.g4dn.2xlarge", label: "ml.g4dn.2xlarge (T4 16GB)  $0.94/h" },
  { value: "ml.g5.xlarge",    label: "ml.g5.xlarge    (A10 24GB) $1.408/h" },
];

const STATUS_BADGE = {
  pending:   "muted",
  waiting:   "warn",
  submitted: "info",
  failed:    "bad",
};

const DEFAULT_HP = {
  epochs:        30,
  imgsz:         640,
  batch:         8,
  workers:       4,
  optimizer:     "AdamW",
  lr0:           0.001,
  momentum:      0.937,
  weight_decay:  0.0005,
  warmup_epochs: 3,
  patience:      10,
};

const DEFAULT_AUG = {
  hsv_h:     0.015,
  hsv_s:     0.7,
  hsv_v:     0.4,
  degrees:   0.0,
  translate: 0.1,
  scale:     0.5,
  shear:     0.0,
  fliplr:    0.5,
  flipud:    0.0,
  mosaic:    1.0,
  mixup:     0.0,
};

const INSTANCE_RATE = {
  "ml.g4dn.xlarge":  0.736,
  "ml.g4dn.2xlarge": 0.94,
  "ml.g5.xlarge":    1.408,
};

function NumField({ label, value, onChange, step = "any", min, hint }) {
  return (
    <label style={{ display: "block", marginBottom: 8 }}>
      <div style={{ fontSize: 11, color: "var(--muted)", marginBottom: 2 }}>{label}</div>
      <input className="input" type="number" step={step} min={min}
             value={value} onChange={e => onChange(e.target.value === "" ? "" : Number(e.target.value))} />
      {hint && <div style={{ fontSize: 10, color: "var(--muted)", marginTop: 2 }}>{hint}</div>}
    </label>
  );
}

export default function LaunchTab() {
  const [selected, setSelected] = useState(["yolov8n"]);
  const [hp, setHp]      = useState(DEFAULT_HP);
  const [aug, setAug]    = useState(DEFAULT_AUG);
  const [instance, setInstance] = useState("ml.g4dn.xlarge");
  const [useSpot, setUseSpot]   = useState(true);
  const [maxRunHrs, setMaxRunHrs] = useState(2);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState(null);
  const [okMsg, setOkMsg] = useState(null);
  const [queue, setQueue] = useState(null);
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [showAug, setShowAug] = useState(false);

  async function loadQueue() {
    try { setQueue(await fetchLaunchQueue()); }
    catch (e) { /* non-fatal */ }
  }
  useEffect(() => {
    loadQueue();
    const t = setInterval(loadQueue, 15_000);
    return () => clearInterval(t);
  }, []);

  function toggleModel(key) {
    setSelected(s => s.includes(key) ? s.filter(x => x !== key) : [...s, key]);
  }

  const costEstimatePerModel = useMemo(() => {
    const rate = INSTANCE_RATE[instance] || 1.0;
    const hrs  = Math.min(maxRunHrs, Math.max(0.25, (hp.epochs || 30) / 60 * 0.5)); // ~0.5h per 60 epochs (very rough)
    const spotMult = useSpot ? 0.3 : 1.0;
    return rate * hrs * spotMult;
  }, [instance, useSpot, hp.epochs, maxRunHrs]);

  async function submit() {
    if (!selected.length) { setError("Pick at least one model."); return; }
    setError(null); setOkMsg(null); setSubmitting(true);
    try {
      const body = {
        models: selected.map(k => ({ key: k })),
        hyperparameters: hp,
        augmentation:    aug,
        epochs:          hp.epochs,
        instanceType:    instance,
        useSpot,
        maxRunSec:       Math.round(maxRunHrs * 3600),
      };
      const r = await postLaunch(body);
      setOkMsg(`Enqueued ${r.enqueued.length} job(s). Queue size: ${r.queueSize}.`);
      loadQueue();
    } catch (e) {
      setError(e.response?.data?.message || e.response?.data?.error || e.message);
    } finally { setSubmitting(false); }
  }

  async function stop(jobName) {
    if (!window.confirm(`Stop ${jobName}? Spot/billed time is non-refundable.`)) return;
    try { await postLaunchStop(jobName); loadQueue(); }
    catch (e) { setError(e.message); }
  }

  async function clearPending() {
    if (!window.confirm("Remove all pending entries (already-submitted jobs keep running)?")) return;
    try { await postLaunchClearQueue(); loadQueue(); }
    catch (e) { setError(e.message); }
  }

  return (
    <>
      <div className="page-head">
        <h1><Rocket size={18} /> Launch training</h1>
        <span className="muted">Configure model + hyperparameters + augmentation, then dispatch SageMaker training jobs from the UI.</span>
      </div>

      {error  && <div className="card bad"><b>Error:</b> {error}</div>}
      {okMsg  && <div className="card ok">{okMsg}</div>}

      <div className="grid grid-2">
        {/* ---- Model selection ---- */}
        <div className="card">
          <h2><Settings size={14} /> 1. Models</h2>
          <p className="muted" style={{ fontSize: 11, marginTop: 0 }}>
            Pick one or more. Jobs run <b>sequentially</b> (account GPU quota = 1).
            Each job is prefixed <code className="inline">weld-scr-</code> and appears in the Live Training tab.
          </p>
          <div style={{ display: "grid", gap: 6 }}>
            {MODELS.map(m => (
              <label key={m.key} style={{
                display: "flex", alignItems: "center", gap: 8, padding: 8,
                border: "1px solid var(--bd)", borderRadius: 6,
                background: selected.includes(m.key) ? "var(--bg-3)" : undefined,
                cursor: "pointer",
              }}>
                <input type="checkbox"
                       checked={selected.includes(m.key)}
                       onChange={() => toggleModel(m.key)} />
                <div>
                  <div style={{ fontWeight: 600 }}>{m.label}</div>
                  <div className="muted" style={{ fontSize: 11 }}>{m.key} · {m.family}</div>
                </div>
              </label>
            ))}
          </div>
        </div>

        {/* ---- Hyperparameters ---- */}
        <div className="card">
          <h2><Settings size={14} /> 2. Training</h2>
          <div className="grid grid-2" style={{ gap: 12 }}>
            <NumField label="Epochs"        value={hp.epochs}        onChange={v => setHp({ ...hp, epochs: v })} min={1} />
            <NumField label="Image size"    value={hp.imgsz}         onChange={v => setHp({ ...hp, imgsz: v })} min={64} />
            <NumField label="Batch"         value={hp.batch}         onChange={v => setHp({ ...hp, batch: v })} min={1} />
            <NumField label="Workers"       value={hp.workers}       onChange={v => setHp({ ...hp, workers: v })} min={0} />
            <label>
              <div style={{ fontSize: 11, color: "var(--muted)", marginBottom: 2 }}>Optimizer</div>
              <select className="input" value={hp.optimizer} onChange={e => setHp({ ...hp, optimizer: e.target.value })}>
                <option>AdamW</option><option>Adam</option><option>SGD</option><option>RMSProp</option>
              </select>
            </label>
            <NumField label="Learning rate (lr0)" value={hp.lr0} onChange={v => setHp({ ...hp, lr0: v })} step="0.0001" min={0.00001} />
          </div>
          <button className="btn sm" style={{ marginTop: 8 }} onClick={() => setShowAdvanced(s => !s)}>
            {showAdvanced ? "Hide advanced" : "Show advanced"}
          </button>
          {showAdvanced && (
            <div className="grid grid-2" style={{ gap: 12, marginTop: 8 }}>
              <NumField label="Momentum"        value={hp.momentum}      onChange={v => setHp({ ...hp, momentum: v })} step="0.001" />
              <NumField label="Weight decay"    value={hp.weight_decay}  onChange={v => setHp({ ...hp, weight_decay: v })} step="0.0001" />
              <NumField label="Warmup epochs"   value={hp.warmup_epochs} onChange={v => setHp({ ...hp, warmup_epochs: v })} min={0} />
              <NumField label="Patience (early-stop)" value={hp.patience} onChange={v => setHp({ ...hp, patience: v })} min={0} />
            </div>
          )}
        </div>
      </div>

      <div className="grid grid-2" style={{ marginTop: 16 }}>
        {/* ---- Augmentation ---- */}
        <div className="card">
          <h2><ImageIcon size={14} /> 3. Augmentation
            <button className="btn xs" style={{ marginLeft: 8 }} onClick={() => setShowAug(s => !s)}>
              {showAug ? "Hide" : "Show"}
            </button>
            <button className="btn xs" style={{ marginLeft: 6 }} onClick={() => setAug(DEFAULT_AUG)}>
              Reset
            </button>
          </h2>
          <p className="muted" style={{ fontSize: 11, marginTop: 0 }}>
            YOLOv8 augmentations. Ignored by torchvision models.
          </p>
          {showAug && (
            <div className="grid grid-3" style={{ gap: 10 }}>
              <NumField label="HSV-H"     value={aug.hsv_h}     onChange={v => setAug({ ...aug, hsv_h: v })} step="0.001" />
              <NumField label="HSV-S"     value={aug.hsv_s}     onChange={v => setAug({ ...aug, hsv_s: v })} step="0.01" />
              <NumField label="HSV-V"     value={aug.hsv_v}     onChange={v => setAug({ ...aug, hsv_v: v })} step="0.01" />
              <NumField label="Degrees"   value={aug.degrees}   onChange={v => setAug({ ...aug, degrees: v })} step="0.1" />
              <NumField label="Translate" value={aug.translate} onChange={v => setAug({ ...aug, translate: v })} step="0.01" />
              <NumField label="Scale"     value={aug.scale}     onChange={v => setAug({ ...aug, scale: v })} step="0.01" />
              <NumField label="Shear"     value={aug.shear}     onChange={v => setAug({ ...aug, shear: v })} step="0.1" />
              <NumField label="Flip LR"   value={aug.fliplr}    onChange={v => setAug({ ...aug, fliplr: v })} step="0.01" />
              <NumField label="Flip UD"   value={aug.flipud}    onChange={v => setAug({ ...aug, flipud: v })} step="0.01" />
              <NumField label="Mosaic"    value={aug.mosaic}    onChange={v => setAug({ ...aug, mosaic: v })} step="0.01" />
              <NumField label="MixUp"     value={aug.mixup}     onChange={v => setAug({ ...aug, mixup: v })} step="0.01" />
            </div>
          )}
        </div>

        {/* ---- Infra + Submit ---- */}
        <div className="card">
          <h2><Activity size={14} /> 4. Infra &amp; cost</h2>
          <label style={{ display: "block", marginBottom: 8 }}>
            <div style={{ fontSize: 11, color: "var(--muted)", marginBottom: 2 }}>Instance type</div>
            <select className="input" value={instance} onChange={e => setInstance(e.target.value)}>
              {INSTANCES.map(i => <option key={i.value} value={i.value}>{i.label}</option>)}
            </select>
          </label>
          <NumField label="Max runtime (hours)" value={maxRunHrs} onChange={v => setMaxRunHrs(v)} step="0.5" min={0.25} />
          <label style={{ display: "flex", alignItems: "center", gap: 8, marginTop: 8 }}>
            <input type="checkbox" checked={useSpot} onChange={e => setUseSpot(e.target.checked)} />
            <span>Use Managed Spot (~70% cheaper, interruptible)</span>
          </label>

          <div style={{ marginTop: 14, padding: 10, background: "var(--bg-2)", borderRadius: 6 }}>
            <div className="muted" style={{ fontSize: 11 }}>Estimated cost / model (very rough)</div>
            <div style={{ fontSize: 22, fontWeight: 700, color: useSpot ? "var(--good)" : undefined }}>
              ${costEstimatePerModel.toFixed(3)}
            </div>
            <div className="muted" style={{ fontSize: 11 }}>
              {selected.length} model(s) selected → total ≈ <b>${(costEstimatePerModel * selected.length).toFixed(3)}</b>
            </div>
          </div>

          <button className="btn primary" disabled={submitting || !selected.length}
                  style={{ marginTop: 14, width: "100%" }}
                  onClick={submit}>
            <Rocket size={14} /> {submitting ? "Submitting…" : `Launch ${selected.length} training job(s)`}
          </button>
        </div>
      </div>

      {/* ---- Queue ---- */}
      <div className="card" style={{ marginTop: 16 }}>
        <div className="card-row">
          <h2 style={{ margin: 0 }}><Activity size={14} /> Queue</h2>
          <div>
            <button className="btn sm" onClick={loadQueue}><RefreshCw size={11} /> Refresh</button>
            <button className="btn sm" onClick={clearPending} style={{ marginLeft: 6 }}>
              <Trash2 size={11} /> Clear pending
            </button>
          </div>
        </div>
        <table>
          <thead>
            <tr>
              <th>#</th><th>Model</th><th>Status</th><th>Job</th><th>Queued</th><th>Submitted</th><th>Action</th>
            </tr>
          </thead>
          <tbody>
            {(queue?.queue || []).slice().reverse().map((q, i) => (
              <tr key={i}>
                <td className="muted">{(queue.queue.length - i)}</td>
                <td><span className="badge">{q.modelKey}</span></td>
                <td><span className={"badge " + (STATUS_BADGE[q.status] || "ok")}>{q.status}</span></td>
                <td className="mono" style={{ fontSize: 11 }}>{q.jobName || "—"}</td>
                <td className="muted" style={{ fontSize: 11 }}>{q.queuedAt ? new Date(q.queuedAt).toLocaleTimeString() : "—"}</td>
                <td className="muted" style={{ fontSize: 11 }}>{q.submittedAt ? new Date(q.submittedAt).toLocaleTimeString() : "—"}</td>
                <td>
                  {q.jobName && q.status === "submitted" && (
                    <button className="btn xs" onClick={() => stop(q.jobName)}>
                      <StopCircle size={11} /> Stop
                    </button>
                  )}
                  {q.error && <span className="badge bad" title={q.error}>error</span>}
                </td>
              </tr>
            ))}
            {(!queue || queue.queue.length === 0) && (
              <tr><td colSpan="7" className="muted">No jobs queued yet.</td></tr>
            )}
          </tbody>
        </table>
        {queue?.lastTick && (
          <div className="muted" style={{ fontSize: 11, marginTop: 6 }}>
            worker last tick: {new Date(queue.lastTick).toLocaleTimeString()} · worker {queue.workerRunning ? "running" : "idle"}
          </div>
        )}
      </div>
    </>
  );
}
