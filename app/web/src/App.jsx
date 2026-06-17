import React, { useEffect, useState } from "react";
import {
  LayoutDashboard, Wand2, HeartPulse, Database, LineChart, Cpu, Activity,
  Rocket, FolderTree, DollarSign, Network, BookOpen, FolderOpen, GitCompare, CheckCircle2,
} from "lucide-react";
import { fetchStatus } from "./api";

import DashboardTab     from "./components/DashboardTab.jsx";
import InferenceTab     from "./components/InferenceTab.jsx";
import HealthTab        from "./components/HealthTab.jsx";
import CaptureTab       from "./components/CaptureTab.jsx";
import DriftTab         from "./components/DriftTab.jsx";
import TrainingTab      from "./components/TrainingTab.jsx";
import LiveTrainingTab  from "./components/LiveTrainingTab.jsx";
import LaunchTab        from "./components/LaunchTab.jsx";
import CompareTab       from "./components/CompareTab.jsx";
import ValidationTab    from "./components/ValidationTab.jsx";
import DeployTab        from "./components/DeployTab.jsx";
import S3Tab            from "./components/S3Tab.jsx";
import CostTab          from "./components/CostTab.jsx";
import ArchitectureTab  from "./components/ArchitectureTab.jsx";
import SetupTab         from "./components/SetupTab.jsx";
import DocumentsTab     from "./components/DocumentsTab.jsx";

const SECTIONS = [
  {
    title: "Overview",
    items: [
      { key: "dashboard",    label: "Dashboard",      icon: LayoutDashboard, Comp: DashboardTab },
      { key: "architecture", label: "Architecture",   icon: Network,         Comp: ArchitectureTab },
    ],
  },
  {
    title: "Operate",
    items: [
      { key: "inference", label: "Inference",     icon: Wand2,       Comp: InferenceTab },
      { key: "validation", label: "Validation",   icon: CheckCircle2, Comp: ValidationTab },
      { key: "health",    label: "Endpoint",      icon: HeartPulse,  Comp: HealthTab },
      { key: "capture",   label: "Data Capture",  icon: Database,    Comp: CaptureTab },
      { key: "drift",     label: "Model Drift",   icon: LineChart,   Comp: DriftTab },
    ],
  },
  {
    title: "Build & Ship",
    items: [
      { key: "training",     label: "Training",     icon: Cpu,        Comp: TrainingTab },
      { key: "launch",       label: "Launch",       icon: Rocket,     Comp: LaunchTab },
      { key: "livetraining", label: "Live Training",icon: Activity,   Comp: LiveTrainingTab },
      { key: "compare",      label: "Compare",      icon: GitCompare, Comp: CompareTab },
      { key: "deploy",       label: "Deploy",       icon: Rocket,     Comp: DeployTab },
      { key: "s3",           label: "S3 Browser",   icon: FolderTree, Comp: S3Tab },
    ],
  },
  {
    title: "Insights",
    items: [
      { key: "cost",      label: "Cost",         icon: DollarSign, Comp: CostTab },
      { key: "documents", label: "Documents",    icon: FolderOpen, Comp: DocumentsTab },
      { key: "setup",     label: "Setup Guide",  icon: BookOpen,   Comp: SetupTab },
    ],
  },
];

const ALL_ITEMS = SECTIONS.flatMap(s => s.items);

export default function App() {
  const [tab, setTab]       = useState("dashboard");
  const [status, setStatus] = useState(null);
  const [err, setErr]       = useState(null);

  useEffect(() => {
    fetchStatus().then(setStatus).catch(e => setErr(e.message));
  }, []);

  const Active = ALL_ITEMS.find(i => i.key === tab)?.Comp || (() => null);
  const activeMeta = ALL_ITEMS.find(i => i.key === tab);

  return (
    <div className="app">
      <aside className="sidebar">
        <div className="brand">
          <div className="logo">W</div>
          <div>
            <div className="name">Weld Defect Ops</div>
            <div className="sub">AWS SageMaker MLOps</div>
          </div>
        </div>

        {SECTIONS.map(sec => (
          <React.Fragment key={sec.title}>
            <div className="nav-section">{sec.title}</div>
            {sec.items.map(it => {
              const Icon = it.icon;
              return (
                <div key={it.key}
                     className={"nav-item " + (it.key === tab ? "active" : "")}
                     onClick={() => setTab(it.key)}>
                  <Icon className="icon" />
                  <span>{it.label}</span>
                </div>
              );
            })}
          </React.Fragment>
        ))}

        <div className="meta">
          {status ? (
            <>
              <div>region: <b>{status.region}</b></div>
              <div>endpoint: <b>{status.endpoint}</b></div>
              <div>bucket: <b className="mono" style={{ wordBreak: "break-all" }}>{status.bucket}</b></div>
              <div>account: <b>{status.account}</b></div>
            </>
          ) : err ? (
            <div style={{ color: "var(--bad)" }}>backend offline: {err}</div>
          ) : <div>connecting…</div>}
        </div>
      </aside>

      <main className="main">
        <div className="page-head">
          <div>
            <h1>{activeMeta?.label || "Weld Defect Ops"}</h1>
            <div className="sub">{pageSub(tab)}</div>
          </div>
        </div>
        <Active status={status} />
      </main>
    </div>
  );
}

function pageSub(key) {
  return ({
    dashboard:    "Live status across every component of the pipeline.",
    architecture: "End-to-end view of the SageMaker → CloudFront stack.",
    inference:    "Send an image to the live endpoint and inspect detections.",
    health:       "Endpoint state, alarms and CloudWatch metrics.",
    capture:      "Inputs/outputs captured from the live endpoint.",
    drift:        "Confidence and detection-count trends over time.",
    training:     "Training jobs, loss curves, mAP and downloadable artifacts.",
    deploy:       "Ship a trained checkpoint to the live endpoint.",
    s3:           "Browse every artifact in the project bucket.",
    cost:         "AWS spend over the last week, by service.",
    documents:    "Downloadable project, technical, deployment and guideline PDFs.",
    setup:        "Step-by-step walkthrough to reproduce this stack.",
  })[key] || "";
}

