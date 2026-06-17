import React from "react";
import {
  Image, Database, Cpu, Boxes, Cloud, Server, Globe, Lock,
  Activity, Bell, BarChart3, Shield, Box, Workflow,
} from "lucide-react";
import DocDownloadCard from "./DocDownloadCard.jsx";

// Each node: id, x, y, width, height, label, sub, Icon, color
const NODES = [
  // Row 1 — Data plane
  { id: "user",      x: 30,  y: 30,  w: 160, h: 70, title: "Browser / cURL", sub: "Image upload",       Icon: Image,    tag: "Client" },
  { id: "cf",        x: 240, y: 30,  w: 160, h: 70, title: "CloudFront",     sub: "TLS · *.cloudfront.net", Icon: Globe, tag: "Edge" },
  { id: "ec2",       x: 450, y: 30,  w: 200, h: 70, title: "EC2 t3.micro",   sub: "nginx + Express + React", Icon: Server, tag: "App" },
  { id: "sm",        x: 700, y: 30,  w: 200, h: 70, title: "SageMaker Endpoint", sub: "ml.t2.medium · YOLOv8", Icon: Cpu, tag: "Inference" },

  // Row 2 — Storage & training
  { id: "s3raw",     x: 30,  y: 170, w: 160, h: 80, title: "S3 · raw/",       sub: "train / valid / test labels",  Icon: Database, tag: "Dataset" },
  { id: "smproc",    x: 240, y: 170, w: 200, h: 80, title: "Processing Job",  sub: "ml.t3.xlarge · train.py",      Icon: Workflow, tag: "Training" },
  { id: "s3out",     x: 490, y: 170, w: 200, h: 80, title: "S3 · outputs/",   sub: "best.pt · metrics.json · results.csv", Icon: Boxes, tag: "Artifacts" },
  { id: "s3cap",     x: 740, y: 170, w: 200, h: 80, title: "S3 · monitoring/", sub: "Captured JSONL (30% sampling)", Icon: Database, tag: "Capture" },

  // Row 3 — Observability & control
  { id: "cw",        x: 30,  y: 310, w: 200, h: 80, title: "CloudWatch",      sub: "Logs · Metrics · 3 alarms",    Icon: Activity, tag: "Observability" },
  { id: "alarms",    x: 280, y: 310, w: 160, h: 80, title: "Alarms",          sub: "5xx · 4xx · latency",          Icon: Bell,     tag: "Alerts" },
  { id: "ce",        x: 490, y: 310, w: 200, h: 80, title: "Cost Explorer",   sub: "Daily $ by usage type",        Icon: BarChart3, tag: "FinOps" },
  { id: "iam",       x: 740, y: 310, w: 200, h: 80, title: "IAM + KMS",       sub: "Encrypted bucket · scoped roles", Icon: Shield, tag: "Security" },
];

const EDGES = [
  ["user", "cf"], ["cf", "ec2"], ["ec2", "sm"],
  ["s3raw", "smproc"], ["smproc", "s3out"], ["s3out", "sm"],
  ["sm", "s3cap"],
  ["sm", "cw"], ["cw", "alarms"],
];

function nodeCenter(n, side) {
  if (side === "right")  return { x: n.x + n.w,    y: n.y + n.h / 2 };
  if (side === "left")   return { x: n.x,          y: n.y + n.h / 2 };
  if (side === "top")    return { x: n.x + n.w/2,  y: n.y };
  if (side === "bottom") return { x: n.x + n.w/2,  y: n.y + n.h };
  return { x: n.x + n.w/2, y: n.y + n.h/2 };
}

function pickSides(a, b) {
  // Horizontal preference if mostly side-by-side
  const dx = (b.x + b.w/2) - (a.x + a.w/2);
  const dy = (b.y + b.h/2) - (a.y + a.h/2);
  if (Math.abs(dx) > Math.abs(dy)) {
    return dx > 0 ? ["right", "left"] : ["left", "right"];
  } else {
    return dy > 0 ? ["bottom", "top"] : ["top", "bottom"];
  }
}

function ArchSVG() {
  const W = 980, H = 420;
  return (
    <svg viewBox={`0 0 ${W} ${H}`} style={{ width: "100%", height: "auto", borderRadius: 10, background: "var(--bg)" }}>
      <defs>
        <marker id="arrow" markerWidth="9" markerHeight="9" refX="8" refY="4.5" orient="auto">
          <polygon points="0 0, 9 4.5, 0 9" fill="#6c8cff" />
        </marker>
        <linearGradient id="nodegrad" x1="0" x2="0" y1="0" y2="1">
          <stop offset="0%" stopColor="#1f2435" />
          <stop offset="100%" stopColor="#181d2a" />
        </linearGradient>
      </defs>

      {/* edges */}
      {EDGES.map(([a, b], i) => {
        const A = NODES.find(n => n.id === a);
        const B = NODES.find(n => n.id === b);
        const [sa, sb] = pickSides(A, B);
        const p1 = nodeCenter(A, sa);
        const p2 = nodeCenter(B, sb);
        const c1x = sa === "right" || sa === "left" ? (p1.x + p2.x) / 2 : p1.x;
        const c1y = sa === "right" || sa === "left" ? p1.y : (p1.y + p2.y) / 2;
        const c2x = sb === "right" || sb === "left" ? (p1.x + p2.x) / 2 : p2.x;
        const c2y = sb === "right" || sb === "left" ? p2.y : (p1.y + p2.y) / 2;
        return (
          <path key={i}
                d={`M ${p1.x} ${p1.y} C ${c1x} ${c1y} ${c2x} ${c2y} ${p2.x} ${p2.y}`}
                fill="none" stroke="#6c8cff" strokeWidth="1.5"
                strokeDasharray="0" opacity="0.7" markerEnd="url(#arrow)" />
        );
      })}

      {/* nodes */}
      {NODES.map(n => {
        const Icon = n.Icon;
        return (
          <g key={n.id}>
            <rect x={n.x} y={n.y} width={n.w} height={n.h} rx="10"
                  fill="url(#nodegrad)" stroke="#2c344a" strokeWidth="1" />
            <foreignObject x={n.x + 10} y={n.y + 8} width={n.w - 20} height={n.h - 16}>
              <div xmlns="http://www.w3.org/1999/xhtml"
                   style={{ height: "100%", color: "#e7ebf3", fontFamily: "ui-sans-serif, system-ui", display: "flex", flexDirection: "column", gap: 2 }}>
                <div style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12, fontWeight: 600 }}>
                  <Icon size={13} color="#6c8cff" /> {n.title}
                </div>
                <div style={{ color: "#8993ac", fontSize: 11, lineHeight: 1.3 }}>{n.sub}</div>
                <div style={{ marginTop: "auto", color: "#a78bfa", fontSize: 9, textTransform: "uppercase", letterSpacing: 1 }}>{n.tag}</div>
              </div>
            </foreignObject>
          </g>
        );
      })}
    </svg>
  );
}

export default function ArchitectureTab() {
  return (
    <>
      <DocDownloadCard
        names={["ARCHITECTURE.pdf"]}
        title="Download the full architecture document"
      />

      <div className="card">
        <h2><Workflow size={13} /> End-to-end pipeline</h2>
        <ArchSVG />
        <p className="muted" style={{ fontSize: 12, marginTop: 12 }}>
          Arrows show the dominant data flow. The Ops app on EC2 also talks to S3 / SageMaker / CloudWatch / Cost Explorer through the IAM role attached to the instance.
        </p>
      </div>

      <div className="card">
        <h2>Component inventory</h2>
        <div className="arch-grid">
          {NODES.map(n => {
            const Icon = n.Icon;
            return (
              <div className="arch-node" key={n.id}>
                <div className="tag">{n.tag}</div>
                <div className="title"><Icon size={14} color="var(--primary)" /> {n.title}</div>
                <div className="body">{n.sub}</div>
              </div>
            );
          })}
        </div>
      </div>

      <div className="grid grid-2">
        <div className="card">
          <h2><Cloud size={13} /> Request path</h2>
          <ol style={{ paddingLeft: 18, color: "var(--muted)", lineHeight: 1.85, fontSize: 13 }}>
            <li>Browser POSTs <code className="inline">/api/inference</code> with base64 JSON to <code className="inline">cloudfront.net</code>.</li>
            <li>CloudFront forwards to the EIP of the EC2 instance over HTTP (origin in same AWS region).</li>
            <li>nginx on port 80 → reverse-proxy to Node on port 5174.</li>
            <li>Express decodes base64, signs an <code className="inline">InvokeEndpoint</code> with the EC2 IAM role.</li>
            <li>SageMaker runs YOLOv8 inference, returns JSON with detections.</li>
            <li>30% of payloads are async-captured to <code className="inline">s3://.../monitoring/data-capture/</code>.</li>
          </ol>
        </div>
        <div className="card">
          <h2><Lock size={13} /> Security & cost guardrails</h2>
          <ul style={{ paddingLeft: 18, color: "var(--muted)", lineHeight: 1.85, fontSize: 13 }}>
            <li>S3 bucket: SSE-KMS, public-access blocked.</li>
            <li>EC2: SG opens only :80; Basic Auth in front of the app.</li>
            <li>IAM role scoped to one S3 prefix + one SageMaker endpoint.</li>
            <li>Endpoint instance: <code className="inline">ml.t2.medium</code> (free-tier eligible).</li>
            <li>3 CloudWatch alarms watch 5xx / 4xx / latency.</li>
            <li>Cost Explorer enabled with daily granularity.</li>
          </ul>
        </div>
      </div>
    </>
  );
}
