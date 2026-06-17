import React, { useEffect, useState } from "react";
import {
  Download, FileText, AlertCircle, Loader2,
  BookOpen, Rocket, ShieldCheck, Wrench, FolderOpen,
} from "lucide-react";
import { fetchDocs, docDownloadUrl } from "../api";

function fmtSize(bytes) {
  if (!bytes) return "";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / 1024 / 1024).toFixed(2)} MB`;
}

// Map category -> icon + accent + display label
const CATEGORY_META = {
  project:    { Icon: BookOpen,    color: "#6c8cff", label: "Project" },
  technical:  { Icon: FileText,    color: "#1FA2FF", label: "Technical" },
  deployment: { Icon: Rocket,      color: "#22c55e", label: "Deployment" },
  guidelines: { Icon: ShieldCheck, color: "#a78bfa", label: "Guidelines" },
  setup:      { Icon: Wrench,      color: "#f59e0b", label: "Setup" },
  other:      { Icon: FolderOpen,  color: "#94a3b8", label: "Other" },
};

function DownloadButton({ name, available }) {
  if (!available) {
    return (
      <span className="muted" style={{ fontSize: 11, color: "var(--bad)" }}>
        Not generated
      </span>
    );
  }
  return (
    <a href={docDownloadUrl(name)} download={name}
       style={{
         display: "inline-flex", alignItems: "center", gap: 6,
         padding: "8px 14px", borderRadius: 6,
         fontSize: 12, fontWeight: 600,
         color: "white", textDecoration: "none",
         background: "linear-gradient(135deg, var(--primary) 0%, var(--primary-2) 100%)",
         border: "1px solid var(--primary-2)",
         boxShadow: "0 2px 6px -2px rgba(108,140,255,.45)",
         whiteSpace: "nowrap",
       }}>
      <Download size={13} /> Download
    </a>
  );
}

function DocCard({ doc }) {
  const meta = CATEGORY_META[doc.category] || CATEGORY_META.other;
  const Icon = meta.Icon;
  return (
    <div className="card" style={{ display: "flex", gap: 14, alignItems: "flex-start" }}>
      <div style={{
        flex: "0 0 44px", height: 44, borderRadius: 10,
        display: "flex", alignItems: "center", justifyContent: "center",
        background: `${meta.color}1a`, border: `1px solid ${meta.color}55`,
      }}>
        <Icon size={20} color={meta.color} />
      </div>

      <div style={{ flex: 1, minWidth: 0 }}>
        <div style={{
          display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap",
          marginBottom: 4,
        }}>
          <div style={{ fontSize: 14, fontWeight: 600 }}>{doc.title}</div>
          <span style={{
            fontSize: 10, textTransform: "uppercase", letterSpacing: 1,
            padding: "2px 8px", borderRadius: 99,
            color: meta.color, background: `${meta.color}14`,
            border: `1px solid ${meta.color}40`,
          }}>{meta.label}</span>
        </div>
        <div className="muted" style={{ fontSize: 12, lineHeight: 1.5 }}>
          {doc.description}
        </div>
        <div className="muted" style={{ fontSize: 11, marginTop: 6, fontFamily: "monospace" }}>
          {doc.name}{doc.available && doc.sizeBytes ? `  ·  ${fmtSize(doc.sizeBytes)}` : ""}
        </div>
      </div>

      <div style={{ display: "flex", alignItems: "center" }}>
        <DownloadButton name={doc.name} available={doc.available} />
      </div>
    </div>
  );
}

export default function DocumentsTab() {
  const [docs, setDocs] = useState(null);
  const [err, setErr]   = useState(null);

  useEffect(() => {
    let alive = true;
    fetchDocs()
      .then(d => { if (alive) setDocs(d.docs || []); })
      .catch(e => { if (alive) setErr(e.message || String(e)); });
    return () => { alive = false; };
  }, []);

  // Preserve a logical order: project → technical → deployment → guidelines → setup
  const CATEGORY_ORDER = ["project", "technical", "deployment", "guidelines", "setup"];
  const sorted = docs ? [...docs].sort((a, b) => {
    const ia = CATEGORY_ORDER.indexOf(a.category);
    const ib = CATEGORY_ORDER.indexOf(b.category);
    return (ia === -1 ? 99 : ia) - (ib === -1 ? 99 : ib);
  }) : null;

  return (
    <>
      <div className="card">
        <h2><FolderOpen size={13} /> All project documents</h2>
        <p className="muted" style={{ fontSize: 13, marginTop: 4 }}>
          Every PDF below is generated from the matching markdown source in
          <code className="inline">docs/</code>. Regenerate locally with
          <code className="inline">bat\10_pdf.bat</code> or
          <code className="inline">python -m docs.generate_all_docs</code>.
        </p>
      </div>

      {err && (
        <div className="card" style={{ borderColor: "var(--bad)" }}>
          <div style={{ display: "flex", alignItems: "center", gap: 8, color: "var(--bad)", fontSize: 13 }}>
            <AlertCircle size={14} /> Failed to load documents: {err}
          </div>
        </div>
      )}

      {!sorted && !err && (
        <div className="card">
          <div style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 13 }} className="muted">
            <Loader2 size={14} style={{ animation: "spin .8s linear infinite" }} /> Loading documents…
          </div>
        </div>
      )}

      {sorted && sorted.map(d => <DocCard key={d.name} doc={d} />)}

      {sorted && sorted.length === 0 && !err && (
        <div className="card">
          <div className="muted" style={{ fontSize: 13 }}>
            No documents are configured on the server.
          </div>
        </div>
      )}
    </>
  );
}
