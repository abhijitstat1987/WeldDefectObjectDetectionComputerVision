import React, { useEffect, useState } from "react";
import { Download, FileText, AlertCircle, Loader2 } from "lucide-react";
import { fetchDocs, docDownloadUrl } from "../api";

function fmtKB(bytes) {
  if (!bytes) return "";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / 1024 / 1024).toFixed(2)} MB`;
}

/**
 * Renders a card with download buttons for one or more PDFs.
 * Props:
 *   names: array of PDF filenames to surface (e.g. ["ARCHITECTURE.pdf"])
 *          If omitted, surfaces every doc the server knows about.
 *   title: optional heading override.
 */
export default function DocDownloadCard({ names, title = "Download documentation" }) {
  const [docs, setDocs] = useState(null);
  const [err, setErr]   = useState(null);

  useEffect(() => {
    let alive = true;
    fetchDocs()
      .then(d => { if (alive) setDocs(d.docs || []); })
      .catch(e => { if (alive) setErr(e.message || String(e)); });
    return () => { alive = false; };
  }, []);

  const filtered = docs
    ? (names ? docs.filter(d => names.includes(d.name)) : docs)
    : null;

  return (
    <div className="card">
      <h2><Download size={13} /> {title}</h2>

      {err && (
        <div className="muted" style={{ color: "var(--bad)", fontSize: 13, display: "flex", alignItems: "center", gap: 6 }}>
          <AlertCircle size={13} /> Could not list docs: {err}
        </div>
      )}

      {!filtered && !err && (
        <div className="muted" style={{ fontSize: 13, display: "flex", alignItems: "center", gap: 6 }}>
          <Loader2 size={13} style={{ animation: "spin .8s linear infinite" }} /> Loading…
        </div>
      )}

      {filtered && filtered.length === 0 && !err && (
        <div className="muted" style={{ fontSize: 13 }}>
          No documents found.
        </div>
      )}

      {filtered && filtered.length > 0 && (
        <div style={{ display: "flex", flexDirection: "column", gap: 8, marginTop: 8 }}>
          {filtered.map(d => (
            <div key={d.name}
                 style={{
                   display: "flex", alignItems: "center", gap: 12,
                   padding: "10px 12px",
                   border: "1px solid var(--border)", borderRadius: 8,
                   background: "var(--bg)",
                 }}>
              <FileText size={20} color="var(--primary)" />
              <div style={{ flex: 1, minWidth: 0 }}>
                <div style={{ fontSize: 13, fontWeight: 600 }}>{d.title || d.name}</div>
                <div className="muted" style={{ fontSize: 11 }}>
                  {d.description || d.name}
                  {d.available && d.sizeBytes ? ` · ${fmtKB(d.sizeBytes)}` : ""}
                </div>
              </div>
              {d.available ? (
                <a href={docDownloadUrl(d.name)}
                   download={d.name}
                   style={{
                     display: "inline-flex", alignItems: "center", gap: 6,
                     padding: "8px 14px", borderRadius: 6,
                     fontSize: 12, fontWeight: 600,
                     color: "white", textDecoration: "none",
                     background: "linear-gradient(135deg, var(--primary) 0%, var(--primary-2) 100%)",
                     border: "1px solid var(--primary-2)",
                     boxShadow: "0 2px 6px -2px rgba(108,140,255,.45)",
                   }}>
                  <Download size={13} /> Download PDF
                </a>
              ) : (
                <span className="muted" style={{ fontSize: 11, color: "var(--bad)" }}>
                  Not generated
                </span>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
