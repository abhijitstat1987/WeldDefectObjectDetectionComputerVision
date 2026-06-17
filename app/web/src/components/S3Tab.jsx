import React, { useEffect, useState } from "react";
import { Folder, File as FileIcon, ChevronRight, RefreshCw, Home } from "lucide-react";
import { fetchS3 } from "../api";

function fmtSize(b) {
  if (b == null) return "—";
  if (b < 1024) return `${b} B`;
  if (b < 1024 ** 2) return `${(b/1024).toFixed(1)} KB`;
  if (b < 1024 ** 3) return `${(b/1024/1024).toFixed(1)} MB`;
  return `${(b/1024/1024/1024).toFixed(2)} GB`;
}

export default function S3Tab() {
  const [prefix, setPrefix]   = useState("");
  const [data, setData]       = useState(null);
  const [error, setError]     = useState(null);
  const [loading, setLoading] = useState(false);

  async function load(p) {
    setLoading(true); setError(null);
    try { setData(await fetchS3(p)); }
    catch (e) { setError(e.response?.data?.message || e.message); }
    finally { setLoading(false); }
  }
  useEffect(() => { load(prefix); }, [prefix]);

  // Build breadcrumbs
  const parts = prefix.split("/").filter(Boolean);
  const crumbs = [{ label: "bucket", value: "" }];
  let acc = "";
  for (const p of parts) {
    acc += p + "/";
    crumbs.push({ label: p, value: acc });
  }

  return (
    <>
      <div className="card">
        <div className="card-row">
          <h3 style={{ margin: 0 }}>
            <Folder size={15} style={{ verticalAlign: -2 }} />{" "}
            <span className="mono" style={{ fontSize: 13 }}>s3://{data?.bucket || "…"}/{prefix}</span>
          </h3>
          <button className="ghost" onClick={() => load(prefix)} disabled={loading}>
            <RefreshCw size={13} /> {loading ? "…" : "Refresh"}
          </button>
        </div>

        <div className="s3-crumbs">
          <Home size={13} className="muted" />
          {crumbs.map((c, i) => (
            <React.Fragment key={c.value}>
              {i > 0 && <ChevronRight size={12} className="sep" />}
              <span className={"crumb " + (i === crumbs.length - 1 ? "last" : "")}
                    onClick={() => setPrefix(c.value)}>{c.label}</span>
            </React.Fragment>
          ))}
        </div>

        {error && <div className="error">{error}</div>}

        {data && (
          <div className="scrollbox" style={{ maxHeight: 560 }}>
            {data.folders.length === 0 && data.files.length === 0 ? (
              <p className="muted">Empty prefix.</p>
            ) : (
              <>
                {data.folders.map(f => (
                  <div key={f} className="s3-row" onClick={() => setPrefix(f)}>
                    <Folder size={15} className="icon" style={{ color: "var(--primary)" }} />
                    <span className="name mono">{f.replace(prefix, "")}</span>
                    <span className="meta">folder</span>
                  </div>
                ))}
                {data.files.map(f => (
                  <div key={f.key} className="s3-row">
                    <FileIcon size={15} className="icon" />
                    <span className="name mono">{f.key.replace(prefix, "")}</span>
                    <span className="meta">{fmtSize(f.size)} · {new Date(f.lastModified).toLocaleString()}</span>
                  </div>
                ))}
              </>
            )}
          </div>
        )}

        <p className="muted" style={{ fontSize: 12, marginTop: 14 }}>
          <b>Tip:</b> common prefixes — <code className="inline" onClick={() => setPrefix("raw/")} style={{ cursor: "pointer" }}>raw/</code> (dataset)
          · <code className="inline" onClick={() => setPrefix("outputs/")} style={{ cursor: "pointer" }}>outputs/</code> (training artifacts)
          · <code className="inline" onClick={() => setPrefix("monitoring/")} style={{ cursor: "pointer" }}>monitoring/</code> (data capture)
          · <code className="inline" onClick={() => setPrefix("models/")} style={{ cursor: "pointer" }}>models/</code>
        </p>
      </div>
    </>
  );
}
