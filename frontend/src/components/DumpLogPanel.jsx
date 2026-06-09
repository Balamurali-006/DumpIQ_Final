import React, { useState, useEffect, useCallback } from "react";

const API = "http://localhost:8000";

const COLS = [
  { key: "dump_id",        label: "Dump ID",        width: "115px" },
  { key: "truck_id",       label: "Truck",           width: "75px"  },
  { key: "timestamp",      label: "Timestamp (UTC)", width: "190px" },
  { key: "step",           label: "Step",            width: "65px"  },
  { key: "center_row",     label: "Row",             width: "55px"  },
  { key: "center_col",     label: "Col",             width: "55px"  },
  { key: "center_x_m",     label: "X (m)",           width: "72px"  },
  { key: "center_y_m",     label: "Y (m)",           width: "72px"  },
  { key: "payload_tonnes", label: "Payload (t)",     width: "95px"  },
  { key: "region",         label: "Region",          width: "70px"  },
  { key: "height_before",  label: "H Before (m)",    width: "105px" },
  { key: "height_after",   label: "H After (m)",     width: "105px" },
];

const TRUCK_COLORS = {
  T01: { color: "#f59e0b", border: "rgba(245,158,11,0.4)" },
  T02: { color: "#06b6d4", border: "rgba(6,182,212,0.4)" },
  T03: { color: "#10b981", border: "rgba(16,185,129,0.4)" },
};

function truckStyle(tid) {
  return TRUCK_COLORS[tid] || { color: "#aaa", border: "rgba(170,170,170,0.3)" };
}

function fmtTs(ts) {
  return ts ? ts.replace("T", " ").slice(0, 19) + " UTC" : "—";
}

export function DumpLogPanel({ onClose }) {
  const [records,  setRecords]  = useState([]);
  const [loading,  setLoading]  = useState(true);
  const [error,    setError]    = useState(null);
  const [search,   setSearch]   = useState("");
  const [sortKey,  setSortKey]  = useState("step");
  const [sortAsc,  setSortAsc]  = useState(false);
  const [selected, setSelected] = useState(null);

  const fetchDumps = useCallback(async () => {
    try {
      const res  = await fetch(`${API}/dumps`);
      const data = await res.json();
      setRecords(data.dumps || []);
      setError(null);
    } catch {
      setError("Cannot reach server at :8000");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    fetchDumps();
    const id = setInterval(fetchDumps, 3000);
    return () => clearInterval(id);
  }, [fetchDumps]);

  const handleSort = (key) => {
    if (sortKey === key) setSortAsc(a => !a);
    else { setSortKey(key); setSortAsc(true); }
  };

  const filtered = records
    .filter(r =>
      search === "" ||
      Object.values(r).some(v => String(v).toLowerCase().includes(search.toLowerCase()))
    )
    .sort((a, b) => {
      const av = a[sortKey], bv = b[sortKey];
      if (av === bv) return 0;
      return (sortAsc ? 1 : -1) * (av < bv ? -1 : 1);
    });

  return (
    <div className="dump-log-overlay" onClick={onClose}>
      <div className="dump-log-panel" onClick={e => e.stopPropagation()}>

        {/* Header */}
        <div className="dlp-header">
          <div className="dlp-title-row">
            <span className="dlp-icon">🗄️</span>
            <span className="dlp-title">Dump Log Database</span>
            <span className="dlp-count">{records.length} records</span>
            <button className="dlp-refresh-btn" onClick={fetchDumps} title="Refresh">↻</button>
            <button className="dlp-close-btn" onClick={onClose}>✕</button>
          </div>
          <div className="dlp-search-row">
            <input
              className="dlp-search"
              placeholder="Search dump ID, truck, region…"
              value={search}
              onChange={e => setSearch(e.target.value)}
            />
            <span className="dlp-filter-hint">
              Showing <strong>{filtered.length}</strong> / <strong>{records.length}</strong>
            </span>
          </div>
        </div>

        {/* Body */}
        <div className="dlp-body">
          {loading && <div className="dlp-state">Loading…</div>}
          {error   && <div className="dlp-state error">{error}</div>}
          {!loading && !error && filtered.length === 0 && (
            <div className="dlp-state">No dump records yet. Waiting for trucks…</div>
          )}
          {!loading && !error && filtered.length > 0 && (
            <div className="dlp-table-wrap">
              <table className="dlp-table">
                <thead>
                  <tr>
                    {COLS.map(col => (
                      <th
                        key={col.key}
                        style={{ minWidth: col.width }}
                        onClick={() => handleSort(col.key)}
                        className={sortKey === col.key ? "sorted" : ""}
                      >
                        {col.label}
                        {sortKey === col.key && (
                          <span className="sort-arrow">{sortAsc ? " ▲" : " ▼"}</span>
                        )}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {filtered.map((r, i) => {
                    const ts = truckStyle(r.truck_id);
                    return (
                      <tr
                        key={r.dump_id}
                        className={`dlp-row ${i % 2 === 0 ? "even" : "odd"} ${selected?.dump_id === r.dump_id ? "selected" : ""}`}
                        onClick={() => setSelected(selected?.dump_id === r.dump_id ? null : r)}
                      >
                        <td><span className="dump-id-badge">{r.dump_id}</span></td>
                        <td>
                          <span className="truck-pill" style={{ color: ts.color, borderColor: ts.border }}>
                            {r.truck_id}
                          </span>
                        </td>
                        <td className="ts-cell">{fmtTs(r.timestamp)}</td>
                        <td className="num-cell">{r.step}</td>
                        <td className="num-cell">{r.center_row}</td>
                        <td className="num-cell">{r.center_col}</td>
                        <td className="num-cell">{r.center_x_m}</td>
                        <td className="num-cell">{r.center_y_m}</td>
                        <td className="num-cell payload-cell">{r.payload_tonnes}t</td>
                        <td>
                          {r.region
                            ? <span className="region-badge">{r.region}</span>
                            : <span className="no-region">—</span>}
                        </td>
                        <td className="num-cell">{Number(r.height_before).toFixed(2)}</td>
                        <td className="num-cell height-after">{Number(r.height_after).toFixed(2)}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </div>

        {/* Detail drawer */}
        {selected && (
          <div className="dlp-detail">
            <div className="dlp-detail-title">
              📦 {selected.dump_id}
              <button className="dlp-detail-close" onClick={() => setSelected(null)}>✕</button>
            </div>
            <div className="dlp-detail-grid">
              {COLS.map(col => (
                <div key={col.key} className="dlp-detail-row">
                  <span className="dlp-detail-label">{col.label}</span>
                  <span className="dlp-detail-value">
                    {col.key === "timestamp" ? fmtTs(selected[col.key]) : String(selected[col.key] ?? "—")}
                  </span>
                </div>
              ))}
            </div>
          </div>
        )}

      </div>
    </div>
  );
}
