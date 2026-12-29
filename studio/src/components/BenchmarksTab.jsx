import React, { useMemo, useState } from "react";

const CURVE_COLORS = {
  "HgTe (sp3d5s*)": "#0F766E",
  "PbS (sp3d5s*)": "#D97706",
  "PbSe (sp3d5s*)": "#B45309",
  "InAs (sp3d5s*)": "#334155",
  "CdSe (sp3s*)": "#BE123C",
  "CsPbBr3 (Pm-3m)": "#0D9488",
  "CsPbI3 (Pm-3m)": "#64748B",
};

function MemoryWallChart({ scalingData }) {
  const [activeIdx, setActiveIdx] = useState(scalingData.length - 1);
  const active = scalingData[activeIdx] || scalingData[0];

  const W = 560;
  const H = 290;
  const pad = { top: 22, right: 24, bottom: 42, left: 60 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  // Log10 Y-axis from 0.08 GiB to 2,000 GiB
  const logMin = Math.log10(0.08);
  const logMax = Math.log10(2000);
  const yOf = (gib) => {
    const lv = Math.log10(Math.max(gib, 0.08));
    return pad.top + ((logMax - lv) / (logMax - logMin)) * plotH;
  };
  const xOf = (idx) => pad.left + (idx / Math.max(1, scalingData.length - 1)) * plotW;

  const yTicks = [0.1, 1, 10, 40, 100, 1000];
  const csrPath = scalingData.map((d, i) => `${i === 0 ? "M" : "L"} ${xOf(i)} ${yOf(d.pruned_csr_c128_gib)}`).join(" ");
  const densePath = scalingData.map((d, i) => `${i === 0 ? "M" : "L"} ${xOf(i)} ${yOf(d.dense_two_vec_gib)}`).join(" ");
  const blockPath = scalingData.map((d, i) => `${i === 0 ? "M" : "L"} ${xOf(i)} ${yOf(d.blocksparse_two_vec_gib)}`).join(" ");

  return (
    <div className="chart-card">
      <div className="chart-header">
        <div>
          <h3 className="chart-title">Memory Wall: Pruned c128 CSR vs. kane3d B=4 Block-Sparse</h3>
          <p className="chart-sub">
            Verified NVIDIA A100-SXM4-40GB (`39.494 GiB`) scaling across n=64 to n=320 (262.14M box-equiv atoms)
          </p>
        </div>
        <span className="tag tag-teal">Log10 GiB</span>
      </div>

      <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label="Memory scaling chart from n=64 to n=320">
        {/* Horizontal log grid */}
        {yTicks.map((tick) => {
          const y = yOf(tick);
          const isA100 = tick === 40;
          return (
            <g key={tick}>
              <line
                x1={pad.left}
                x2={W - pad.right}
                y1={y}
                y2={y}
                stroke={isA100 ? "#BE123C" : "#E2E8F0"}
                strokeWidth={isA100 ? 1.4 : 1}
                strokeDasharray={isA100 ? "5 4" : "none"}
              />
              <text
                x={pad.left - 8}
                y={y + 4}
                textAnchor="end"
                fill={isA100 ? "#BE123C" : "#71717A"}
                fontSize="10"
                fontFamily="JetBrains Mono, monospace"
              >
                {tick === 40 ? "39.5G" : tick >= 1 ? `${tick}G` : `${tick}G`}
              </text>
            </g>
          );
        })}

        <text
          x={W - pad.right - 4}
          y={yOf(39.494) - 5}
          textAnchor="end"
          fill="#BE123C"
          fontSize="9.5"
          fontWeight="600"
          fontFamily="JetBrains Mono, monospace"
        >
          A100-40GB VRAM CEILING (39.49 GiB)
        </text>

        {/* Curves */}
        <path d={csrPath} fill="none" stroke="#BE123C" strokeWidth="2.3" />
        <path d={densePath} fill="none" stroke="#D97706" strokeWidth="2" strokeDasharray="5 3" />
        <path d={blockPath} fill="none" stroke="#0F766E" strokeWidth="2.6" />

        {/* Interactive Nodes */}
        {scalingData.map((d, i) => {
          const x = xOf(i);
          const isSel = i === activeIdx;
          return (
            <g key={d.n} style={{ cursor: "pointer" }} onClick={() => setActiveIdx(i)}>
              {isSel && (
                <line x1={x} x2={x} y1={pad.top} y2={H - pad.bottom} stroke="#CBD5E1" strokeWidth="1" strokeDasharray="3 3" />
              )}
              <circle cx={x} cy={yOf(d.pruned_csr_c128_gib)} r={isSel ? 5.5 : 4} fill="#BE123C" stroke="#FFFFFF" strokeWidth="1.5" />
              <circle cx={x} cy={yOf(d.dense_two_vec_gib)} r={isSel ? 5 : 3.5} fill="#D97706" stroke="#FFFFFF" strokeWidth="1.5" />
              <circle cx={x} cy={yOf(d.blocksparse_two_vec_gib)} r={isSel ? 6 : 4.5} fill="#0F766E" stroke="#FFFFFF" strokeWidth="1.6" />
              <text
                x={x}
                y={H - pad.bottom + 16}
                textAnchor="middle"
                fill={isSel ? "#18181B" : "#71717A"}
                fontSize="10.5"
                fontWeight={isSel ? "700" : "500"}
                fontFamily="JetBrains Mono, monospace"
              >
                n={d.n}
              </text>
              <text
                x={x}
                y={H - pad.bottom + 30}
                textAnchor="middle"
                fill="#71717A"
                fontSize="9"
                fontFamily="JetBrains Mono, monospace"
              >
                {(d.box_equivalent_atoms / 1e6).toFixed(0)}M
              </text>
            </g>
          );
        })}
      </svg>

      {/* Legend & Selected Point Telemetry */}
      <div style={{ display: "flex", gap: 14, flexWrap: "wrap", fontSize: 11.5, marginTop: 6, marginBottom: 10 }}>
        <span className="legend-item">
          <span className="swatch" style={{ background: "#BE123C" }} /> Pruned c128 CSR
        </span>
        <span className="legend-item">
          <span className="swatch" style={{ background: "#D97706" }} /> Dense 2-Vec Stencil
        </span>
        <span className="legend-item">
          <span className="swatch" style={{ background: "#0F766E" }} /> kane3d B=4 Block-Sparse
        </span>
      </div>

      {active && (
        <div
          style={{
            display: "grid",
            gridTemplateColumns: "repeat(4, minmax(0, 1fr))",
            gap: 8,
            paddingTop: 10,
            borderTop: "1px solid var(--border)",
          }}
        >
          <div className="mini-kv">
            <span className="mini-k">Selected Grid</span>
            <span className="mini-v">n={active.n} ({(active.box_equivalent_atoms / 1e6).toFixed(2)}M)</span>
          </div>
          <div className="mini-kv">
            <span className="mini-k">Pruned c128 CSR</span>
            <span className="mini-v" style={{ color: "var(--data-trap)" }}>{active.pruned_csr_c128_gib.toFixed(1)} GiB</span>
          </div>
          <div className="mini-kv">
            <span className="mini-k">kane3d B=4 2-Vec</span>
            <span className="mini-v" style={{ color: "var(--accent)" }}>
              {active.blocksparse_two_vec_gib.toFixed(3)} GiB ({active.void_saving_pct}% saved)
            </span>
          </div>
          <div className="mini-kv">
            <span className="mini-k">Cheb Step Speedup</span>
            <span className="mini-v">
              {active.step_speedup_vs_dense ? `${active.step_speedup_vs_dense.toFixed(2)}x vs dense` : "Dense OOM (44.2 ms B=4)"}
            </span>
          </div>
        </div>
      )}
    </div>
  );
}

function TrackA3Chart({ qdCurves, trapData }) {
  const [viewMode, setViewMode] = useState("qd"); // "qd" | "trap"
  const [useBrusOptical, setUseBrusOptical] = useState(false);

  const W = 560;
  const H = 290;
  const pad = { top: 22, right: 20, bottom: 42, left: 54 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const dMin = 1.5;
  const dMax = 10.5;
  const eMin = 0.0;
  const eMax = 4.3;

  const xOfD = (d) => pad.left + ((d - dMin) / (dMax - dMin)) * plotW;
  const yOfE = (e) => pad.top + ((eMax - e) / (eMax - eMin)) * plotH;

  return (
    <div className="chart-card">
      <div className="chart-header">
        <div>
          <h3 className="chart-title">
            {viewMode === "qd"
              ? "Track A3: Multi-Material QD Confinement (51 Verified NCs)"
              : "Track A3: Multi-Million Trap-QD ChebFD Convergence"}
          </h3>
          <p className="chart-sub">
            {viewMode === "qd"
              ? "Stoichiometric Batched GPU ChebFD band gaps (residuals 4.25e-10 to 1.98e-7 eV, Kramers <= 3.46e-11 eV)"
              : "GPU-resident c128 Rayleigh-Ritz on 3^3 -> 8^3 -> 16^3 coupled HgTe/CdTe supercrystals (A100-40GB)"}
          </p>
        </div>

        <div style={{ display: "flex", gap: 6 }}>
          <button
            type="button"
            className={`btn btn-subtle btn-compact${viewMode === "qd" ? " active" : ""}`}
            onClick={() => setViewMode("qd")}
          >
            QD Curves
          </button>
          <button
            type="button"
            className={`btn btn-subtle btn-compact${viewMode === "trap" ? " active" : ""}`}
            onClick={() => setViewMode("trap")}
          >
            Trap ChebFD
          </button>
        </div>
      </div>

      {viewMode === "qd" ? (
        <>
          <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label="Multi-material quantum dot confinement curves">
            {[0, 1, 2, 3, 4].map((ev) => {
              const y = yOfE(ev);
              return (
                <g key={ev}>
                  <line x1={pad.left} x2={W - pad.right} y1={y} y2={y} stroke="#E2E8F0" strokeWidth="1" />
                  <text x={pad.left - 8} y={y + 4} textAnchor="end" fill="#71717A" fontSize="10" fontFamily="JetBrains Mono, monospace">
                    {ev.toFixed(1)} eV
                  </text>
                </g>
              );
            })}
            {[2, 4, 6, 8, 10].map((d) => {
              const x = xOfD(d);
              return (
                <g key={d}>
                  <line x1={x} x2={x} y1={pad.top} y2={H - pad.bottom} stroke="#F1F5F9" strokeWidth="1" />
                  <text x={x} y={H - pad.bottom + 16} textAnchor="middle" fill="#71717A" fontSize="10" fontFamily="JetBrains Mono, monospace">
                    {d} nm
                  </text>
                </g>
              );
            })}
            <text x={pad.left + plotW / 2} y={H - 8} textAnchor="middle" fill="#52525B" fontSize="10.5" fontFamily="Space Grotesk, sans-serif">
              Nanocrystal Diameter / Edge Length (nm)
            </text>

            {Object.entries(qdCurves || {}).map(([mat, pts]) => {
              const col = CURVE_COLORS[mat] || "#0F766E";
              const path = pts
                .map((pt, idx) => `${idx === 0 ? "M" : "L"} ${xOfD(pt.d)} ${yOfE(useBrusOptical ? pt.opt : pt.gap)}`)
                .join(" ");
              return (
                <g key={mat}>
                  <path d={path} fill="none" stroke={col} strokeWidth="2.1" />
                  {pts.map((pt, idx) => (
                    <circle
                      key={idx}
                      cx={xOfD(pt.d)}
                      cy={yOfE(useBrusOptical ? pt.opt : pt.gap)}
                      r="3.5"
                      fill={col}
                      stroke="#FFFFFF"
                      strokeWidth="1.2"
                    >
                      <title>{`${mat} | D=${pt.d} nm | Eg=${pt.gap} eV | Opt(Brus)=${pt.opt} eV | ${pt.atoms} atoms`}</title>
                    </circle>
                  ))}
                </g>
              );
            })}
          </svg>

          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 10, flexWrap: "wrap", marginTop: 6 }}>
            <div style={{ display: "flex", gap: 10, flexWrap: "wrap", fontSize: 11 }}>
              {Object.entries(CURVE_COLORS).map(([mat, col]) => (
                <span key={mat} className="legend-item">
                  <span className="swatch" style={{ background: col }} /> {mat.split(" ")[0]}
                </span>
              ))}
            </div>
            <label className={`toggle-chip${useBrusOptical ? " checked" : ""}`} style={{ padding: "4px 8px", fontSize: 11 }}>
              <input type="checkbox" checked={useBrusOptical} onChange={(e) => setUseBrusOptical(e.target.checked)} />
              Brus Optical Gap
            </label>
          </div>
        </>
      ) : (
        <div style={{ display: "flex", flexDirection: "column", gap: 12, paddingTop: 6 }}>
          {trapData.map((row) => (
            <div
              key={row.label}
              style={{
                border: "1px solid var(--border)",
                borderRadius: "var(--radius-sm)",
                padding: "11px 13px",
                background: "var(--surface-subtle)",
              }}
            >
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
                <strong className="mono" style={{ fontSize: 13 }}>
                  {row.label} — {(row.n_atoms / 1e6).toFixed(2)}M active atoms ({(row.dim / 1e6).toFixed(1)}M orb)
                </strong>
                <span className="tag tag-teal">6 / 6 trap states certified</span>
              </div>
              <div style={{ display: "grid", gridTemplateColumns: "repeat(4, minmax(0, 1fr))", gap: 8 }}>
                <div className="mini-kv">
                  <span className="mini-k">Peak VRAM / Wall</span>
                  <span className="mini-v">{row.peak_vram_gib.toFixed(2)} GiB / {row.solve_s.toFixed(1)} s</span>
                </div>
                <div className="mini-kv">
                  <span className="mini-k">Max Residual</span>
                  <span className="mini-v">{row.max_residual_eV.toExponential(2)} eV</span>
                </div>
                <div className="mini-kv">
                  <span className="mini-k">Kramers Split</span>
                  <span className="mini-v">{row.kramers_eV.toExponential(2)} eV</span>
                </div>
                <div className="mini-kv">
                  <span className="mini-k">Trap Core Loc (h / e)</span>
                  <span className="mini-v" style={{ color: "var(--accent)" }}>
                    {row.hole_loc_pct}% / {row.elec_loc_pct}%
                  </span>
                </div>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

export default function BenchmarksTab({ peerComparison, benchmarks }) {
  const [search, setSearch] = useState("");
  const [category, setCategory] = useState("ALL");

  const categories = useMemo(() => {
    const uniq = Array.from(new Set(peerComparison.map((r) => r.category)));
    return ["ALL", ...uniq];
  }, [peerComparison]);

  const filteredRows = useMemo(() => {
    const q = search.trim().toLowerCase();
    return peerComparison.filter((row) => {
      if (category !== "ALL" && row.category !== category) return false;
      if (!q) return true;
      return (
        row.name.toLowerCase().includes(q) ||
        row.core_idea.toLowerCase().includes(q) ||
        row.benefits.toLowerCase().includes(q) ||
        row.shortcomings.toLowerCase().includes(q) ||
        row.scale_hardware.toLowerCase().includes(q)
      );
    });
  }, [peerComparison, search, category]);

  return (
    <div>
      <div className="page-intro">
        <div>
          <h1 className="page-heading">Peer Comparison &amp; Verified v2.1.0 Benchmarks</h1>
          <p className="page-lead">
            Candid engineering comparison of kane3d v2.1.0 against eleven established tight-binding, empirical pseudopotential, and k.p software packages, followed by interactive single-GPU memory and convergence charts from archived JSON benchmark logs.
          </p>
        </div>
        <div className="page-stats-strip">
          <div className="stat-pair">
            <span className="stat-pair-val">12</span>
            <span className="stat-pair-lbl">Compared Platforms</span>
          </div>
          <div className="stat-pair">
            <span className="stat-pair-val">10 / 10</span>
            <span className="stat-pair-lbl">v2.1.0 Predicates Passed</span>
          </div>
          <div className="stat-pair">
            <span className="stat-pair-val">8.61e-17</span>
            <span className="stat-pair-lbl">Best CUDA CSR Parity</span>
          </div>
        </div>
      </div>

      {/* Filter & Search Bar */}
      <div className="filter-bar">
        <div className="filter-pills">
          {categories.map((cat) => (
            <button
              key={cat}
              type="button"
              className={`btn btn-subtle btn-compact${category === cat ? " active" : ""}`}
              onClick={() => setCategory(cat)}
            >
              {cat}
            </button>
          ))}
        </div>
        <div style={{ minWidth: 240, maxWidth: 320, flex: "1 1 240px" }}>
          <input
            type="search"
            className="text-input"
            placeholder="Filter tools, methods, hardware, limits..."
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            aria-label="Filter peer comparison table"
          />
        </div>
      </div>

      {/* Peer Comparison Table (12 Packages) */}
      <div className="table-scroll">
        <table className="peer-table">
          <thead>
            <tr>
              <th style={{ minWidth: 145 }}>Platform &amp; License</th>
              <th style={{ minWidth: 250 }}>Core Idea / Methodology</th>
              <th style={{ minWidth: 210 }}>Verified Scale &amp; Hardware</th>
              <th style={{ minWidth: 225 }}>Benefits / Strengths</th>
              <th style={{ minWidth: 245 }}>Shortcomings / Honest Limitations</th>
            </tr>
          </thead>
          <tbody>
            {filteredRows.map((row) => {
              const isKane = row.name.toLowerCase().startsWith("kane3d");
              return (
                <tr key={row.name} className={isKane ? "highlight-row" : ""}>
                  <td>
                    <div style={{ fontWeight: 700, color: isKane ? "var(--accent)" : "var(--ink)" }}>{row.name}</div>
                    <div className="mono" style={{ fontSize: 11, color: "var(--ink-muted)", marginTop: 3 }}>
                      {row.license}
                    </div>
                    <div style={{ fontSize: 11, color: "var(--ink-secondary)", marginTop: 3 }}>{row.citation}</div>
                  </td>
                  <td>{row.core_idea}</td>
                  <td className="mono" style={{ fontSize: 11.5 }}>{row.scale_hardware}</td>
                  <td>{row.benefits}</td>
                  <td style={{ color: "var(--ink-secondary)" }}>{row.shortcomings}</td>
                </tr>
              );
            })}
            {filteredRows.length === 0 && (
              <tr>
                <td colSpan={5} style={{ textAlign: "center", padding: 24, color: "var(--ink-muted)" }}>
                  No tools match the current filter criteria.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>

      {/* Interactive SVG Benchmark Charts */}
      <div className="charts-grid">
        <MemoryWallChart scalingData={benchmarks?.memory_wall_scaling || []} />
        <TrackA3Chart
          qdCurves={benchmarks?.multimaterial_qd_curves || {}}
          trapData={benchmarks?.trap_qd_chebfd || []}
        />
      </div>
    </div>
  );
}
