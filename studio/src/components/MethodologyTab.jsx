import React, { useMemo, useState } from "react";

export default function MethodologyTab({ methodologyTracks }) {
  const conventional = methodologyTracks?.conventional || [];
  const kane3dNodes = methodologyTracks?.kane3d || [];
  const [selectedId, setSelectedId] = useState(kane3dNodes[1]?.id || "k3_blocksparse");

  const allNodes = useMemo(() => [...conventional, ...kane3dNodes], [conventional, kane3dNodes]);
  const selectedNode = useMemo(
    () => allNodes.find((n) => n.id === selectedId) || kane3dNodes[0] || conventional[0],
    [allNodes, selectedId, kane3dNodes, conventional]
  );
  const isKaneNode = kane3dNodes.some((n) => n.id === selectedNode?.id);

  // Pairings showing which kane3d engine resolves which conventional bottleneck
  const pairLinks = [
    { from: "conv_fd_kp", to: "k3_continuum", y1: 294, y2: 102, label: "Zero doubling" },
    { from: "conv_csr_mpi", to: "k3_blocksparse", y1: 102, y2: 198, label: "80x VRAM cut" },
    { from: "conv_dense_kpm", to: "k3_blocksparse", y1: 198, y2: 198, label: "62.4% void skip" },
    { from: "conv_epm", to: "k3_chebfd", y1: 390, y2: 294, label: "No squaring" },
    { from: "conv_csr_mpi", to: "k3_trackb", y1: 102, y2: 390, label: "8,385x Schur" },
  ];

  const convOrder = ["conv_csr_mpi", "conv_dense_kpm", "conv_fd_kp", "conv_epm"];
  const kaneOrder = ["k3_continuum", "k3_blocksparse", "k3_chebfd", "k3_trackb"];

  return (
    <div>
      <div className="page-intro">
        <div>
          <h1 className="page-heading">Methodology Scheme: kane3d v2.1.0 vs. Conventional Engines</h1>
          <p className="page-lead">
            Architectural contrast between four classical semiconductor simulation bottlenecks and the two-track zero-CSR GPU plus LLM-inspired multiscale pipeline in kane3d. Select any block in the schematic to inspect its governing operator equation and verified A100/L4/T4 metrics.
          </p>
        </div>
        <div className="page-stats-strip">
          <div className="stat-pair">
            <span className="stat-pair-val">80.2x</span>
            <span className="stat-pair-lbl">n=320 Memory Compression</span>
          </div>
          <div className="stat-pair">
            <span className="stat-pair-val">0.00044%</span>
            <span className="stat-pair-lbl">M=8 Outer-k Weight</span>
          </div>
          <div className="stat-pair">
            <span className="stat-pair-val">8,385x</span>
            <span className="stat-pair-lbl">Track B Schur Compression</span>
          </div>
        </div>
      </div>

      {/* Editorial Visual Triptych */}
      <figure className="triptych-banner" style={{ margin: "0 0 20px" }}>
        <img
          src="./renders/cqd_render_methodology_visual.png"
          alt="Three-panel scientific schematic contrasting explicit CSR storage against zero-CSR B=4 block-sparse GPU stencils and multiscale downfolding"
        />
        <figcaption className="triptych-footer">
          <span style={{ fontSize: 13, fontWeight: 600, color: "var(--ink)" }}>
            Architectural Triptych: Continuum 8-Band PW, Zero-CSR B=4 Block-Sparse Stencils, and Track B Multiscale Downfolding
          </span>
          <span className="mono" style={{ fontSize: 11.5, color: "var(--ink-muted)" }}>
            Verified live on NVIDIA A100-40GB, L4 (22 GiB), and Tesla T4 (14.6 GiB)
          </span>
        </figcaption>
      </figure>

      {/* Interactive Architectural SVG Methodology Scheme + Node Inspector */}
      <div className="scheme-layout">
        <div className="svg-scheme-box">
          <div className="section-header" style={{ marginBottom: 12 }}>
            <h2 className="section-title">Interactive Architecture Comparison (Click Any Module)</h2>
            <span className="section-meta">4 Conventional vs. 4 kane3d Engines</span>
          </div>

          <svg
            viewBox="0 0 940 470"
            width="100%"
            role="img"
            aria-label="Interactive architectural diagram comparing conventional tight-binding and k.p pipelines against kane3d v2.1.0"
            style={{ display: "block", minWidth: 640 }}
          >
            <defs>
              <marker id="arrowTeal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#0F766E" />
              </marker>
              <marker id="arrowSlate" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#CBD5E1" />
              </marker>
            </defs>

            {/* Column Backgrounds */}
            <rect x="12" y="14" width="328" height="444" rx="10" fill="#F8FAFC" stroke="#E2E8F0" strokeWidth="1" />
            <text x="28" y="38" fill="#52525B" fontSize="11" fontWeight="600" fontFamily="Space Grotesk, sans-serif" letterSpacing="0.06em">
              CONVENTIONAL APPROACHES (BOTTLENECKS)
            </text>

            <rect x="502" y="14" width="426" height="444" rx="10" fill="#F0FDFA" stroke="#99F6E4" strokeWidth="1" />
            <text x="520" y="38" fill="#0F766E" fontSize="11" fontWeight="700" fontFamily="Space Grotesk, sans-serif" letterSpacing="0.06em">
              KANE3D V2.1.0 TWO-TRACK ZERO-CSR + LLM-INSPIRED PIPELINE
            </text>

            {/* Connecting Flow Curves */}
            {pairLinks.map((lnk, idx) => {
              const active = selectedId === lnk.from || selectedId === lnk.to;
              const dPath = `M 326 ${lnk.y1} C 402 ${lnk.y1}, 438 ${lnk.y2}, 514 ${lnk.y2}`;
              return (
                <g key={idx}>
                  <path
                    d={dPath}
                    fill="none"
                    stroke={active ? "#0F766E" : "#CBD5E1"}
                    strokeWidth={active ? 2.4 : 1.3}
                    strokeDasharray={active ? "none" : "4 3"}
                    markerEnd={active ? "url(#arrowTeal)" : "url(#arrowSlate)"}
                  />
                  {active && (
                    <g>
                      <rect
                        x="362"
                        y={(lnk.y1 + lnk.y2) / 2 - 11}
                        width="118"
                        height="20"
                        rx="4"
                        fill="#FFFFFF"
                        stroke="#99F6E4"
                        strokeWidth="1"
                      />
                      <text
                        x="421"
                        y={(lnk.y1 + lnk.y2) / 2 + 3}
                        textAnchor="middle"
                        fill="#0F766E"
                        fontSize="10"
                        fontWeight="600"
                        fontFamily="JetBrains Mono, monospace"
                      >
                        {lnk.label}
                      </text>
                    </g>
                  )}
                </g>
              );
            })}

            {/* Left Column: 4 Conventional Approach Nodes */}
            {convOrder.map((id, i) => {
              const node = conventional.find((n) => n.id === id);
              if (!node) return null;
              const y = 62 + i * 96;
              const isSel = selectedId === node.id;
              return (
                <g
                  key={node.id}
                  onClick={() => setSelectedId(node.id)}
                  style={{ cursor: "pointer" }}
                  role="button"
                  tabIndex={0}
                >
                  <rect
                    x="26"
                    y={y}
                    width="300"
                    height="78"
                    rx="8"
                    fill={isSel ? "#FFF1F2" : "#FFFFFF"}
                    stroke={isSel ? "#BE123C" : "#CBD5E1"}
                    strokeWidth={isSel ? 2 : 1}
                  />
                  <rect x="26" y={y} width="4" height="78" rx="2" fill={isSel ? "#BE123C" : "#94A3B8"} />
                  <text x="42" y={y + 23} fill="#18181B" fontSize="13" fontWeight="600" fontFamily="Space Grotesk, sans-serif">
                    {node.title}
                  </text>
                  <text x="42" y={y + 42} fill="#71717A" fontSize="10" fontFamily="JetBrains Mono, monospace">
                    {node.examples.length > 42 ? `${node.examples.slice(0, 41)}...` : node.examples}
                  </text>
                  <text x="42" y={y + 62} fill="#BE123C" fontSize="10" fontWeight="500" fontFamily="JetBrains Mono, monospace">
                    {node.metric.slice(0, 42)}{node.metric.length > 42 ? "..." : ""}
                  </text>
                </g>
              );
            })}

            {/* Right Column: 4 kane3d Pipeline Nodes */}
            {kaneOrder.map((id, i) => {
              const node = kane3dNodes.find((n) => n.id === id);
              if (!node) return null;
              const y = 62 + i * 96;
              const isSel = selectedId === node.id;
              return (
                <g
                  key={node.id}
                  onClick={() => setSelectedId(node.id)}
                  style={{ cursor: "pointer" }}
                  role="button"
                  tabIndex={0}
                >
                  <rect
                    x="516"
                    y={y}
                    width="398"
                    height="78"
                    rx="8"
                    fill={isSel ? "#FFFFFF" : "rgba(255,255,255,0.88)"}
                    stroke={isSel ? "#0F766E" : "#99F6E4"}
                    strokeWidth={isSel ? 2.2 : 1.1}
                  />
                  <rect x="516" y={y} width="5" height="78" rx="2" fill="#0F766E" />
                  <text x="533" y={y + 22} fill="#0F766E" fontSize="10" fontWeight="600" fontFamily="JetBrains Mono, monospace">
                    {node.badge.toUpperCase()}
                  </text>
                  <text x="533" y={y + 42} fill="#18181B" fontSize="13" fontWeight="700" fontFamily="Space Grotesk, sans-serif">
                    {node.title}
                  </text>
                  <text x="533" y={y + 62} fill="#52525B" fontSize="10" fontFamily="JetBrains Mono, monospace">
                    {node.compression.slice(0, 56)}{node.compression.length > 56 ? "..." : ""}
                  </text>
                </g>
              );
            })}
          </svg>
        </div>

        {/* Right-Hand Node Detail Inspector */}
        {selectedNode && (
          <aside className="node-inspector">
            <div style={{ display: "flex", gap: 8, alignItems: "center", marginBottom: 8 }}>
              <span className={`tag ${isKaneNode ? "tag-teal" : "tag-crimson"}`}>
                {isKaneNode ? selectedNode.badge : "Conventional Bottleneck"}
              </span>
            </div>

            <h3 style={{ margin: "0 0 8px", fontSize: 18, fontWeight: 700, color: "var(--ink)", letterSpacing: "-0.02em" }}>
              {selectedNode.title}
            </h3>

            {selectedNode.examples && (
              <p className="mono" style={{ margin: "0 0 10px", fontSize: 11.5, color: "var(--ink-muted)" }}>
                Representative codes: {selectedNode.examples}
              </p>
            )}

            <div className="equation-box">{selectedNode.equation}</div>

            {isKaneNode ? (
              <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
                <div className="mini-kv">
                  <span className="mini-k">Memory / Basis Compression</span>
                  <span className="mini-v" style={{ color: "var(--accent)" }}>
                    {selectedNode.compression}
                  </span>
                </div>
                <div className="mini-kv">
                  <span className="mini-k">Measured Single-GPU Speedup &amp; Parity</span>
                  <span className="mini-v">{selectedNode.speedup}</span>
                </div>
                <div className="mini-kv" style={{ paddingTop: 10, borderTop: "1px solid var(--border)" }}>
                  <span className="mini-k">Implementation Summary</span>
                  <p style={{ margin: "4px 0 0", fontSize: 13, color: "var(--ink-secondary)", lineHeight: 1.55 }}>
                    {selectedNode.details}
                  </p>
                </div>
              </div>
            ) : (
              <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
                <div className="mini-kv">
                  <span className="mini-k">Measured Failure / Limit</span>
                  <span className="mini-v" style={{ color: "var(--data-trap)" }}>
                    {selectedNode.metric}
                  </span>
                </div>
                <div className="mini-kv" style={{ paddingTop: 10, borderTop: "1px solid var(--border)" }}>
                  <span className="mini-k">Root Numerical Bottleneck</span>
                  <p style={{ margin: "4px 0 0", fontSize: 13, color: "var(--ink-secondary)", lineHeight: 1.55 }}>
                    {selectedNode.bottleneck}
                  </p>
                </div>
              </div>
            )}
          </aside>
        )}
      </div>
    </div>
  );
}
