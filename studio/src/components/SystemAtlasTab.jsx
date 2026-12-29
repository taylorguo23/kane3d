import React, { useMemo, useState } from "react";
import { ArrowRightIcon } from "./Icons.jsx";

export default function SystemAtlasTab({ presets, onOpenInStudio }) {
  const [trackFilter, setTrackFilter] = useState("ALL");

  const tracks = useMemo(() => {
    const uniq = Array.from(new Set(presets.map((p) => p.track)));
    return ["ALL", ...uniq];
  }, [presets]);

  const filtered = useMemo(() => {
    if (trackFilter === "ALL") return presets;
    return presets.filter((p) => p.track === trackFilter);
  }, [presets, trackFilter]);

  return (
    <div>
      <div className="page-intro">
        <div>
          <h1 className="page-heading">System Atlas: All Handled Nanostructures</h1>
          <p className="page-lead">
            Ten production nanostructure families verified across three crystal symmetries (zincblende, rocksalt IV-VI, cubic Pm-3m halide perovskite), 3D continuum 8-band Kane k.p, and Track B 10,000-QD multiscale arrays.
          </p>
        </div>
        <div className="page-stats-strip">
          <div className="stat-pair">
            <span className="stat-pair-val">19</span>
            <span className="stat-pair-lbl">DOI-Verified SK Cards</span>
          </div>
          <div className="stat-pair">
            <span className="stat-pair-val">262.14M</span>
            <span className="stat-pair-lbl">Max Box-Equiv Atoms (1 GPU)</span>
          </div>
          <div className="stat-pair">
            <span className="stat-pair-val">532</span>
            <span className="stat-pair-lbl">Automated Loop 1-3 + Studio Tests</span>
          </div>
        </div>
      </div>

      {/* Asymmetric 2-column Nano Banana 3 Studio Render Showcase */}
      <div className="showcase-asymmetric">
        <article className="render-figure-card">
          <div className="render-figure-media">
            <img
              src="./renders/cqd_render_cqd_superlattice.png"
              alt="Colloidal quantum dot superlattice with core-shell epitaxial necks rendered in Nano Banana 3"
            />
          </div>
          <div className="render-figure-body">
            <div>
              <div style={{ display: "flex", gap: 8, alignItems: "center", marginBottom: 6 }}>
                <span className="tag tag-teal">Track A1 / A3</span>
                <span className="tag">n=320: 262.14M Box Atoms</span>
              </div>
              <h3 className="atlas-card-title" style={{ marginBottom: 4 }}>
                3D Colloidal Quantum Dot Supercrystal &amp; Core/Shell Assembly
              </h3>
              <p style={{ margin: 0, fontSize: 13, color: "var(--ink-secondary)", maxWidth: "60ch" }}>
                Vacuum-pored HgTe/CdTe and true 2-anion CdSe/ZnS supercrystals solved with B=4 block-sparse void skipping (62.4% VRAM saving) and int8 analytic Eshelby radial strain in 15.31 GiB on a single A100-40GB.
              </p>
            </div>
            <button
              type="button"
              className="btn btn-primary btn-compact"
              onClick={() => onOpenInStudio("disordered_cqd_film")}
            >
              Open in 3D Studio <ArrowRightIcon size={12} />
            </button>
          </div>
        </article>

        <div className="showcase-stack">
          <article className="render-figure-card">
            <div className="render-figure-media">
              <img
                src="./renders/cqd_render_perovskite_cspbbr3.png"
                alt="CsPbBr3 cubic Pm-3m halide perovskite nanocube with corner-sharing PbBr6 octahedra"
              />
            </div>
            <div className="render-figure-body">
              <div>
                <div style={{ display: "flex", gap: 6, marginBottom: 4 }}>
                  <span className="tag tag-teal">Cubic Pm-3m</span>
                  <span className="tag">119.44M ABX3 Atoms</span>
                </div>
                <h3 className="atlas-card-title" style={{ fontSize: 14 }}>
                  CsPbBr3 Corner-Sharing [PbBr6] Octahedral Nanocubes
                </h3>
              </div>
              <button
                type="button"
                className="btn btn-compact"
                onClick={() => onOpenInStudio("perovskite_cspbbr3_cube")}
              >
                Inspect <ArrowRightIcon size={12} />
              </button>
            </div>
          </article>

          <article className="render-figure-card">
            <div className="render-figure-media">
              <img
                src="./renders/cqd_render_2d_honeycomb_pbse.png"
                alt="2D honeycomb PbSe necked colloidal quantum dot superlattice"
              />
            </div>
            <div className="render-figure-body">
              <div>
                <div style={{ display: "flex", gap: 6, marginBottom: 4 }}>
                  <span className="tag tag-amber">2D Honeycomb QDSL</span>
                  <span className="tag">Kalesaki PRX 2014</span>
                </div>
                <h3 className="atlas-card-title" style={{ fontSize: 14 }}>
                  2D Honeycomb PbSe / HgTe Epitaxially Necked Superlattice
                </h3>
              </div>
              <button
                type="button"
                className="btn btn-compact"
                onClick={() => onOpenInStudio("qdsl_2d_honeycomb")}
              >
                Inspect <ArrowRightIcon size={12} />
              </button>
            </div>
          </article>
        </div>
      </div>

      {/* Filter Bar for All 10 Handled Systems */}
      <div className="filter-bar">
        <div className="filter-pills">
          {tracks.map((tr) => (
            <button
              key={tr}
              type="button"
              className={`btn btn-subtle btn-compact${trackFilter === tr ? " active" : ""}`}
              onClick={() => setTrackFilter(tr)}
            >
              {tr}
            </button>
          ))}
        </div>
        <span className="mono" style={{ fontSize: 12, color: "var(--ink-muted)" }}>
          Showing {filtered.length} of {presets.length} verified kane3d v2.1.0 systems
        </span>
      </div>

      {/* Clean 2-column Structured Cards for All 10 Handled Systems */}
      <div className="atlas-cards-grid">
        {filtered.map((preset) => (
          <article key={preset.id} className="atlas-card">
            <div className="atlas-card-head">
              <div>
                <div style={{ display: "flex", gap: 6, flexWrap: "wrap", marginBottom: 6 }}>
                  <span className="tag tag-teal">{preset.track}</span>
                  <span className="tag">{preset.category}</span>
                </div>
                <h3 className="atlas-card-title">{preset.name}</h3>
              </div>
              <button
                type="button"
                className="btn btn-primary btn-compact"
                onClick={() => onOpenInStudio(preset.id)}
              >
                Open in 3D Studio <ArrowRightIcon size={12} />
              </button>
            </div>

            <p style={{ margin: 0, fontSize: 13, color: "var(--ink-secondary)" }}>{preset.summary}</p>

            <div className="atlas-metrics-row">
              <div className="mini-kv">
                <span className="mini-k">Material &amp; Basis</span>
                <span className="mini-v">{preset.material} | {preset.basis}</span>
              </div>
              <div className="mini-kv">
                <span className="mini-k">Primary Solver</span>
                <span className="mini-v">{preset.solver}</span>
              </div>
            </div>

            <div
              style={{
                paddingTop: 8,
                borderTop: "1px solid var(--border)",
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
                gap: 10,
              }}
            >
              <span className="mono" style={{ fontSize: 11.5, color: "var(--accent)" }}>
                Verified v2.1.0: {preset.verifiedMetric}
              </span>
            </div>
          </article>
        ))}
      </div>
    </div>
  );
}
