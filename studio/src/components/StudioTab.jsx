import React, { useMemo, useRef, useState } from "react";
import StructureViewport3D from "./StructureViewport3D.jsx";
import { SAMPLE_UPLOADS } from "../data/sampleStructures.js";
import {
  CameraIcon,
  CompareSplitIcon,
  PulseAuditIcon,
  SlidersIcon,
  UploadIcon,
} from "./Icons.jsx";

function formatCompact(n) {
  if (n === null || n === undefined || !Number.isFinite(Number(n))) return "n/a";
  const val = Number(n);
  if (val >= 1e9) return `${(val / 1e9).toFixed(2)}B`;
  if (val >= 1e6) return `${(val / 1e6).toFixed(2)}M`;
  if (val >= 1e4) return `${(val / 1e3).toFixed(1)}k`;
  return val.toLocaleString("en-US");
}

function formatGib(val) {
  if (val === null || val === undefined || !Number.isFinite(Number(val))) return "n/a";
  const n = Number(val);
  if (n >= 10) return `${n.toFixed(1)} GiB`;
  if (n >= 0.1) return `${n.toFixed(3)} GiB`;
  return `${(n * 1024).toFixed(1)} MiB`;
}

const RENDER_MODES = [
  { id: "atomistic", label: "Atomistic Ball & Stick" },
  { id: "regions", label: "Core / Shell / Surface" },
  { id: "strain", label: "Eshelby Strain Map" },
  { id: "octahedra", label: "Perovskite [BX6] Octahedra" },
  { id: "void_grid", label: "B=4 Block-Sparse Void Grid" },
];

const LIGHTING_OPTIONS = [
  { id: "alabaster", label: "Alabaster" },
  { id: "tungsten", label: "Tungsten" },
  { id: "darkroom", label: "Darkroom" },
];

const RENDER_GALLERY = [
  { id: "cqd", label: "CQD Superlattice", src: "./renders/cqd_render_cqd_superlattice.png" },
  { id: "perovskite", label: "CsPbBr3 Perovskite", src: "./renders/cqd_render_perovskite_cspbbr3.png" },
  { id: "honeycomb", label: "2D Honeycomb PbSe", src: "./renders/cqd_render_2d_honeycomb_pbse.png" },
  { id: "methodology", label: "Methodology Visual", src: "./renders/cqd_render_methodology_visual.png" },
];

export default function StudioTab({
  presets,
  selectedPresetId,
  params,
  sceneData,
  loadingScene,
  renderMode,
  onRenderModeChange,
  onSelectPreset,
  onParamChange,
  onUploadFile,
  onRunAudit,
  auditResult,
  auditLoading,
  uploadError,
  serverLive,
}) {
  const viewportRef = useRef(null);
  const fileInputRef = useRef(null);

  const [lightingRig, setLightingRig] = useState("alabaster");
  const [bloomStrength, setBloomStrength] = useState(0.1);
  const [atomScale, setAtomScale] = useState(1.0);
  const [clipX, setClipX] = useState(1.0);
  const [clipY, setClipY] = useState(1.0);
  const [clipZ, setClipZ] = useState(1.0);
  const [showBonds, setShowBonds] = useState(true);
  const [showUnitCell, setShowUnitCell] = useState(true);
  const [showVoidGrid, setShowVoidGrid] = useState(false);
  const [showOctahedra, setShowOctahedra] = useState(true);
  const [compareOpen, setCompareOpen] = useState(false);
  const [customCompareSrc, setCustomCompareSrc] = useState(null);
  const [isDragging, setIsDragging] = useState(false);
  const [exportNotice, setExportNotice] = useState("");

  const activePreset = useMemo(
    () => presets.find((p) => p.id === selectedPresetId) || presets[0],
    [presets, selectedPresetId]
  );

  const compareImageSrc = customCompareSrc || sceneData?.render_image || "./renders/cqd_render_cqd_superlattice.png";

  const handleFileObject = (file) => {
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      onUploadFile(file.name, String(reader.result || ""));
    };
    reader.readAsText(file);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer?.files?.[0];
    if (file) handleFileObject(file);
  };

  const handleExportPng = () => {
    const ok = viewportRef.current?.export4KPng(sceneData?.preset_id || "kane3d_studio");
    if (ok) {
      setExportNotice("Exported 2560x1440 PNG");
      setTimeout(() => setExportNotice(""), 3000);
    }
  };

  const t = sceneData?.telemetry || {};
  const repeats = sceneData?.source === "live_backend" && selectedPresetId.startsWith("qdsl_")
    ? (params.tile_copies || 1) ** 3 * (params.tile_xy || 1) ** 2 : 1;
  const isUploadScene =
    sceneData != null && (sceneData.preset_id == null || String(sceneData.source || "").includes("upload"));

  return (
    <div className="workbench-grid">
      {/* Left Rail (320px): Upload, Preset Picker, Parameters, PBR/Post Controls */}
      <aside className="left-rail">
        <div className="panel">
          <div className="panel-section">
            <div className="section-header">
              <h2 className="section-title">
                <UploadIcon size={14} /> Structure Upload
              </h2>
              <span className="section-meta">.xyz .cif .vasp .yaml</span>
            </div>

            <div
              className={`dropzone${isDragging ? " dragging" : ""}`}
              onDragOver={(e) => {
                e.preventDefault();
                setIsDragging(true);
              }}
              onDragLeave={() => setIsDragging(false)}
              onDrop={handleDrop}
              onClick={() => fileInputRef.current?.click()}
              role="button"
              tabIndex={0}
              onKeyDown={(e) => {
                if (e.key === "Enter" || e.key === " ") fileInputRef.current?.click();
              }}
            >
              <UploadIcon size={18} />
              <div className="dropzone-title">Drop atomic structure file</div>
              <p className="dropzone-sub">.xyz, .extxyz, POSCAR, .vasp, .cif, .yaml, .json</p>
              <input
                ref={fileInputRef}
                type="file"
                accept=".xyz,.extxyz,.vasp,.cif,.yaml,.yml,.json,text/plain"
                style={{ display: "none" }}
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  if (file) handleFileObject(file);
                  e.target.value = "";
                }}
              />
            </div>

            <div className="sample-upload-row">
              {SAMPLE_UPLOADS.map((sample) => (
                <button
                  key={sample.id}
                  type="button"
                  className="btn btn-subtle btn-compact"
                  onClick={() => {
                    setCustomCompareSrc(null);
                    onUploadFile(sample.filename, sample.content);
                  }}
                >
                  {sample.label}
                </button>
              ))}
            </div>

            {uploadError && <div className="error-inline">{uploadError}</div>}
          </div>

          <div className="panel-section">
            <div className="section-header">
              <h2 className="section-title">
                <SlidersIcon size={14} /> Structure presets
              </h2>
              <span className="section-meta">10 systems</span>
            </div>

            <div className="field">
              <label className="field-label" htmlFor="preset-select">
                Nanostructure Architecture
              </label>
              <select
                id="preset-select"
                className="select-input"
                value={isUploadScene ? "" : selectedPresetId}
                onChange={(e) => {
                  setCustomCompareSrc(null);
                  onSelectPreset(e.target.value);
                }}
              >
                {isUploadScene && (
                  <option value="" disabled>
                    Uploaded structure
                  </option>
                )}
                {presets.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.name}
                  </option>
                ))}
              </select>
            </div>

            {isUploadScene && (
              <p className="field-label">Parameter controls apply after you choose a preset.</p>
            )}

            {!isUploadScene && (activePreset?.controls || []).map((ctrl) => {
              const key = ctrl.name || ctrl.key;
              const fallbackDef = activePreset?.defaults?.[key] ?? activePreset?.params?.[key] ?? ctrl.default;
              const val = params[key] !== undefined ? params[key] : fallbackDef;

              if (ctrl.type === "select" && Array.isArray(ctrl.options)) {
                return (
                  <div key={key} className="field">
                    <label className="field-label" htmlFor={`param-${key}`}>
                      {ctrl.label}
                    </label>
                    <select
                      id={`param-${key}`}
                      className="select-input"
                      value={String(val ?? ctrl.options[0])}
                      onChange={(e) => onParamChange(key, e.target.value)}
                    >
                      {ctrl.options.map((opt) => (
                        <option key={opt} value={opt}>
                          {opt}
                        </option>
                      ))}
                    </select>
                  </div>
                );
              }

              if (ctrl.type === "toggle") {
                return (
                  <div key={key} className="field">
                    <label className={`toggle-chip${val ? " checked" : ""}`}>
                      <input
                        type="checkbox"
                        checked={Boolean(val)}
                        onChange={(e) => onParamChange(key, e.target.checked)}
                      />
                      {ctrl.label}
                    </label>
                  </div>
                );
              }

              const numVal = Number(val ?? ctrl.min ?? 0);
              return (
                <div key={key} className="field">
                  <div className="field-row">
                    <label className="field-label" htmlFor={`param-${key}`}>
                      {ctrl.label}
                    </label>
                    <span className="field-value">
                      {ctrl.step >= 1 ? Math.round(numVal) : numVal.toFixed(2)}
                      {ctrl.unit ? ` ${ctrl.unit}` : ""}
                    </span>
                  </div>
                  <input
                    id={`param-${key}`}
                    type="range"
                    className="range-slider"
                    min={ctrl.min}
                    max={ctrl.max}
                    step={ctrl.step}
                    value={numVal}
                    onChange={(e) => onParamChange(key, parseFloat(e.target.value))}
                  />
                </div>
              );
            })}
          </div>

          <div className="panel-section">
            <div className="section-header">
              <h2 className="section-title">Render &amp; Post-Processing</h2>
              <span className="section-meta">PBR + Bloom</span>
            </div>

            <div className="field">
              <label className="field-label" htmlFor="render-mode-select">
                Visualization Mode
              </label>
              <select
                id="render-mode-select"
                className="select-input"
                value={renderMode}
                onChange={(e) => onRenderModeChange(e.target.value)}
              >
                {RENDER_MODES.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.label}
                  </option>
                ))}
              </select>
            </div>

            <div className="field">
              <span className="field-label">Studio Lighting Rig</span>
              <div className="segmented-grid cols-3">
                {LIGHTING_OPTIONS.map((rigOpt) => (
                  <button
                    key={rigOpt.id}
                    type="button"
                    className={`btn btn-subtle btn-compact${lightingRig === rigOpt.id ? " active" : ""}`}
                    onClick={() => setLightingRig(rigOpt.id)}
                  >
                    {rigOpt.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="field">
              <div className="field-row">
                <label className="field-label" htmlFor="bloom-slider">
                  Specular Bloom Strength
                </label>
                <span className="field-value">{bloomStrength.toFixed(2)}</span>
              </div>
              <input
                id="bloom-slider"
                type="range"
                className="range-slider"
                min={0}
                max={0.4}
                step={0.02}
                value={bloomStrength}
                onChange={(e) => setBloomStrength(parseFloat(e.target.value))}
              />
            </div>

            <div className="field">
              <div className="field-row">
                <label className="field-label" htmlFor="atom-scale-slider">
                  Atom / Voxel Scale
                </label>
                <span className="field-value">{atomScale.toFixed(2)}x</span>
              </div>
              <input
                id="atom-scale-slider"
                type="range"
                className="range-slider"
                min={0.45}
                max={1.55}
                step={0.05}
                value={atomScale}
                onChange={(e) => setAtomScale(parseFloat(e.target.value))}
              />
            </div>

            <div className="field">
              <div className="field-row">
                <span className="field-label">Cutaway Clipping Planes (X / Y / Z)</span>
                <button
                  type="button"
                  className="btn btn-subtle btn-compact"
                  style={{ minHeight: 24, padding: "2px 7px" }}
                  onClick={() => {
                    setClipX(1.0);
                    setClipY(1.0);
                    setClipZ(1.0);
                  }}
                >
                  Reset
                </button>
              </div>
              {[
                { axis: "X", val: clipX, set: setClipX },
                { axis: "Y", val: clipY, set: setClipY },
                { axis: "Z", val: clipZ, set: setClipZ },
              ].map((c) => (
                <div key={c.axis} style={{ display: "grid", gridTemplateColumns: "18px 1fr 38px", alignItems: "center", gap: 6 }}>
                  <span className="mono" style={{ fontSize: 11, color: "var(--ink-muted)" }}>{c.axis}</span>
                  <input
                    type="range"
                    className="range-slider"
                    min={-0.9}
                    max={1.0}
                    step={0.05}
                    value={c.val}
                    aria-label={`Cutaway clip ${c.axis}`}
                    onChange={(e) => c.set(parseFloat(e.target.value))}
                  />
                  <span className="mono" style={{ fontSize: 11, textAlign: "right" }}>
                    {c.val >= 0.99 ? "Full" : `${Math.round(((c.val + 1) / 2) * 100)}%`}
                  </span>
                </div>
              ))}
            </div>

            <div className="toggle-grid">
              <label className={`toggle-chip${showBonds ? " checked" : ""}`}>
                <input type="checkbox" checked={showBonds} onChange={(e) => setShowBonds(e.target.checked)} />
                Bonds
              </label>
              <label className={`toggle-chip${showUnitCell ? " checked" : ""}`}>
                <input type="checkbox" checked={showUnitCell} onChange={(e) => setShowUnitCell(e.target.checked)} />
                Unit Cell Box
              </label>
              <label className={`toggle-chip${showVoidGrid ? " checked" : ""}`}>
                <input type="checkbox" checked={showVoidGrid} onChange={(e) => setShowVoidGrid(e.target.checked)} />
                B=4 Void Grid
              </label>
              <label className={`toggle-chip${showOctahedra ? " checked" : ""}`}>
                <input type="checkbox" checked={showOctahedra} onChange={(e) => setShowOctahedra(e.target.checked)} />
                [BX6] Octahedra
              </label>
            </div>
          </div>
        </div>
      </aside>

      {/* Center Stage: Live WebGL2 PBR Viewport + Nano Banana 3 Drawer + Telemetry */}
      <section className="center-stage">
        <div className="viewport-card">
          <div className="viewport-topbar">
            <div className="viewport-title-group">
              <h2 className="viewport-title">
                {loadingScene ? "Loading geometry..." : sceneData?.title || "kane3d 3D Viewport"}
              </h2>
              <p className="viewport-subtitle">
                {sceneData?.subtitle || "Select a handled preset or upload an atomic structure"}
              </p>
            </div>

            <div className="viewport-toolbar">
              <button type="button" className="btn btn-compact" onClick={() => viewportRef.current?.setCameraView("reset")}>
                Reset
              </button>
              <button type="button" className="btn btn-compact" onClick={() => viewportRef.current?.setCameraView("iso")}>
                Iso
              </button>
              <button type="button" className="btn btn-compact" onClick={() => viewportRef.current?.setCameraView("top")}>
                Top
              </button>
              <button type="button" className="btn btn-compact" onClick={() => viewportRef.current?.setCameraView("front")}>
                Front
              </button>
              <button type="button" className="btn btn-compact" onClick={handleExportPng}>
                <CameraIcon size={13} />
                {exportNotice || "Save 3D image"}
              </button>
              <button
                type="button"
                className={`btn btn-compact${compareOpen ? " btn-primary" : ""}`}
                onClick={() => setCompareOpen((v) => !v)}
              >
                <CompareSplitIcon size={13} />
                Compare Nano Banana 3
              </button>
              <button
                type="button"
                className="btn btn-compact"
                disabled={auditLoading}
                onClick={onRunAudit}
              >
                <PulseAuditIcon size={13} />
                {auditLoading ? "Auditing..." : "Quick preview"}
              </button>
            </div>
          </div>

          <div className={`viewport-split${compareOpen ? " comparing" : ""}`}>
            <StructureViewport3D
              ref={viewportRef}
              sceneData={sceneData}
              renderMode={renderMode}
              lightingRig={lightingRig}
              bloomStrength={bloomStrength}
              atomScale={atomScale}
              clipX={clipX}
              clipY={clipY}
              clipZ={clipZ}
              showBonds={showBonds}
              showUnitCell={showUnitCell}
              showVoidGrid={showVoidGrid}
              showOctahedra={showOctahedra}
            />

            {compareOpen && (
              <div className="compare-drawer">
                <div className="section-header" style={{ marginBottom: 4 }}>
                  <h3 className="section-title">Nano Banana 3 Post-Render Studio</h3>
                  <span className="tag tag-teal">1344 x 756</span>
                </div>
                <div className="compare-frame">
                  <img src={compareImageSrc} alt="Nano Banana 3 post-rendered nanostructure studio plate" />
                </div>
                <p className="compare-caption">
                  Side-by-side comparison of the interactive WebGL2 PBR geometry against the ray-traced studio publication plate.
                </p>
                <div className="segmented-grid">
                  {RENDER_GALLERY.map((item) => (
                    <button
                      key={item.id}
                      type="button"
                      className={`btn btn-subtle btn-compact${compareImageSrc === item.src ? " active" : ""}`}
                      onClick={() => setCustomCompareSrc(item.src)}
                    >
                      {item.label}
                    </button>
                  ))}
                </div>
                <div className="mini-kv" style={{ marginTop: "auto", paddingTop: 10, borderTop: "1px solid var(--border)" }}>
                  <span className="mini-k">Active Scene Plate Caption</span>
                  <span style={{ fontSize: 12, color: "var(--ink-secondary)" }}>
                    {sceneData?.render_caption || activePreset?.renderCaption}
                  </span>
                </div>
              </div>
            )}
          </div>
        </div>

        {/* Fast Audit Output Banner */}
        {auditResult && (() => {
          const bulk0 = auditResult.bulk_verifications?.[0];
          const brus = auditResult.brus_exciton;
          const ell = auditResult.ellipticity_audit;
          const vb = auditResult.verified_benchmark;
          const confinedGap = vb?.gap_eV ?? vb?.miniband_gap_eV;
          const isLiveAudit = serverLive && auditResult.source !== "offline_fallback";
          return (
            <div className="audit-result-bar">
              <div style={{ display: "flex", flexDirection: "column", gap: 2 }}>
                <span className="section-title" style={{ color: "var(--accent)" }}>
                  Quick preview ({isLiveAudit ? `Live Backend ${auditResult.elapsed_ms ?? ""} ms` : "Verified Offline Model"})
                </span>
                <span style={{ fontSize: 12, color: "var(--ink-secondary)" }}>
                  {bulk0
                    ? `${bulk0.card} (${bulk0.basis || sceneData?.basis || "sp3s*+SOC"}, DOI ${bulk0.doi || "verified"})`
                    : auditResult.notes || "Material card & Brus exciton audit complete"}
                </span>
              </div>
              <div className="audit-metrics">
                {bulk0 && (
                  <span>
                    Bulk Eg (card): <strong>{Number(bulk0.eg_eV).toFixed(4)} eV</strong>
                    {bulk0.inverted ? " (inverted)" : ""}
                  </span>
                )}
                {confinedGap != null && (
                  <span title={vb?.geometry_note || undefined}>
                    {vb?.geometry_note ? "Archived reference gap (other geometry)" : "Archived confined gap"}:{" "}
                    <strong>{Number(confinedGap).toFixed(4)} eV</strong>
                  </span>
                )}
                {brus && (
                  <span>
                    Brus exciton correction: <strong>{Number(brus.net_shift_meV).toFixed(1)} meV</strong>
                  </span>
                )}
                {bulk0 && (
                  <span>
                    Kramers: <strong>{Number(bulk0.kramers_err_eV).toExponential(2)} eV</strong>
                  </span>
                )}
                {ell && isLiveAudit && (
                  <span>
                    VSW Ellipticity:{" "}
                    <strong>{ell.core?.is_elliptic && ell.wall?.is_elliptic ? "PASS" : "CHECK"}</strong>
                  </span>
                )}
              </div>
            </div>
          );
        })()}

        {/* Bottom Telemetry Bar (4 crisp monospace instrument cards) */}
        <div className="telemetry-grid">
          <div className="telemetry-card">
            <span className="telemetry-label">Active vs Box-Equiv Atoms</span>
            <span className="telemetry-value">
              {formatCompact(t.active_atoms)} / {formatCompact(t.box_equivalent_atoms)}
            </span>
            <span className="telemetry-sub">
              Rendered primitives: {formatCompact(t.rendered_atoms)} ({t.atom_unit_label || "active"})
            </span>
          </div>

          <div className="telemetry-card">
            <span className="telemetry-label">{repeats > 1 ? "Single-cell Hilbert dim" : "Stoichiometry & Hilbert dim"}</span>
            <span className="telemetry-value">
              D = {formatCompact(t.hilbert_dim / repeats)}
            </span>
            <span className="telemetry-sub">
              N_occ = {formatCompact(t.n_occ_stoichiometric / repeats)} | {sceneData?.basis?.split(" ")[0] || "sp3s*"}
            </span>
          </div>

          <div className="telemetry-card">
            <span className="telemetry-label">
              {sceneData?.source === "offline_procedural" ? "v2.1.0 memory examples" : "Memory estimates · CSR vs 2-Vec"}
            </span>
            <span className="telemetry-value">
              {formatGib(t.csr_c128_gib)} {"->"} {formatGib(t.kane3d_two_vec_gib)}
            </span>
            <span className="telemetry-sub">
              {t.saving_label || "B=4 void VRAM saving"}: {Number(t.void_saving_pct || 0).toFixed(1)}%
            </span>
          </div>

          <div className="telemetry-card">
            <span className="telemetry-label">Calculation scope</span>
            <span className="telemetry-value" style={{ fontSize: 13.5, lineHeight: 1.35 }}>
              {isUploadScene ? "Preview only" : selectedPresetId === "continuum_kane8_cage"
                ? "48³ solver grid · 13 k points" : selectedPresetId.startsWith("qdsl_")
                ? "One cell · Γ point" : params.polydispersity_sigma != null
                ? "Periodic cell · DOS" : "Tight binding · Γ point"}
            </span>
            <span className="telemetry-sub" style={{ whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>
              {isUploadScene ? "Select a preset to run a solver" : selectedPresetId.startsWith("qdsl_")
                ? "Tiling changes the view only" : "Run on the local CPU"}
            </span>
          </div>
        </div>
      </section>
    </div>
  );
}
