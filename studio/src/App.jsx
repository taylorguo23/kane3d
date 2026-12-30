import React, { useEffect, useState, useRef } from "react";
import { FALLBACK_CATALOG } from "./data/fallbackCatalog.js";
import { generateProceduralScene } from "./data/proceduralScenes.js";
import {
  fetchCatalog,
  fetchParametricScene,
  runFastAudit,
  uploadStructureFile,
} from "./api/studioClient.js";
import {
  BrandLatticeIcon,
  ChartBarsIcon,
  CubeIcon,
  GridAtlasIcon,
  PipelineIcon,
} from "./components/Icons.jsx";
import StudioTab from "./components/StudioTab.jsx";
import SystemAtlasTab from "./components/SystemAtlasTab.jsx";
import MethodologyTab from "./components/MethodologyTab.jsx";
import BenchmarksTab from "./components/BenchmarksTab.jsx";
import DeviceBadge from "./components/DeviceBadge.jsx";

import { useRuns } from "./api/useRuns.js";
import { RunBar, Results, History, CAGE } from "./components/RunViews.jsx";
import "./styles/runs.css";

const TABS = [
  { id: "studio", label: "3D Studio & Upload", Icon: CubeIcon },
  { id: "results", label: "Results", Icon: ChartBarsIcon },
  { id: "history", label: "History", Icon: HistoryIcon },
  { id: "atlas", label: "System Atlas", Icon: GridAtlasIcon },
  { id: "methodology", label: "Methods", Icon: PipelineIcon },
  { id: "benchmarks", label: "Benchmarks", Icon: ChartBarsIcon },
];

function HistoryIcon({size}) {
  return <svg viewBox="0 0 24 24" width={size} height={size} fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" aria-hidden="true">
    <circle cx="12" cy="12" r="9" /><path d="M12 7v5l4 2" />
  </svg>;
}

export default function App() {
  const [activeTab, setActiveTab] = useState("studio");
  const runs = useRuns(setActiveTab);
  const sceneIndex = useRef(0);
  const navigate = (id) => {
    if (id === "history") runs.refresh();
    setActiveTab(id);
    window.scrollTo(0,0);
  };
  const [catalog, setCatalog] = useState(FALLBACK_CATALOG);
  const [serverLive, setServerLive] = useState(false);

  const initialPreset =
    FALLBACK_CATALOG.presets.find((p) => p.id === "qdsl_3d_necked") ||
    FALLBACK_CATALOG.presets[0];
  const [selectedPresetId, setSelectedPresetId] = useState(initialPreset.id);
  const [params, setParams] = useState({ ...(initialPreset.defaults || {}) });
  const [renderMode, setRenderMode] = useState(initialPreset.defaultRenderMode);
  const [sceneData, setSceneData] = useState(() =>
    generateProceduralScene(initialPreset.id, initialPreset.defaults)
  );
  const [loadingScene, setLoadingScene] = useState(false);
  const [uploadError, setUploadError] = useState("");
  const [auditResult, setAuditResult] = useState(null);
  const [auditLoading, setAuditLoading] = useState(false);

  // Hydrate catalog + initial scene from live /api/* when available
  useEffect(() => {
    let cancelled = false;
    const token = ++sceneIndex.current;
    (async () => {
      const catRes = await fetchCatalog();
      if (cancelled || token !== sceneIndex.current) return;
      setServerLive(catRes.live);
      setCatalog(catRes.catalog);

      const first =
        catRes.catalog.presets.find((p) => p.id === "qdsl_3d_necked") ||
        catRes.catalog.presets[0] ||
        initialPreset;
      const firstParams = { ...(first.defaults || first.params || {}) };
      setSelectedPresetId(first.id);
      setParams(firstParams);
      const sceneRes = await fetchParametricScene(first.id, firstParams);
      if (cancelled || token !== sceneIndex.current) return;
      setServerLive((prev) => prev || sceneRes.live);
      setSceneData(sceneRes.scene);
      if (sceneRes.scene.default_render_mode) {
        setRenderMode(sceneRes.scene.default_render_mode);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, []);

  const loadPreset = async (presetId, restored = null) => {
    const token = ++sceneIndex.current;
    const preset = catalog.presets.find((p) => p.id === presetId) || catalog.presets[0];
    const nextParams = { ...(preset.defaults || preset.params || {}) };
    if (restored) {
      for (const c of preset.controls) {
        if (c.name in restored) nextParams[c.name] = restored[c.name];
      }
    }
    setSelectedPresetId(preset.id);
    setParams(nextParams);
    setUploadError("");
    setAuditResult(null);
    setLoadingScene(true);

    try {
      const res = await fetchParametricScene(preset.id, nextParams);
      if (token !== sceneIndex.current) return;
      setServerLive(res.live);
      setSceneData(res.scene);
      setRenderMode(res.scene.default_render_mode || preset.defaultRenderMode || "regions");
    } finally {
      if (token === sceneIndex.current) setLoadingScene(false);
    }
  };

  const handleParamChange = async (key, value) => {
    const token = ++sceneIndex.current;
    setLoadingScene(true);
    const nextParams = { ...params, [key]: value };
    setParams(nextParams);
    setAuditResult(null);
    const res = await fetchParametricScene(selectedPresetId, nextParams);
    if (token !== sceneIndex.current) return;
    setLoadingScene(false);
    setServerLive(res.live);
    setSceneData(res.scene);
  };

  const handleUploadFile = async (filename, content) => {
    const token = ++sceneIndex.current;
    setUploadError("");
    setAuditResult(null);
    setLoadingScene(true);
    try {
      const res = await uploadStructureFile(filename, content);
      if (token !== sceneIndex.current) return;
      setServerLive(res.live);
      setSceneData(res.scene);
      if (res.scene.default_render_mode) {
        setRenderMode(res.scene.default_render_mode);
      }
    } catch (err) {
      if (token === sceneIndex.current) setUploadError(err?.message || "Failed to parse structure file.");
    } finally {
      if (token === sceneIndex.current) setLoadingScene(false);
    }
  };

  const handleRunAudit = async () => {
    const token = sceneIndex.current;
    setAuditLoading(true);
    try {
      const isUploaded =
        sceneData?.source === "live_upload" ||
        sceneData?.source === "offline_upload" ||
        sceneData?.preset_id === null;
      const res = await runFastAudit({
        presetId: isUploaded ? null : sceneData?.preset_id || selectedPresetId,
        material: sceneData?.material || "HgTe",
        diameterNm: isUploaded
          ? sceneData?.estimated_diameter_nm ?? 2.4
          : params.core_diameter_nm ?? params.diameter_nm ?? params.a_nm ?? 3.5,
        params: isUploaded ? {} : params,
      });
      if (token !== sceneIndex.current) return;
      setServerLive((prev) => prev || res.live);
      setAuditResult(res.audit);
    } finally {
      setAuditLoading(false);
    }
  };

  const restore = (run) => {
    navigate("studio");
    loadPreset(run.preset_id, run.params);
  };

  const handleOpenFromAtlas = (presetId) => {
    setActiveTab("studio");
    loadPreset(presetId);
    window.scrollTo({ top: 0, behavior: "smooth" });
  };

  return (
    <>
      <header className="studio-header">
        <div className="studio-header-inner">
          <div className="brand-group">
            <span className="brand-mark">
              <BrandLatticeIcon size={16} />
            </span>
            <span className="brand-title">kane3d Studio</span>
            <span className="version-badge">v{catalog.version}</span>
          </div>

          <nav className="nav-tabs" aria-label="kane3d Studio sections">
            {TABS.map(({ id, label, Icon }) => (
              <button
                key={id}
                type="button"
                className={`nav-tab${activeTab === id ? " active" : ""}`}
                onClick={() => navigate(id)}
              >
                <Icon size={15} />
                {label}
              </button>
            ))}
          </nav>

          <div className="header-right">
            <DeviceBadge />
          </div>
        </div>
      </header>

      <main className="studio-main">
        <RunBar runs={runs} inStudio={activeTab === "studio"}
          presetId={String(sceneData?.source).includes("upload") ? null : selectedPresetId}
          params={params} loading={loadingScene} sceneError={sceneData?.sceneError}
          live={serverLive && sceneData?.source === "live_backend" && sceneData.preset_id === selectedPresetId}
          onExample={() => loadPreset(CAGE)} />
        {activeTab === "results" && <Results runs={runs} onRestore={restore}
          onStudio={() => navigate("studio")} onHistory={() => navigate("history")} />}
        {activeTab === "history" && <History runs={runs} onRestore={restore} onStudio={() => navigate("studio")} />}
        {activeTab === "benchmarks" && <p className="page-lead">
          GPU benchmarks come from the v2.1.0 archive. GPU performance and scaling remain unverified for this release.
        </p>}
        {activeTab === "studio" && (
          <StudioTab
            presets={catalog.presets}
            selectedPresetId={selectedPresetId}
            params={params}
            sceneData={sceneData}
            loadingScene={loadingScene}
            renderMode={renderMode}
            onRenderModeChange={setRenderMode}
            onSelectPreset={loadPreset}
            onParamChange={handleParamChange}
            onUploadFile={handleUploadFile}
            onRunAudit={handleRunAudit}
            auditResult={auditResult}
            auditLoading={auditLoading}
            uploadError={uploadError}
            serverLive={serverLive}
          />
        )}

        {activeTab === "atlas" && (
          <SystemAtlasTab presets={catalog.presets} onOpenInStudio={handleOpenFromAtlas} />
        )}

        {activeTab === "methodology" && (
          <MethodologyTab methodologyTracks={catalog.methodology_tracks} />
        )}

        {activeTab === "benchmarks" && (
          <BenchmarksTab
            peerComparison={catalog.peer_comparison}
            benchmarks={catalog.benchmarks}
          />
        )}
      </main>
    </>
  );
}
