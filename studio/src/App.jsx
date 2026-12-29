import React, { useEffect, useState } from "react";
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

const TABS = [
  { id: "studio", label: "3D Studio & Upload", Icon: CubeIcon },
  { id: "atlas", label: "System Atlas", Icon: GridAtlasIcon },
  { id: "methodology", label: "Methodology Scheme", Icon: PipelineIcon },
  { id: "benchmarks", label: "Peer Comparison & Benchmarks", Icon: ChartBarsIcon },
];

export default function App() {
  const [activeTab, setActiveTab] = useState("studio");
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
    (async () => {
      const catRes = await fetchCatalog();
      if (cancelled) return;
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
      if (cancelled) return;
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

  const loadPreset = async (presetId) => {
    const preset = catalog.presets.find((p) => p.id === presetId) || catalog.presets[0];
    const nextParams = { ...(preset.defaults || preset.params || {}) };
    setSelectedPresetId(preset.id);
    setParams(nextParams);
    setUploadError("");
    setAuditResult(null);
    setLoadingScene(true);

    try {
      const res = await fetchParametricScene(preset.id, nextParams);
      setServerLive(res.live);
      setSceneData(res.scene);
      setRenderMode(res.scene.default_render_mode || preset.defaultRenderMode || "regions");
    } finally {
      setLoadingScene(false);
    }
  };

  const handleParamChange = async (key, value) => {
    const nextParams = { ...params, [key]: value };
    setParams(nextParams);
    setAuditResult(null);
    const res = await fetchParametricScene(selectedPresetId, nextParams);
    setServerLive(res.live);
    setSceneData(res.scene);
  };

  const handleUploadFile = async (filename, content) => {
    setUploadError("");
    setAuditResult(null);
    setLoadingScene(true);
    try {
      const res = await uploadStructureFile(filename, content);
      setServerLive(res.live);
      setSceneData(res.scene);
      if (res.scene.default_render_mode) {
        setRenderMode(res.scene.default_render_mode);
      }
    } catch (err) {
      setUploadError(err?.message || "Failed to parse structure file.");
    } finally {
      setLoadingScene(false);
    }
  };

  const handleRunAudit = async () => {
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
      setServerLive((prev) => prev || res.live);
      setAuditResult(res.audit);
    } finally {
      setAuditLoading(false);
    }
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
                onClick={() => setActiveTab(id)}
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
        <p className="page-lead" style={{ maxWidth: "none", marginBottom: 12 }}>
          GPU benchmarks come from the v2.1.0 archive. GPU performance and scaling remain unverified for this release.
        </p>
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
