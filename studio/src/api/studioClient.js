/**
 * Boundary adapter for the kane3d Studio HTTP API (src/kane3d/web/studio_server.py).
 * Normalizes StructureScenePayload (species_ids + species_palette, region_ids + region_labels,
 * center_A centering, cell_vectors_A, continuum_voxels, physics_card) at the system boundary
 * and degrades cleanly to the verified offline catalog and procedural scenes if offline.
 */

import { FALLBACK_CATALOG, PRESETS } from "../data/fallbackCatalog.js";
import { generateProceduralScene } from "../data/proceduralScenes.js";
import { parseUploadedStructureOffline } from "../utils/structureParser.js";

const REGION_LABEL_TO_CANONICAL = {
  core: 0,
  shell: 1,
  interface_1ml: 1,
  spectator_a_site: 1,
  barrier: 1,
  surface: 2,
  ligand: 2,
  neck: 3,
  bridge: 3,
  trap: 4,
  trap_core: 4,
  trap_qd: 4,
};

function resolveRenderPath(path) {
  if (!path) return "./renders/cqd_render_cqd_superlattice.png";
  if (path.startsWith("http") || path.startsWith("./") || path.startsWith("data:")) return path;
  if (path.startsWith("/renders/")) return `.${path}`;
  return `./renders/${path}`;
}

function mapRegionLabel(labelOrId) {
  if (typeof labelOrId === "string") {
    const key = labelOrId.trim().toLowerCase();
    if (key in REGION_LABEL_TO_CANONICAL) return REGION_LABEL_TO_CANONICAL[key];
    if (key.includes("trap")) return 4;
    if (key.includes("neck")) return 3;
    if (key.includes("surf") || key.includes("lig")) return 2;
    if (key.includes("shell") || key.includes("inter") || key.includes("spect")) return 1;
    return 0;
  }
  if (typeof labelOrId === "number" && Number.isFinite(labelOrId)) return labelOrId;
  return 0;
}

function shiftVec3(arr, center) {
  if (!Array.isArray(arr) || !arr.length) return [];
  const [cx, cy, cz] = center;
  if (cx === 0 && cy === 0 && cz === 0) return arr;
  return arr.map(([x, y, z]) => [x - cx, y - cy, z - cz]);
}

function computeBoxFromCellVectors(cellVectors) {
  if (!Array.isArray(cellVectors) || cellVectors.length !== 3) return null;
  return cellVectors.map((v) =>
    Number(Math.max(4.0, Math.hypot(Number(v[0]) || 0, Number(v[1]) || 0, Number(v[2]) || 0)).toFixed(2))
  );
}

/**
 * Normalize live backend StructureScenePayload (schema_version kane3d.studio_scene.v1)
 * or offline procedural payloads into the single canonical internal Scene model.
 */
export function normalizeScenePayload(raw, fallbackPresetId = "single_qd_hgte") {
  if (!raw || typeof raw !== "object") {
    return generateProceduralScene(fallbackPresetId);
  }
  const preset = PRESETS.find((p) => p.id === (raw.preset_id || fallbackPresetId)) || PRESETS[0];

  const center =
    Array.isArray(raw.center_A) && raw.center_A.length === 3
      ? [Number(raw.center_A[0]) || 0, Number(raw.center_A[1]) || 0, Number(raw.center_A[2]) || 0]
      : [0, 0, 0];

  const rawAtoms = raw.atoms || {};
  const rawPos = rawAtoms.positions_A || rawAtoms.positions || [];

  // Reconstruct element symbols from either species_ids + species_palette OR direct species array
  let species = [];
  if (Array.isArray(rawAtoms.species_ids) && Array.isArray(rawAtoms.species_palette)) {
    const paletteMap = new Map(rawAtoms.species_palette.map((p) => [p.id, p.symbol]));
    species = rawAtoms.species_ids.map((id) => paletteMap.get(id) || rawAtoms.species_palette[id]?.symbol || "Hg");
  } else if (Array.isArray(rawAtoms.species)) {
    species = rawAtoms.species;
  } else {
    species = rawPos.map(() => "Hg");
  }

  // Reconstruct canonical region_ids (0=core, 1=shell, 2=surface, 3=neck, 4=trap)
  const rawRegions = rawAtoms.region_ids || rawAtoms.regions || [];
  const regionLabels = Array.isArray(rawAtoms.region_labels) ? rawAtoms.region_labels : null;
  const regionIds = rawPos.map((_, idx) => {
    const rVal = rawRegions[idx];
    if (regionLabels && typeof rVal === "number" && regionLabels[rVal] !== undefined) {
      return mapRegionLabel(regionLabels[rVal]);
    }
    return mapRegionLabel(rVal);
  });

  const rawStrain = rawAtoms.strain_pct || rawAtoms.strain || [];
  const strainPct =
    rawStrain.length === rawPos.length ? rawStrain.map((v) => Number(v) || 0) : rawPos.map(() => 0);

  const rawBonds = raw.bonds || {};
  const pairs = Array.isArray(rawBonds) ? rawBonds : rawBonds.pairs || rawBonds.indices || [];

  const octahedra = (raw.octahedra || []).map((oct) => {
    const c = oct.center_A || oct.center || [0, 0, 0];
    const verts = oct.vertices_A || oct.vertices || [];
    return {
      center_A: [c[0] - center[0], c[1] - center[1], c[2] - center[2]],
      vertices_A: shiftVec3(verts, center),
      species: oct.b_symbol || oct.species || "Pb",
    };
  });

  const rawBlocks = raw.macro_blocks || raw.blocks || null;
  const macroBlocks = rawBlocks
    ? {
        active_centers_A: shiftVec3(rawBlocks.active_centers_A || rawBlocks.active_centers || [], center),
        void_centers_A: shiftVec3(rawBlocks.void_centers_A || rawBlocks.void_centers || [], center),
        block_extents_A:
          Array.isArray(rawBlocks.block_extents_A) && rawBlocks.block_extents_A.length === 3
            ? rawBlocks.block_extents_A
            : null,
        block_size_A:
          rawBlocks.block_size_A ||
          (Array.isArray(rawBlocks.block_extents_A)
            ? (rawBlocks.block_extents_A[0] + rawBlocks.block_extents_A[1] + rawBlocks.block_extents_A[2]) / 3
            : 12.0),
        void_saving_pct:
          rawBlocks.vram_saving_pct ?? rawBlocks.void_saving_pct ?? (rawBlocks.void_fraction ? rawBlocks.void_fraction * 100 : 0),
      }
    : null;

  // Normalize continuum_voxels from either core_centers_A + interface_centers_A (backend) OR centers_A (offline)
  const rawVox = raw.continuum_voxels || null;
  let continuumVoxels = null;
  if (rawVox && typeof rawVox === "object") {
    if (Array.isArray(rawVox.core_centers_A) || Array.isArray(rawVox.interface_centers_A)) {
      const coreC = shiftVec3(rawVox.core_centers_A || [], center);
      const ifaceC = shiftVec3(rawVox.interface_centers_A || [], center);
      const coreS = rawVox.core_strain_pct || coreC.map(() => 0);
      const ifaceS = rawVox.interface_strain_pct || ifaceC.map(() => 0);
      continuumVoxels = {
        centers_A: [...coreC, ...ifaceC],
        chi: [...coreC.map(() => 0.96), ...ifaceC.map(() => 0.56)],
        strain_pct: [...coreS, ...ifaceS],
        voxel_size_A: Number(rawVox.voxel_size_A) || 7.0,
      };
    } else if (Array.isArray(rawVox.centers_A)) {
      continuumVoxels = {
        centers_A: shiftVec3(rawVox.centers_A, center),
        chi: rawVox.chi || rawVox.centers_A.map(() => 0.8),
        strain_pct: rawVox.strain_pct || rawVox.centers_A.map(() => 0),
        voxel_size_A: Number(rawVox.voxel_size_A) || 9.0,
      };
    }
  }

  // For continuum scenes that carry voxel meshes, hide duplicate atom spheres so cubes render cleanly
  const isContinuum = raw.system_kind === "continuum_kane8" || raw.lattice === "continuum_3d";
  const positionsA = isContinuum && continuumVoxels ? [] : shiftVec3(rawPos, center);

  const boxA =
    computeBoxFromCellVectors(raw.cell_vectors_A) ||
    (Array.isArray(raw.box_A) && raw.box_A.length === 3 ? raw.box_A : [40, 40, 40]);

  const pc = raw.physics_card || raw.telemetry || {};
  const verifiedBench = pc.verified_benchmark;
  const isLiveScene = String(raw.source || "").startsWith("live");
  const verifiedText =
    typeof verifiedBench === "string"
      ? verifiedBench
      : verifiedBench && typeof verifiedBench === "object"
      ? [
          verifiedBench.core_diameter_nm !== undefined
            ? `Archived ref D=${verifiedBench.core_diameter_nm} nm, neck=${verifiedBench.neck_diameter_nm} nm`
            : null,
          verifiedBench.gap_eV !== undefined ? `Eg=${Number(verifiedBench.gap_eV).toFixed(4)} eV` : null,
          verifiedBench.miniband_gap_eV !== undefined ? `Miniband Eg=${Number(verifiedBench.miniband_gap_eV).toFixed(4)} eV` : null,
          verifiedBench.vram_saving_pct !== undefined ? `${verifiedBench.vram_saving_pct}% VRAM saved` : null,
          verifiedBench.peak_vram_gib !== undefined ? `${verifiedBench.peak_vram_gib} GiB` : null,
        ]
          .filter(Boolean)
          .join(" | ") || preset.verifiedMetric
      : isLiveScene
      ? "No archived benchmark for this material"
      : pc.verified_summary || preset.verifiedMetric;

  const isUpload =
    raw.source === "live_upload" ||
    raw.source === "offline_upload" ||
    raw.source === "upload" ||
    fallbackPresetId === "uploaded_structure";
  const resolvedPresetId = isUpload ? null : raw.preset_id || preset.id;
  const estDiamNm =
    raw.bounding_radius_A !== undefined && Number(raw.bounding_radius_A) > 0
      ? Number(((2 * Number(raw.bounding_radius_A)) / 10).toFixed(3))
      : Number((Math.min(boxA[0], boxA[1], boxA[2]) / 10).toFixed(3));

  return {
    source: raw.source || "live_backend",
    preset_id: resolvedPresetId,
    estimated_diameter_nm: estDiamNm,
    title: raw.title || raw.name || preset.title,
    subtitle: raw.subtitle || `${raw.material || preset.material} | ${pc.basis || preset.basis}`,
    material: raw.material || preset.material,
    lattice: raw.lattice || preset.lattice,
    basis: pc.basis || raw.basis || preset.basis,
    default_render_mode:
      raw.default_render_mode ||
      (isContinuum
        ? "strain"
        : octahedra.length > 0
        ? "octahedra"
        : preset.defaultRenderMode),
    render_image: resolveRenderPath(raw.render_image || preset.renderImage),
    render_caption: raw.render_caption || preset.renderCaption,
    box_A: boxA,
    atoms: {
      positions_A: positionsA,
      species: isContinuum && continuumVoxels ? [] : species,
      region_ids: isContinuum && continuumVoxels ? [] : regionIds,
      strain_pct: isContinuum && continuumVoxels ? [] : strainPct,
    },
    bonds: { pairs: isContinuum && continuumVoxels ? [] : pairs },
    octahedra,
    macro_blocks: macroBlocks,
    continuum_voxels: continuumVoxels,
    telemetry: {
      active_atoms: rawAtoms.count_active_exact ?? pc.active_atoms ?? rawPos.length,
      box_equivalent_atoms: rawAtoms.count_box_equivalent ?? pc.box_equivalent_atoms ?? rawPos.length,
      rendered_atoms:
        rawAtoms.count_rendered ?? pc.rendered_atoms ?? (positionsA.length || continuumVoxels?.centers_A?.length || 0),
      atom_unit_label: isContinuum ? "continuum voxels" : "active atoms",
      n_occ_stoichiometric: pc.stoichiometric_n_occ ?? pc.n_occ_stoichiometric ?? Math.round(rawPos.length * 4),
      hilbert_dim: pc.hilbert_dim_active ?? pc.hilbert_dim_box ?? pc.hilbert_dim ?? rawPos.length * 10,
      csr_c128_gib: pc.csr_c128_gib ?? 0,
      kane3d_two_vec_gib: pc.kane3d_2vec_gib ?? pc.kane3d_two_vec_gib ?? 0,
      void_saving_pct: pc.vram_saving_pct ?? pc.void_saving_pct ?? macroBlocks?.void_saving_pct ?? 0,
      saving_label: isContinuum ? "MF-FFT VRAM saving" : "B=4 void VRAM saving",
      recommended_solver: pc.recommended_solver || preset.solver,
      verified_summary: verifiedText,
    },
  };
}

function normalizePeerRows(serverRows) {
  if (!Array.isArray(serverRows) || !serverRows.length) return FALLBACK_CATALOG.peer_comparison;
  return serverRows.map((row) => {
    const local = FALLBACK_CATALOG.peer_comparison.find(
      (p) => p.name.toLowerCase().split(" ")[0] === String(row.name || "").toLowerCase().split(" ")[0]
    );
    return {
      name: row.name || local?.name || "Tool",
      category: row.category || local?.category || (row.is_kane3d ? "Unified Continuum + GPU TB" : "Tight-Binding / k.p"),
      license: row.license || local?.license || "Open",
      citation: row.doi || row.citation || local?.citation || "",
      core_idea: row.core_methodology || row.core_idea || local?.core_idea || "",
      scale_hardware:
        row.max_verified_scale && row.target_hardware
          ? `${row.max_verified_scale} (${row.target_hardware})`
          : row.scale_hardware || local?.scale_hardware || "",
      benefits: row.benefits || local?.benefits || "",
      shortcomings: row.shortcomings || local?.shortcomings || "",
    };
  });
}

async function fetchJsonWithTimeout(url, options = {}, timeoutMs = 6000) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(url, { ...options, signal: controller.signal });
    if (!res.ok) {
      const detail = await res.json().catch(() => null);
      throw new Error(detail?.error || `HTTP ${res.status}`);
    }
    return await res.json();
  } finally {
    clearTimeout(timer);
  }
}

export async function fetchCatalog() {
  try {
    const data = await fetchJsonWithTimeout("/api/catalog", { method: "GET" }, 3000);
    if (data && Array.isArray(data.presets) && data.presets.length > 0) {
      const mergedPresets = data.presets.map((sp) => {
        const local = PRESETS.find((p) => p.id === sp.id);
        return {
          ...(local || {}),
          ...sp,
          name: sp.title || sp.name || local?.name || sp.id,
          title: sp.title || sp.name || local?.title || sp.id,
          renderImage: resolveRenderPath(sp.render_image || sp.renderImage || local?.renderImage),
          defaults: { ...(sp.defaults || sp.params || local?.defaults || {}) },
          controls: Array.isArray(sp.controls) && sp.controls.length ? sp.controls : local?.controls || [],
        };
      });
      return {
        live: true,
        catalog: {
          ...FALLBACK_CATALOG,
          version: data.version || FALLBACK_CATALOG.version,
          presets: mergedPresets,
          materials: data.materials || FALLBACK_CATALOG.materials,
          benchmarks: FALLBACK_CATALOG.benchmarks,
          peer_comparison: normalizePeerRows(data.peer_comparison),
          methodology_tracks: FALLBACK_CATALOG.methodology_tracks,
        },
      };
    }
  } catch {
    // Graceful offline fallback
  }
  return { live: false, catalog: FALLBACK_CATALOG };
}

/** Resolve a compute-device request via GET /api/hardware; null when offline or rejected. */
export async function fetchHardware(device) {
  const query = device ? `?device=${encodeURIComponent(device)}` : "";
  try {
    return await fetchJsonWithTimeout(`/api/hardware${query}`, { method: "GET" }, 3000);
  } catch {
    return null;
  }
}

export async function fetchParametricScene(presetId, params = {}) {
  try {
    const data = await fetchJsonWithTimeout(
      "/api/scene/parametric",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ preset_id: presetId, params }),
      },
      10000
    );
    return {
      live: true,
      scene: normalizeScenePayload({ ...data, source: "live_backend" }, presetId),
    };
  } catch (error) {
    return {
      live: false,
      scene: { ...generateProceduralScene(presetId, params), sceneError: error.message },
    };
  }
}

export async function uploadStructureFile(filename, content) {
  try {
    const data = await fetchJsonWithTimeout(
      "/api/scene/upload",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ filename, content }),
      },
      12000
    );
    return {
      live: true,
      scene: normalizeScenePayload({ ...data, source: "live_upload" }, "uploaded_structure"),
    };
  } catch {
    return {
      live: false,
      scene: parseUploadedStructureOffline(filename, content),
    };
  }
}

export async function runFastAudit({ presetId, material, diameterNm, params = {} }) {
  try {
    const payload = {
      material,
      diameter_nm: diameterNm,
      params: presetId ? params : {},
    };
    if (presetId) {
      payload.preset_id = presetId;
    }
    const data = await fetchJsonWithTimeout(
      "/api/simulate/preview",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      },
      15000
    );
    return { live: true, audit: { ...data, source: "live_backend" } };
  } catch {
    // Offline: the physics audit needs the Python backend. Report that instead of inventing numbers.
    return {
      live: false,
      audit: {
        source: "offline_fallback",
        preset_id: presetId || null,
        material: String(material || ""),
        bulk_verifications: [],
        brus_exciton: null,
        ellipticity_audit: null,
        verified_benchmark: null,
        notes: "Backend offline. Run `kane3d studio` to compute the live material-card and Brus audit.",
      },
    };
  }
}
