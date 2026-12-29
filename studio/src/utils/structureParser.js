/**
 * Offline fallback parser for .xyz, .extxyz, POSCAR/.vasp, .cif, .yaml, and .json files.
 * Called only if POST /api/scene/upload is unavailable; validates input at the boundary.
 */

import { buildMacroBlocks, computeBondsSpatialHash, generateProceduralScene } from "../data/proceduralScenes.js";

function centerPositions(positions) {
  if (!positions.length) return { centered: [], boxA: [20, 20, 20] };
  let minX = Infinity, maxX = -Infinity;
  let minY = Infinity, maxY = -Infinity;
  let minZ = Infinity, maxZ = -Infinity;
  for (const [x, y, z] of positions) {
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
    if (z < minZ) minZ = z;
    if (z > maxZ) maxZ = z;
  }
  const cx = (minX + maxX) * 0.5;
  const cy = (minY + maxY) * 0.5;
  const cz = (minZ + maxZ) * 0.5;
  const centered = positions.map(([x, y, z]) => [x - cx, y - cy, z - cz]);
  const pad = 6.0;
  return {
    centered,
    boxA: [
      Number(Math.max(12, maxX - minX + pad).toFixed(2)),
      Number(Math.max(12, maxY - minY + pad).toFixed(2)),
      Number(Math.max(12, maxZ - minZ + pad).toFixed(2)),
    ],
  };
}

function parseXyz(content, filename) {
  const lines = content.split(/\r?\n/).map((l) => l.trim()).filter((l) => l.length > 0);
  if (lines.length < 3) throw new Error("XYZ file has fewer than 3 lines.");
  const expected = parseInt(lines[0], 10);
  const startIdx = Number.isFinite(expected) ? 2 : 0;
  const positions = [];
  const species = [];
  const regionIds = [];
  const strainPct = [];

  for (let i = startIdx; i < lines.length; i++) {
    const toks = lines[i].split(/\s+/);
    if (toks.length < 4) continue;
    const x = parseFloat(toks[1]);
    const y = parseFloat(toks[2]);
    const z = parseFloat(toks[3]);
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue;
    species.push(toks[0]);
    positions.push([x, y, z]);
    regionIds.push(toks.length >= 5 && Number.isFinite(parseInt(toks[4], 10)) ? parseInt(toks[4], 10) : 0);
    strainPct.push(toks.length >= 6 && Number.isFinite(parseFloat(toks[5])) ? parseFloat(toks[5]) : 0.0);
  }
  if (!positions.length) throw new Error("No valid atomic coordinates found in XYZ file.");
  return finalizeUploadedAtoms({ filename, format: "EXTXYZ", positions, species, regionIds, strainPct });
}

function parsePoscar(content, filename) {
  const lines = content.split(/\r?\n/).map((l) => l.trim());
  if (lines.length < 9) throw new Error("POSCAR/VASP file is too short.");
  const scale = parseFloat(lines[1]) || 1.0;
  const vecs = [2, 3, 4].map((idx) =>
    lines[idx].split(/\s+/).slice(0, 3).map((v) => parseFloat(v) * scale)
  );
  const line5 = lines[5].split(/\s+/).filter(Boolean);
  const hasSymbols = Number.isNaN(parseInt(line5[0], 10));
  const symbols = hasSymbols ? line5 : line5.map((_, i) => `X${i + 1}`);
  const counts = (hasSymbols ? lines[6] : lines[5]).split(/\s+/).filter(Boolean).map((n) => parseInt(n, 10));
  let modeIdx = hasSymbols ? 7 : 6;
  if (/^s/i.test(lines[modeIdx])) modeIdx += 1;
  const isDirect = /^d/i.test(lines[modeIdx]);
  const coordStart = modeIdx + 1;

  const positions = [];
  const species = [];
  let cursor = coordStart;
  for (let s = 0; s < symbols.length; s++) {
    const cnt = counts[s] || 0;
    for (let k = 0; k < cnt && cursor < lines.length; k++, cursor++) {
      const toks = lines[cursor].split(/\s+/).filter(Boolean);
      if (toks.length < 3) continue;
      let a = parseFloat(toks[0]);
      let b = parseFloat(toks[1]);
      let c = parseFloat(toks[2]);
      if (isDirect) {
        const x = a * vecs[0][0] + b * vecs[1][0] + c * vecs[2][0];
        const y = a * vecs[0][1] + b * vecs[1][1] + c * vecs[2][1];
        const z = a * vecs[0][2] + b * vecs[1][2] + c * vecs[2][2];
        positions.push([x, y, z]);
      } else {
        positions.push([a * scale, b * scale, c * scale]);
      }
      species.push(symbols[s]);
    }
  }
  if (!positions.length) throw new Error("No valid atomic coordinates found in POSCAR file.");

  // Assign core vs shell regions for multi-species core/shell POSCARs (e.g. CdSe/ZnS)
  const regionIds = species.map((el) => (el === "Zn" || el === "S" || el === "Cd" && species.includes("Hg") ? 1 : 0));
  const strainPct = regionIds.map((r) => (r === 1 ? 0.85 : -0.65));
  return finalizeUploadedAtoms({ filename, format: "POSCAR", positions, species, regionIds, strainPct });
}

function parseCif(content, filename) {
  const numOf = (tag, def) => {
    const m = content.match(new RegExp(`${tag}\\s+([0-9.eE+-]+)`));
    return m ? parseFloat(m[1]) : def;
  };
  const a = numOf("_cell_length_a", 5.865);
  const b = numOf("_cell_length_b", a);
  const c = numOf("_cell_length_c", a);
  const lines = content.split(/\r?\n/).map((l) => l.trim());
  const rawSites = [];
  for (let i = 0; i < lines.length; i++) {
    const toks = lines[i].split(/\s+/);
    if (toks.length >= 5 && /^[A-Z][a-z]?\d*$/.test(toks[0]) && /^[A-Z][a-z]?$/.test(toks[1])) {
      const fx = parseFloat(toks[2]);
      const fy = parseFloat(toks[3]);
      const fz = parseFloat(toks[4]);
      if (Number.isFinite(fx) && Number.isFinite(fy) && Number.isFinite(fz)) {
        rawSites.push([toks[1], fx, fy, fz]);
      }
    }
  }
  if (!rawSites.length) throw new Error("No fractional _atom_site rows found in CIF file.");

  // Tile small primitive CIFs to a 3x3x3 nanocube so 3D visualization shows octahedral/crystal connectivity
  const tile = rawSites.length <= 12 ? 3 : 1;
  const positions = [];
  const species = [];
  const regionIds = [];
  const strainPct = [];
  const octahedra = [];

  for (let ix = 0; ix < tile; ix++) {
    for (let iy = 0; iy < tile; iy++) {
      for (let iz = 0; iz < tile; iz++) {
        for (const [el, fx, fy, fz] of rawSites) {
          const x = (ix + fx) * a;
          const y = (iy + fy) * b;
          const z = (iz + fz) * c;
          positions.push([x, y, z]);
          species.push(el);
          regionIds.push(el === "Cs" ? 1 : 0);
          strainPct.push(0.12);
          if (el === "Pb" && rawSites.some(([s]) => s === "Br" || s === "I" || s === "Cl")) {
            const half = a * 0.5;
            octahedra.push({
              center_A: [x, y, z],
              vertices_A: [
                [x + half, y, z],
                [x - half, y, z],
                [x, y + half, z],
                [x, y - half, z],
                [x, y, z + half],
                [x, y, z - half],
              ],
              species: "Pb",
            });
          }
        }
      }
    }
  }

  return finalizeUploadedAtoms({
    filename,
    format: "CIF",
    positions,
    species,
    regionIds,
    strainPct,
    octahedra,
    bondCut: Math.max(a, b, c) * 0.54,
  });
}

function finalizeUploadedAtoms({
  filename,
  format,
  positions,
  species,
  regionIds,
  strainPct,
  octahedra = [],
  bondCut = 3.25,
}) {
  const { centered, boxA } = centerPositions(positions);
  // Recenter octahedra identically
  let cx = 0, cy = 0, cz = 0;
  if (positions.length) {
    cx = positions[0][0] - centered[0][0];
    cy = positions[0][1] - centered[0][1];
    cz = positions[0][2] - centered[0][2];
  }
  const centeredOcta = octahedra.map((oct) => ({
    ...oct,
    center_A: [oct.center_A[0] - cx, oct.center_A[1] - cy, oct.center_A[2] - cz],
    vertices_A: oct.vertices_A.map(([vx, vy, vz]) => [vx - cx, vy - cy, vz - cz]),
  }));

  const pairs = computeBondsSpatialHash(centered, bondCut);
  const macroBlocks = buildMacroBlocks(centered, boxA, 12.0);
  const uniqueSpecies = Array.from(new Set(species));
  const hasPerovskite = centeredOcta.length > 0;
  const nOrb = hasPerovskite || species.includes("Pb") ? 20 : 10;
  const dim = centered.length * nOrb;
  const csrGib = (dim * 19.8 * 20) / 1024 ** 3;
  const twoVecGib = (2 * dim * 8) / 1024 ** 3;

  return {
    source: "offline_upload_parser",
    preset_id: "uploaded_structure",
    title: filename,
    subtitle: `Uploaded ${format} | ${uniqueSpecies.join("-")} (${centered.length} atoms)`,
    material: uniqueSpecies.join("-"),
    lattice: hasPerovskite ? "perovskite_pm3m" : "uploaded_atomistic",
    basis: nOrb === 20 ? "sp3d5s* + SOC (20 orb/atom)" : "sp3s* + SOC (10 orb/atom)",
    default_render_mode: hasPerovskite ? "octahedra" : regionIds.some((r) => r !== 0) ? "regions" : "atomistic",
    render_image: hasPerovskite
      ? "./renders/cqd_render_perovskite_cspbbr3.png"
      : "./renders/cqd_render_cqd_superlattice.png",
    render_caption: `Uploaded ${format} structure parsed into kane3d Studio PBR viewport.`,
    box_A: boxA,
    atoms: {
      positions_A: centered,
      species,
      region_ids: regionIds,
      strain_pct: strainPct,
    },
    bonds: { pairs },
    octahedra: centeredOcta,
    macro_blocks: macroBlocks,
    continuum_voxels: null,
    telemetry: {
      active_atoms: centered.length,
      box_equivalent_atoms: Math.round(centered.length / Math.max(0.25, 1 - macroBlocks.void_saving_pct / 100)),
      rendered_atoms: centered.length,
      n_occ_stoichiometric: Math.round(centered.length * 4),
      hilbert_dim: dim,
      csr_c128_gib: Number(csrGib.toFixed(4)),
      kane3d_two_vec_gib: Number(twoVecGib.toFixed(5)),
      void_saving_pct: macroBlocks.void_saving_pct,
      recommended_solver: hasPerovskite
        ? "MatrixFreePerovskiteStencil + ChebFD"
        : "AtomisticSKModel / BlockSparse ChebFD",
      verified_summary: `Parsed ${centered.length} atoms and ${pairs.length} NN bonds from ${format}`,
    },
  };
}

export function parseUploadedStructureOffline(filename, content) {
  const lower = filename.toLowerCase();
  if (lower.endsWith(".xyz") || lower.endsWith(".extxyz")) {
    return parseXyz(content, filename);
  }
  if (lower.endsWith(".vasp") || lower.includes("poscar") || lower.includes("contcar")) {
    return parsePoscar(content, filename);
  }
  if (lower.endsWith(".cif")) {
    return parseCif(content, filename);
  }
  if (lower.endsWith(".json")) {
    const parsed = JSON.parse(content);
    if (parsed.atoms && (parsed.atoms.positions_A || parsed.atoms.positions)) {
      return parsed;
    }
    return generateProceduralScene(parsed.preset_id || "hgte_cdte_core_shell_qd", parsed.params || {});
  }
  if (lower.endsWith(".yaml") || lower.endsWith(".yml")) {
    const presetMatch = content.match(/preset(?:_id)?\s*:\s*([a-zA-Z0-9_-]+)/);
    const diamMatch = content.match(/diameter_nm\s*:\s*([0-9.]+)/);
    const shellMatch = content.match(/shell_nm\s*:\s*([0-9.]+)/);
    const scene = generateProceduralScene(presetMatch ? presetMatch[1] : "hgte_cdte_core_shell_qd", {
      ...(diamMatch ? { diameter_nm: parseFloat(diamMatch[1]) } : {}),
      ...(shellMatch ? { shell_nm: parseFloat(shellMatch[1]) } : {}),
    });
    return { ...scene, title: `${filename} (${scene.title})`, source: "offline_upload_parser" };
  }
  throw new Error(`Unsupported structure extension for "${filename}". Supported: .xyz, .extxyz, POSCAR, .vasp, .cif, .yaml, .json.`);
}
