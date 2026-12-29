/**
 * Deterministic crystallographic 3D scene generator for offline fallback and instant previews.
 * Aligned 1:1 with the 10 preset IDs in src/kane3d/web/structure_scene.py.
 */

import { PRESETS } from "./fallbackCatalog.js";

const ZB_CATIONS = [
  [0.0, 0.0, 0.0],
  [0.0, 0.5, 0.5],
  [0.5, 0.0, 0.5],
  [0.5, 0.5, 0.0],
];

const ZB_ANIONS = [
  [0.25, 0.25, 0.25],
  [0.25, 0.75, 0.75],
  [0.75, 0.25, 0.75],
  [0.75, 0.75, 0.25],
];

const RS_CATIONS = [
  [0.0, 0.0, 0.0],
  [0.0, 0.5, 0.5],
  [0.5, 0.0, 0.5],
  [0.5, 0.5, 0.0],
];

const RS_ANIONS = [
  [0.5, 0.0, 0.0],
  [0.0, 0.5, 0.0],
  [0.0, 0.0, 0.5],
  [0.5, 0.5, 0.5],
];

export function computeBondsSpatialHash(positions, maxBondA, minBondA = 1.2, maxBonds = 18000) {
  const n = positions.length;
  if (n < 2 || maxBondA <= 0) return [];
  const cell = Math.max(maxBondA, 1.5);
  const inv = 1 / cell;
  const grid = new Map();

  for (let i = 0; i < n; i++) {
    const [x, y, z] = positions[i];
    const key = `${Math.floor(x * inv)},${Math.floor(y * inv)},${Math.floor(z * inv)}`;
    let bucket = grid.get(key);
    if (!bucket) {
      bucket = [];
      grid.set(key, bucket);
    }
    bucket.push(i);
  }

  const max2 = maxBondA * maxBondA;
  const min2 = minBondA * minBondA;
  const pairs = [];

  for (let i = 0; i < n; i++) {
    if (pairs.length >= maxBonds) break;
    const [xi, yi, zi] = positions[i];
    const gx = Math.floor(xi * inv);
    const gy = Math.floor(yi * inv);
    const gz = Math.floor(zi * inv);

    for (let dx = -1; dx <= 1; dx++) {
      for (let dy = -1; dy <= 1; dy++) {
        for (let dz = -1; dz <= 1; dz++) {
          const bucket = grid.get(`${gx + dx},${gy + dy},${gz + dz}`);
          if (!bucket) continue;
          for (let b = 0; b < bucket.length; b++) {
            const j = bucket[b];
            if (j <= i) continue;
            const [xj, yj, zj] = positions[j];
            const d2 = (xi - xj) ** 2 + (yi - yj) ** 2 + (zi - zj) ** 2;
            if (d2 >= min2 && d2 <= max2) {
              pairs.push([i, j]);
              if (pairs.length >= maxBonds) break;
            }
          }
        }
      }
    }
  }
  return pairs;
}

export function buildMacroBlocks(positions, boxA, blockSizeA = 12.92) {
  const [lx, ly, lz] = boxA;
  const nx = Math.max(2, Math.min(8, Math.round(lx / blockSizeA)));
  const ny = Math.max(2, Math.min(8, Math.round(ly / blockSizeA)));
  const nz = Math.max(2, Math.min(8, Math.round(lz / blockSizeA)));
  const sx = lx / nx;
  const sy = ly / ny;
  const sz = lz / nz;
  const occupied = new Set();

  for (let i = 0; i < positions.length; i++) {
    const [x, y, z] = positions[i];
    const ix = Math.min(nx - 1, Math.max(0, Math.floor((x + lx * 0.5) / sx)));
    const iy = Math.min(ny - 1, Math.max(0, Math.floor((y + ly * 0.5) / sy)));
    const iz = Math.min(nz - 1, Math.max(0, Math.floor((z + lz * 0.5) / sz)));
    occupied.add(`${ix},${iy},${iz}`);
  }

  const activeCenters = [];
  const voidCenters = [];
  for (let ix = 0; ix < nx; ix++) {
    for (let iy = 0; iy < ny; iy++) {
      for (let iz = 0; iz < nz; iz++) {
        const cx = (ix + 0.5) * sx - lx * 0.5;
        const cy = (iy + 0.5) * sy - ly * 0.5;
        const cz = (iz + 0.5) * sz - lz * 0.5;
        if (occupied.has(`${ix},${iy},${iz}`)) {
          activeCenters.push([cx, cy, cz]);
        } else {
          voidCenters.push([cx, cy, cz]);
        }
      }
    }
  }

  const total = nx * ny * nz;
  const voidSavingPct = total > 0 ? Number(((voidCenters.length / total) * 100).toFixed(2)) : 0;
  return {
    active_centers_A: activeCenters,
    void_centers_A: voidCenters,
    block_extents_A: [Number(sx.toFixed(2)), Number(sy.toFixed(2)), Number(sz.toFixed(2))],
    block_size_A: Number(((sx + sy + sz) / 3).toFixed(2)),
    void_saving_pct: voidSavingPct,
  };
}

function estimateMemoryTelemetry(boxEquivAtoms, nOrbPerAtom, voidSavingPct) {
  const dim = boxEquivAtoms * nOrbPerAtom;
  const nnzPerRow = nOrbPerAtom === 20 ? 39.2 : 19.8;
  const idxBytes = dim * nnzPerRow >= 2 ** 31 ? 8 : 4;
  const csrBytes = dim * nnzPerRow * (16 + idxBytes) + (dim + 1) * idxBytes;
  const csrGib = csrBytes / 1024 ** 3;
  const denseTwoVecGib = (2 * dim * 8) / 1024 ** 3;
  const effectiveFactor = Math.max(0.25, 1 - voidSavingPct / 100);
  const kane3dTwoVecGib = denseTwoVecGib * effectiveFactor;
  return {
    hilbert_dim: dim,
    csr_c128_gib: Number(csrGib.toFixed(csrGib >= 10 ? 1 : 4)),
    kane3d_two_vec_gib: Number(kane3dTwoVecGib.toFixed(kane3dTwoVecGib >= 1 ? 3 : 5)),
  };
}

function buildSphericalCoreShell({
  a0,
  coreCation,
  coreAnion,
  shellCation,
  shellAnion,
  diameterNm,
  shellNm,
  strainPctMax,
  isRocksalt = false,
}) {
  const rCore = (diameterNm * 10) / 2;
  const rOuter = rCore + shellNm * 10;
  const nHalf = Math.ceil(rOuter / a0) + 1;
  const cations = isRocksalt ? RS_CATIONS : ZB_CATIONS;
  const anions = isRocksalt ? RS_ANIONS : ZB_ANIONS;

  const positions = [];
  const species = [];
  const regionIds = [];
  const strainPct = [];

  for (let ix = -nHalf; ix <= nHalf; ix++) {
    for (let iy = -nHalf; iy <= nHalf; iy++) {
      for (let iz = -nHalf; iz <= nHalf; iz++) {
        for (const [elCore, elShell, basis] of [
          [coreCation, shellCation, cations],
          [coreAnion, shellAnion, anions],
        ]) {
          for (const [fx, fy, fz] of basis) {
            const x = (ix + fx - 0.125) * a0;
            const y = (iy + fy - 0.125) * a0;
            const z = (iz + fz - 0.125) * a0;
            const r = Math.hypot(x, y, z);
            if (r <= rOuter) {
              const inCore = r <= rCore;
              const isSurf = r > rOuter - a0 * 0.44;
              positions.push([x, y, z]);
              species.push(inCore ? elCore : elShell);
              regionIds.push(isSurf ? 2 : inCore ? 0 : 1);
              const eps =
                shellNm <= 0.01
                  ? 0.0
                  : inCore
                  ? -strainPctMax * 0.72
                  : strainPctMax * Math.pow(rCore / Math.max(r, rCore), 3);
              strainPct.push(Number(eps.toFixed(3)));
            }
          }
        }
      }
    }
  }

  const boxEdge = Number((rOuter * 2 + a0 * 2.2).toFixed(2));
  const bondCut = isRocksalt ? a0 * 0.56 : a0 * 0.47;
  const pairs = computeBondsSpatialHash(positions, bondCut);
  const macroBlocks = buildMacroBlocks(positions, [boxEdge, boxEdge, boxEdge], a0 * 2.0);
  const nAnions = species.filter((s) => s === coreAnion || s === shellAnion).length;
  return {
    positions,
    species,
    regionIds,
    strainPct,
    pairs,
    boxA: [boxEdge, boxEdge, boxEdge],
    macroBlocks,
    nOcc: nAnions * 8,
  };
}

function buildPerovskiteNanocube({ nUc = 4, halide = "Br", nCopies = 1 }) {
  const a0 = halide === "I" ? 6.24 : halide === "Cl" ? 5.605 : 5.865;
  const positions = [];
  const species = [];
  const regionIds = [];
  const strainPct = [];
  const octahedra = [];
  const brMap = new Map();

  const stride = (nUc + 2) * a0;
  const totalSpan = ((nCopies - 1) * stride + nUc * a0) * 0.5;

  function addHalide(key, x, y, z, isSurf) {
    if (brMap.has(key)) return;
    brMap.set(key, positions.length);
    positions.push([x, y, z]);
    species.push(halide);
    regionIds.push(isSurf ? 2 : 0);
    strainPct.push(isSurf ? 0.28 : -0.08);
  }

  for (let cx = 0; cx < nCopies; cx++) {
    for (let cy = 0; cy < nCopies; cy++) {
      for (let cz = 0; cz < nCopies; cz++) {
        const ox = cx * stride - totalSpan;
        const oy = cy * stride - totalSpan;
        const oz = cz * stride - totalSpan;
        for (let ix = 0; ix < nUc; ix++) {
          for (let iy = 0; iy < nUc; iy++) {
            for (let iz = 0; iz < nUc; iz++) {
              const px = ox + (ix + 0.5) * a0;
              const py = oy + (iy + 0.5) * a0;
              const pz = oz + (iz + 0.5) * a0;
              const isEdge =
                ix === 0 || iy === 0 || iz === 0 || ix === nUc - 1 || iy === nUc - 1 || iz === nUc - 1;
              positions.push([px, py, pz]);
              species.push("Pb");
              regionIds.push(isEdge ? 1 : 0);
              strainPct.push(isEdge ? 0.22 : -0.1);

              const half = a0 * 0.5;
              octahedra.push({
                center_A: [px, py, pz],
                vertices_A: [
                  [px + half, py, pz],
                  [px - half, py, pz],
                  [px, py + half, pz],
                  [px, py - half, pz],
                  [px, py, pz + half],
                  [px, py, pz - half],
                ],
                species: "Pb",
              });

              const tag = `${cx}_${cy}_${cz}`;
              addHalide(`${tag}_${2 * ix + 2}_${2 * iy + 1}_${2 * iz + 1}`, px + half, py, pz, ix === nUc - 1);
              addHalide(`${tag}_${2 * ix}_${2 * iy + 1}_${2 * iz + 1}`, px - half, py, pz, ix === 0);
              addHalide(`${tag}_${2 * ix + 1}_${2 * iy + 2}_${2 * iz + 1}`, px, py + half, pz, iy === nUc - 1);
              addHalide(`${tag}_${2 * ix + 1}_${2 * iy}_${2 * iz + 1}`, px, py - half, pz, iy === 0);
              addHalide(`${tag}_${2 * ix + 1}_${2 * iy + 1}_${2 * iz + 2}`, px, py, pz + half, iz === nUc - 1);
              addHalide(`${tag}_${2 * ix + 1}_${2 * iy + 1}_${2 * iz}`, px, py, pz - half, iz === 0);
            }
          }
        }
        for (let ix = 1; ix < nUc; ix++) {
          for (let iy = 1; iy < nUc; iy++) {
            for (let iz = 1; iz < nUc; iz++) {
              positions.push([ox + ix * a0, oy + iy * a0, oz + iz * a0]);
              species.push("Cs");
              regionIds.push(1);
              strainPct.push(0.0);
            }
          }
        }
      }
    }
  }

  const pairs = computeBondsSpatialHash(positions, a0 * 0.54, 2.0);
  const boxEdge = Number((totalSpan * 2 + a0 * 2.2).toFixed(2));
  const macroBlocks = buildMacroBlocks(positions, [boxEdge, boxEdge, boxEdge], a0 * 2.0);
  return {
    positions,
    species,
    regionIds,
    strainPct,
    pairs,
    octahedra,
    boxA: [boxEdge, boxEdge, boxEdge],
    macroBlocks,
    nOcc: 2 * (nUc ** 3 * nCopies ** 3) + 8 * brMap.size,
  };
}

function buildNeckedQdsl3D({ diameterNm = 2.6, neckNm = 1.2 }) {
  const a0 = 6.462;
  const rDot = (diameterNm * 10) / 2;
  const rNeck = (neckNm * 10) / 2;
  const period = rDot * 2.38;
  const centers = [];
  for (const sx of [-0.5, 0.5]) {
    for (const sy of [-0.5, 0.5]) {
      for (const sz of [-0.5, 0.5]) {
        centers.push([sx * period, sy * period, sz * period]);
      }
    }
  }
  const boxEdge = period * 2.05;
  const nHalf = Math.ceil((boxEdge * 0.5) / a0);
  const positions = [];
  const species = [];
  const regionIds = [];
  const strainPct = [];

  for (let ix = -nHalf; ix <= nHalf; ix++) {
    for (let iy = -nHalf; iy <= nHalf; iy++) {
      for (let iz = -nHalf; iz <= nHalf; iz++) {
        for (const [el, basis] of [
          ["Hg", ZB_CATIONS],
          ["Te", ZB_ANIONS],
        ]) {
          for (const [fx, fy, fz] of basis) {
            const x = (ix + fx) * a0;
            const y = (iy + fy) * a0;
            const z = (iz + fz) * a0;
            if (Math.abs(x) > boxEdge * 0.5 || Math.abs(y) > boxEdge * 0.5 || Math.abs(z) > boxEdge * 0.5) continue;
            let inDot = false;
            let isSurf = false;
            for (const [cx, cy, cz] of centers) {
              const d = Math.hypot(x - cx, y - cy, z - cz);
              if (d <= rDot) {
                inDot = true;
                if (d > rDot - 2.6) isSurf = true;
                break;
              }
            }
            let inNeck = false;
            if (!inDot && rNeck > 0.5) {
              const h = period * 0.5;
              inNeck =
                (Math.abs(x) <= h && Math.hypot(Math.abs(y) - h, Math.abs(z) - h) <= rNeck) ||
                (Math.abs(y) <= h && Math.hypot(Math.abs(x) - h, Math.abs(z) - h) <= rNeck) ||
                (Math.abs(z) <= h && Math.hypot(Math.abs(x) - h, Math.abs(y) - h) <= rNeck);
            }
            if (inDot || inNeck) {
              positions.push([x, y, z]);
              species.push(el);
              regionIds.push(inNeck ? 3 : isSurf ? 2 : 0);
              strainPct.push(inNeck ? 0.45 : -0.12);
            }
          }
        }
      }
    }
  }
  const pairs = computeBondsSpatialHash(positions, a0 * 0.47);
  const macroBlocks = buildMacroBlocks(positions, [boxEdge, boxEdge, boxEdge], a0 * 2.0);
  return {
    positions,
    species,
    regionIds,
    strainPct,
    pairs,
    boxA: [Number(boxEdge.toFixed(2)), Number(boxEdge.toFixed(2)), Number(boxEdge.toFixed(2))],
    macroBlocks,
    nOcc: species.filter((s) => s === "Te").length * 8,
  };
}

function buildQdsl2D({ diameterNm = 2.0, neckNm = 0.9, honeycomb = true, bucklingNm = 0.0 }) {
  const a0 = 6.124;
  const rDot = (diameterNm * 10) / 2;
  const rNeck = (neckNm * 10) / 2;
  const bondLen = rDot * 2.42;
  const centers = [];
  const edges = [];

  if (honeycomb) {
    for (let k = 0; k < 6; k++) {
      const ang = (k * Math.PI) / 3;
      const yOff = (k % 2 === 0 ? 1 : -1) * bucklingNm * 5.0;
      centers.push([bondLen * Math.cos(ang), yOff, bondLen * Math.sin(ang)]);
    }
    for (let k = 0; k < 6; k++) edges.push([k, (k + 1) % 6]);
  } else {
    for (const sx of [-0.5, 0.5]) {
      for (const sz of [-0.5, 0.5]) {
        centers.push([sx * bondLen, 0.0, sz * bondLen]);
      }
    }
    edges.push([0, 1], [1, 3], [3, 2], [2, 0]);
  }

  const boxXZ = bondLen * (honeycomb ? 2.0 : 1.1) + rDot * 2.6;
  const boxY = rDot * 2.8 + Math.abs(bucklingNm) * 10;
  const nx = Math.ceil((boxXZ * 0.5) / a0);
  const ny = Math.ceil((boxY * 0.5) / a0);
  const positions = [];
  const species = [];
  const regionIds = [];
  const strainPct = [];

  function distToSegment(px, py, pz, a, b) {
    const abx = b[0] - a[0], aby = b[1] - a[1], abz = b[2] - a[2];
    const apx = px - a[0], apy = py - a[1], apz = pz - a[2];
    const t = Math.max(0, Math.min(1, (apx * abx + apy * aby + apz * abz) / (abx * abx + aby * aby + abz * abz)));
    return Math.hypot(px - (a[0] + t * abx), py - (a[1] + t * aby), pz - (a[2] + t * abz));
  }

  for (let ix = -nx; ix <= nx; ix++) {
    for (let iy = -ny; iy <= ny; iy++) {
      for (let iz = -nx; iz <= nx; iz++) {
        for (const [el, basis] of [
          ["Pb", RS_CATIONS],
          ["Se", RS_ANIONS],
        ]) {
          for (const [fx, fy, fz] of basis) {
            const x = (ix + fx) * a0;
            const y = (iy + fy) * a0;
            const z = (iz + fz) * a0;
            let inDot = false;
            let isSurf = false;
            for (const [cx, cy, cz] of centers) {
              const d = Math.hypot(x - cx, y - cy, z - cz);
              if (d <= rDot) {
                inDot = true;
                if (d > rDot - 2.3) isSurf = true;
                break;
              }
            }
            let inNeck = false;
            if (!inDot && rNeck > 0.4) {
              for (const [ia, ib] of edges) {
                if (distToSegment(x, y, z, centers[ia], centers[ib]) <= rNeck) {
                  inNeck = true;
                  break;
                }
              }
            }
            if (inDot || inNeck) {
              positions.push([x, y, z]);
              species.push(el);
              regionIds.push(inNeck ? 3 : isSurf ? 2 : 0);
              strainPct.push(inNeck ? 0.35 : -0.08);
            }
          }
        }
      }
    }
  }

  const pairs = computeBondsSpatialHash(positions, a0 * 0.56);
  const macroBlocks = buildMacroBlocks(positions, [boxXZ, boxY, boxXZ], a0 * 2.0);
  return {
    positions,
    species,
    regionIds,
    strainPct,
    pairs,
    boxA: [Number(boxXZ.toFixed(2)), Number(boxY.toFixed(2)), Number(boxXZ.toFixed(2))],
    macroBlocks,
    nOcc: species.filter((s) => s === "Se").length * 8,
  };
}

function buildTrapQdSupercrystal({ trapScale = 1.38 }) {
  const a0 = 6.462;
  const rHost = 10.5;
  const rTrap = rHost * trapScale;
  const pitch = rHost * 2.65;
  const centers = [];
  for (let gx = -1; gx <= 1; gx++) {
    for (let gy = -1; gy <= 1; gy++) {
      for (let gz = -1; gz <= 1; gz++) {
        const isCenter = gx === 0 && gy === 0 && gz === 0;
        const isAxis = Math.abs(gx) + Math.abs(gy) + Math.abs(gz) === 1;
        if (isCenter || isAxis) {
          centers.push({ pos: [gx * pitch, gy * pitch, gz * pitch], r: isCenter ? rTrap : rHost, isTrap: isCenter });
        }
      }
    }
  }

  const boxEdge = pitch * 2 + rHost * 2.4;
  const nHalf = Math.ceil((boxEdge * 0.5) / a0);
  const positions = [];
  const species = [];
  const regionIds = [];
  const strainPct = [];

  for (let ix = -nHalf; ix <= nHalf; ix++) {
    for (let iy = -nHalf; iy <= nHalf; iy++) {
      for (let iz = -nHalf; iz <= nHalf; iz++) {
        for (const [el, basis] of [
          ["Hg", ZB_CATIONS],
          ["Te", ZB_ANIONS],
        ]) {
          for (const [fx, fy, fz] of basis) {
            const x = (ix + fx) * a0;
            const y = (iy + fy) * a0;
            const z = (iz + fz) * a0;
            for (const c of centers) {
              const d = Math.hypot(x - c.pos[0], y - c.pos[1], z - c.pos[2]);
              if (d <= c.r) {
                positions.push([x, y, z]);
                species.push(el);
                regionIds.push(c.isTrap ? 4 : d > c.r - 2.3 ? 2 : 0);
                strainPct.push(c.isTrap ? -0.78 : 0.22);
                break;
              }
            }
          }
        }
      }
    }
  }
  const pairs = computeBondsSpatialHash(positions, a0 * 0.47);
  const macroBlocks = buildMacroBlocks(positions, [boxEdge, boxEdge, boxEdge], a0 * 2.0);
  return {
    positions,
    species,
    regionIds,
    strainPct,
    pairs,
    boxA: [Number(boxEdge.toFixed(2)), Number(boxEdge.toFixed(2)), Number(boxEdge.toFixed(2))],
    macroBlocks,
    nOcc: species.filter((s) => s === "Te").length * 8,
  };
}

function buildContinuumKane8Cage({ aNm = 14.0 }) {
  const L = aNm * 10;
  const gridN = 14;
  const step = L / gridN;
  const centers = [];
  const chi = [];
  const strainPct = [];

  for (let ix = 0; ix < gridN; ix++) {
    for (let iy = 0; iy < gridN; iy++) {
      for (let iz = 0; iz < gridN; iz++) {
        const x = (ix + 0.5) * step - L * 0.5;
        const y = (iy + 0.5) * step - L * 0.5;
        const z = (iz + 0.5) * step - L * 0.5;
        const ax = Math.abs(x) / (L * 0.5);
        const ay = Math.abs(y) / (L * 0.5);
        const az = Math.abs(z) / (L * 0.5);
        const inCore = Math.hypot(ax, ay, az) <= 0.48;
        const inArm =
          (Math.hypot(ay, az) <= 0.22 && ax <= 0.96) ||
          (Math.hypot(ax, az) <= 0.22 && ay <= 0.96) ||
          (Math.hypot(ax, ay) <= 0.22 && az <= 0.96);

        if (inCore || inArm) {
          centers.push([x, y, z]);
          chi.push(inCore ? 0.96 : 0.58);
          strainPct.push(inCore ? -0.32 : 0.24);
        }
      }
    }
  }

  return {
    continuumVoxels: {
      centers_A: centers,
      chi,
      strain_pct: strainPct,
      voxel_size_A: Number((step * 0.92).toFixed(2)),
    },
    boxA: [L, L, L],
  };
}

export function generateProceduralScene(presetId, overrides = {}) {
  const preset = PRESETS.find((p) => p.id === presetId) || PRESETS[0];
  const params = { ...(preset.defaults || {}), ...overrides };

  if (preset.id === "continuum_kane8_cage") {
    const cont = buildContinuumKane8Cage({ aNm: Number(params.a_nm) || 14.0 });
    return {
      source: "offline_procedural",
      preset_id: preset.id,
      title: preset.title,
      subtitle: `${params.material_preset || preset.material} | PW M=${params.pw_cutoff_M || 4}`,
      material: params.material_preset || preset.material,
      lattice: preset.lattice,
      basis: preset.basis,
      default_render_mode: "strain",
      render_image: preset.renderImage,
      render_caption: preset.renderCaption,
      box_A: cont.boxA,
      atoms: { positions_A: [], species: [], region_ids: [], strain_pct: [] },
      bonds: { pairs: [] },
      octahedra: [],
      macro_blocks: null,
      continuum_voxels: cont.continuumVoxels,
      telemetry: {
        active_atoms: cont.continuumVoxels.centers_A.length,
        box_equivalent_atoms: 14 ** 3,
        rendered_atoms: cont.continuumVoxels.centers_A.length,
        atom_unit_label: "voxels (M=8 PW dim 16,872)",
        n_occ_stoichiometric: 12654,
        hilbert_dim: 16872,
        csr_c128_gib: 4.242,
        kane3d_two_vec_gib: 1.5,
        void_saving_pct: 64.6,
        recommended_solver: preset.solver,
        verified_summary: preset.verifiedMetric,
      },
    };
  }

  if (preset.id === "perovskite_cspbbr3_cube" || preset.id === "perovskite_cspbbr3_sl") {
    const mat = String(params.material || "CsPbBr3");
    const halide = mat.includes("I") ? "I" : mat.includes("Cl") ? "Cl" : "Br";
    const isSl = preset.id === "perovskite_cspbbr3_sl";
    const geom = buildPerovskiteNanocube({
      nUc: Math.round(isSl ? params.cube_n_pb || 3 : params.n_uc || 4),
      halide,
      nCopies: isSl ? 2 : 1,
    });
    const boxEquiv = isSl ? 119439360 : (Math.round(params.n_uc || 4) + 2) ** 3 * 5;
    const mem = estimateMemoryTelemetry(boxEquiv, 20, geom.macroBlocks.void_saving_pct);
    return {
      source: "offline_procedural",
      preset_id: preset.id,
      title: preset.title,
      subtitle: `${mat} | ${preset.basis}`,
      material: mat,
      lattice: preset.lattice,
      basis: preset.basis,
      default_render_mode: "octahedra",
      render_image: preset.renderImage,
      render_caption: preset.renderCaption,
      box_A: geom.boxA,
      atoms: {
        positions_A: geom.positions,
        species: geom.species,
        region_ids: geom.regionIds,
        strain_pct: geom.strainPct,
      },
      bonds: { pairs: geom.pairs },
      octahedra: geom.octahedra,
      macro_blocks: geom.macroBlocks,
      continuum_voxels: null,
      telemetry: {
        active_atoms: isSl ? 45708502 : geom.positions.length,
        box_equivalent_atoms: boxEquiv,
        rendered_atoms: geom.positions.length,
        n_occ_stoichiometric: geom.nOcc,
        hilbert_dim: isSl ? 1910108160 : mem.hilbert_dim,
        csr_c128_gib: isSl ? 860.0 : mem.csr_c128_gib,
        kane3d_two_vec_gib: isSl ? 29.144 : mem.kane3d_two_vec_gib,
        void_saving_pct: geom.macroBlocks.void_saving_pct,
        recommended_solver: preset.solver,
        verified_summary: preset.verifiedMetric,
      },
    };
  }

  if (preset.id === "qdsl_3d_necked") {
    const geom = buildNeckedQdsl3D({
      diameterNm: Number(params.core_diameter_nm) || 2.6,
      neckNm: Number(params.neck_diameter_nm) || 1.2,
    });
    const boxEquiv = Math.round((geom.boxA[0] / 6.462) ** 3 * 8);
    const mem = estimateMemoryTelemetry(boxEquiv, 10, geom.macroBlocks.void_saving_pct);
    return {
      source: "offline_procedural",
      preset_id: preset.id,
      title: preset.title,
      subtitle: `${params.material || preset.material} | Neck ${(params.neck_diameter_nm ?? 1.2).toFixed(1)} nm`,
      material: params.material || preset.material,
      lattice: preset.lattice,
      basis: preset.basis,
      default_render_mode: "regions",
      render_image: preset.renderImage,
      render_caption: preset.renderCaption,
      box_A: geom.boxA,
      atoms: {
        positions_A: geom.positions,
        species: geom.species,
        region_ids: geom.regionIds,
        strain_pct: geom.strainPct,
      },
      bonds: { pairs: geom.pairs },
      octahedra: [],
      macro_blocks: geom.macroBlocks,
      continuum_voxels: null,
      telemetry: {
        active_atoms: geom.positions.length,
        box_equivalent_atoms: boxEquiv,
        rendered_atoms: geom.positions.length,
        n_occ_stoichiometric: geom.nOcc,
        hilbert_dim: mem.hilbert_dim,
        csr_c128_gib: mem.csr_c128_gib,
        kane3d_two_vec_gib: mem.kane3d_two_vec_gib,
        void_saving_pct: geom.macroBlocks.void_saving_pct,
        recommended_solver: preset.solver,
        verified_summary: preset.verifiedMetric,
      },
    };
  }

  if (preset.id === "qdsl_2d_square" || preset.id === "qdsl_2d_honeycomb") {
    const isHoney = preset.id === "qdsl_2d_honeycomb";
    const geom = buildQdsl2D({
      diameterNm: Number(params.core_diameter_nm) || 1.9,
      neckNm: Number(params.neck_diameter_nm) || 0.85,
      honeycomb: isHoney,
      bucklingNm: Number(params.buckling_nm) || 0.0,
    });
    const boxEquiv = Math.round(((geom.boxA[0] * geom.boxA[1] * geom.boxA[2]) / 6.124 ** 3) * 8);
    const mem = estimateMemoryTelemetry(boxEquiv, 20, geom.macroBlocks.void_saving_pct);
    return {
      source: "offline_procedural",
      preset_id: preset.id,
      title: preset.title,
      subtitle: `${params.material || "PbSe"} | ${isHoney ? "2D Honeycomb" : "2D Square"} QDSL`,
      material: params.material || "PbSe",
      lattice: preset.lattice,
      basis: preset.basis,
      default_render_mode: "regions",
      render_image: preset.renderImage,
      render_caption: preset.renderCaption,
      box_A: geom.boxA,
      atoms: {
        positions_A: geom.positions,
        species: geom.species,
        region_ids: geom.regionIds,
        strain_pct: geom.strainPct,
      },
      bonds: { pairs: geom.pairs },
      octahedra: [],
      macro_blocks: geom.macroBlocks,
      continuum_voxels: null,
      telemetry: {
        active_atoms: geom.positions.length,
        box_equivalent_atoms: boxEquiv,
        rendered_atoms: geom.positions.length,
        n_occ_stoichiometric: geom.nOcc,
        hilbert_dim: mem.hilbert_dim,
        csr_c128_gib: mem.csr_c128_gib,
        kane3d_two_vec_gib: mem.kane3d_two_vec_gib,
        void_saving_pct: geom.macroBlocks.void_saving_pct,
        recommended_solver: preset.solver,
        verified_summary: preset.verifiedMetric,
      },
    };
  }

  if (preset.id === "trap_qd_supercrystal") {
    const geom = buildTrapQdSupercrystal({ trapScale: Number(params.trap_dot_scale) || 1.38 });
    return {
      source: "offline_procedural",
      preset_id: preset.id,
      title: preset.title,
      subtitle: `Central ${(params.trap_dot_scale ?? 1.38).toFixed(2)}x Trap QD | 16.78M-Atom ChebFD Verified`,
      material: preset.material,
      lattice: preset.lattice,
      basis: preset.basis,
      default_render_mode: "regions",
      render_image: preset.renderImage,
      render_caption: preset.renderCaption,
      box_A: geom.boxA,
      atoms: {
        positions_A: geom.positions,
        species: geom.species,
        region_ids: geom.regionIds,
        strain_pct: geom.strainPct,
      },
      bonds: { pairs: geom.pairs },
      octahedra: [],
      macro_blocks: geom.macroBlocks,
      continuum_voxels: null,
      telemetry: {
        active_atoms: 16777216,
        box_equivalent_atoms: 16777216,
        rendered_atoms: geom.positions.length,
        n_occ_stoichiometric: geom.nOcc,
        hilbert_dim: 167772160,
        csr_c128_gib: 75.5,
        kane3d_two_vec_gib: 33.498,
        void_saving_pct: 55.6,
        recommended_solver: preset.solver,
        verified_summary: preset.verifiedMetric,
      },
    };
  }

  if (preset.id === "disordered_cqd_film") {
    const geom = buildSphericalCoreShell({
      a0: 6.462,
      coreCation: "Hg",
      coreAnion: "Te",
      shellCation: "Cd",
      shellAnion: "Te",
      diameterNm: 2.8,
      shellNm: 0.5,
      strainPctMax: 1.15,
    });
    geom.macroBlocks.void_saving_pct = 62.43;
    return {
      source: "offline_procedural",
      preset_id: preset.id,
      title: preset.title,
      subtitle: `${params.pair || "HgTe/CdTe"} | sigma=${params.polydispersity_sigma ?? 0.1} | B=4 Block-Sparse`,
      material: params.pair || "HgTe/CdTe",
      lattice: preset.lattice,
      basis: preset.basis,
      default_render_mode: "void_grid",
      render_image: preset.renderImage,
      render_caption: preset.renderCaption,
      box_A: geom.boxA,
      atoms: {
        positions_A: geom.positions,
        species: geom.species,
        region_ids: geom.regionIds,
        strain_pct: geom.strainPct,
      },
      bonds: { pairs: geom.pairs },
      octahedra: [],
      macro_blocks: geom.macroBlocks,
      continuum_voxels: null,
      telemetry: {
        active_atoms: 40058787,
        box_equivalent_atoms: 262144000,
        rendered_atoms: geom.positions.length,
        n_occ_stoichiometric: 160235148,
        hilbert_dim: 2621440000,
        csr_c128_gib: 1179.7,
        kane3d_two_vec_gib: 14.7,
        void_saving_pct: 62.43,
        recommended_solver: preset.solver,
        verified_summary: preset.verifiedMetric,
      },
    };
  }

  // single_qd_hgte or core_shell_cdse_zns
  const isCoreShell = preset.id === "core_shell_cdse_zns";
  const pairStr = String(isCoreShell ? params.pair || "CdSe/ZnS" : params.material || "HgTe_sp3d5s_star");
  const isRocksalt = pairStr.startsWith("Pb");
  const isTwoAnion = pairStr.includes("CdSe/ZnS");
  const geom = buildSphericalCoreShell({
    a0: isTwoAnion ? 6.052 : isRocksalt ? 6.124 : 6.462,
    coreCation: isTwoAnion ? "Cd" : isRocksalt ? "Pb" : pairStr.includes("InAs") ? "In" : "Hg",
    coreAnion: isTwoAnion ? "Se" : pairStr.includes("PbS") ? "S" : pairStr.includes("InAs") ? "As" : isRocksalt ? "Se" : "Te",
    shellCation: isTwoAnion ? "Zn" : pairStr.includes("GaAs") ? "Ga" : "Cd",
    shellAnion: isTwoAnion ? "S" : pairStr.includes("GaAs") ? "As" : "Te",
    diameterNm: Number(params.core_diameter_nm) || 3.0,
    shellNm: isCoreShell ? Number(params.shell_thickness_nm ?? 0.7) : 0.0,
    strainPctMax: isCoreShell ? 1.4 : 0.0,
    isRocksalt,
  });
  const a0 = isTwoAnion ? 6.052 : isRocksalt ? 6.124 : 6.462;
  const boxEquiv = Math.round((geom.boxA[0] / a0) ** 3 * 8);
  const mem = estimateMemoryTelemetry(boxEquiv, isCoreShell ? 10 : 20, geom.macroBlocks.void_saving_pct);

  return {
    source: "offline_procedural",
    preset_id: preset.id,
    title: preset.title,
    subtitle: `${pairStr} (D=${(params.core_diameter_nm ?? 3.0).toFixed(1)} nm) | ${preset.basis}`,
    material: pairStr,
    lattice: isRocksalt ? "rocksalt" : preset.lattice,
    basis: preset.basis,
    default_render_mode: isCoreShell ? "regions" : "atomistic",
    render_image: preset.renderImage,
    render_caption: preset.renderCaption,
    box_A: geom.boxA,
    atoms: {
      positions_A: geom.positions,
      species: geom.species,
      region_ids: geom.regionIds,
      strain_pct: geom.strainPct,
    },
    bonds: { pairs: geom.pairs },
    octahedra: [],
    macro_blocks: geom.macroBlocks,
    continuum_voxels: null,
    telemetry: {
      active_atoms: geom.positions.length,
      box_equivalent_atoms: boxEquiv,
      rendered_atoms: geom.positions.length,
      n_occ_stoichiometric: geom.nOcc,
      hilbert_dim: mem.hilbert_dim,
      csr_c128_gib: mem.csr_c128_gib,
      kane3d_two_vec_gib: mem.kane3d_two_vec_gib,
      void_saving_pct: geom.macroBlocks.void_saving_pct,
      recommended_solver: preset.solver,
      verified_summary: preset.verifiedMetric,
    },
  };
}
