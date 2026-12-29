/**
 * Three crystallographically valid sample structure files for one-click upload testing.
 * Submitted verbatim to POST /api/scene/upload (and parsed locally if offline).
 */

function buildSampleXyzHgTeQd() {
  const a0 = 6.462;
  const rCut = 11.2;
  const basis = [
    ["Hg", 0.0, 0.0, 0.0],
    ["Hg", 0.0, 0.5, 0.5],
    ["Hg", 0.5, 0.0, 0.5],
    ["Hg", 0.5, 0.5, 0.0],
    ["Te", 0.25, 0.25, 0.25],
    ["Te", 0.25, 0.75, 0.75],
    ["Te", 0.75, 0.25, 0.75],
    ["Te", 0.75, 0.75, 0.25],
  ];
  const lines = [];
  for (let ix = -2; ix <= 2; ix++) {
    for (let iy = -2; iy <= 2; iy++) {
      for (let iz = -2; iz <= 2; iz++) {
        for (const [el, fx, fy, fz] of basis) {
          const x = (ix + fx - 0.125) * a0;
          const y = (iy + fy - 0.125) * a0;
          const z = (iz + fz - 0.125) * a0;
          const r = Math.hypot(x, y, z);
          if (r <= rCut) {
            const reg = r > rCut - 2.6 ? 2 : 0;
            const strain = reg === 2 ? -0.35 : 0.22 * (r / rCut);
            lines.push(
              `${el} ${x.toFixed(4)} ${y.toFixed(4)} ${z.toFixed(4)} ${reg} ${strain.toFixed(4)}`
            );
          }
        }
      }
    }
  }
  const box = (rCut * 2 + 8.0).toFixed(2);
  const header = `Lattice="${box} 0 0 0 ${box} 0 0 0 ${box}" Properties=species:S:1:pos:R:3:region_id:I:1:strain_pct:R:1 material="HgTe" basis="sp3d5s*+SOC"`;
  return `${lines.length}\n${header}\n${lines.join("\n")}\n`;
}

function buildSampleCifCsPbBr3() {
  return `data_CsPbBr3_cubic_pm3m
_chemical_formula_sum             'Cs Pb Br3'
_symmetry_space_group_name_H-M    'P m -3 m'
_cell_length_a                    5.8650
_cell_length_b                    5.8650
_cell_length_c                    5.8650
_cell_angle_alpha                 90.0
_cell_angle_beta                  90.0
_cell_angle_gamma                 90.0
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Cs1 Cs 0.0000 0.0000 0.0000
Pb1 Pb 0.5000 0.5000 0.5000
Br1 Br 0.5000 0.5000 0.0000
Br2 Br 0.5000 0.0000 0.5000
Br3 Br 0.0000 0.5000 0.5000
`;
}

function buildSamplePoscarCdSeZnS() {
  const a0 = 5.95;
  const rCore = 7.4;
  const rShell = 11.4;
  const basisCation = [
    [0.0, 0.0, 0.0],
    [0.0, 0.5, 0.5],
    [0.5, 0.0, 0.5],
    [0.5, 0.5, 0.0],
  ];
  const basisAnion = [
    [0.25, 0.25, 0.25],
    [0.25, 0.75, 0.75],
    [0.75, 0.25, 0.75],
    [0.75, 0.75, 0.25],
  ];
  const buckets = { Cd: [], Se: [], Zn: [], S: [] };
  const box = 30.0;
  const half = box / 2;

  for (let ix = -2; ix <= 2; ix++) {
    for (let iy = -2; iy <= 2; iy++) {
      for (let iz = -2; iz <= 2; iz++) {
        for (const [fx, fy, fz] of basisCation) {
          const x = (ix + fx - 0.125) * a0;
          const y = (iy + fy - 0.125) * a0;
          const z = (iz + fz - 0.125) * a0;
          const r = Math.hypot(x, y, z);
          if (r <= rShell) {
            const sp = r <= rCore ? "Cd" : "Zn";
            buckets[sp].push([x + half, y + half, z + half]);
          }
        }
        for (const [fx, fy, fz] of basisAnion) {
          const x = (ix + fx - 0.125) * a0;
          const y = (iy + fy - 0.125) * a0;
          const z = (iz + fz - 0.125) * a0;
          const r = Math.hypot(x, y, z);
          if (r <= rShell) {
            const sp = r <= rCore ? "Se" : "S";
            buckets[sp].push([x + half, y + half, z + half]);
          }
        }
      }
    }
  }
  const speciesOrder = ["Cd", "Se", "Zn", "S"];
  const counts = speciesOrder.map((s) => buckets[s].length);
  const coordLines = speciesOrder.flatMap((s) =>
    buckets[s].map(([x, y, z]) => `  ${x.toFixed(5)}  ${y.toFixed(5)}  ${z.toFixed(5)}`)
  );
  return [
    "CdSe/ZnS Two-Anion Core/Shell Zincblende QD (kane3d sample POSCAR)",
    "1.0",
    `  ${box.toFixed(4)}  0.0000  0.0000`,
    `  0.0000  ${box.toFixed(4)}  0.0000`,
    `  0.0000  0.0000  ${box.toFixed(4)}`,
    `  ${speciesOrder.join("  ")}`,
    `  ${counts.join("  ")}`,
    "Cartesian",
    ...coordLines,
    "",
  ].join("\n");
}

export const SAMPLE_UPLOADS = [
  {
    id: "xyz_qd",
    label: "Sample XYZ QD",
    filename: "sample_hgte_qd.extxyz",
    content: buildSampleXyzHgTeQd(),
  },
  {
    id: "cif_cspbbr3",
    label: "Sample CIF CsPbBr3",
    filename: "sample_cspbbr3_pm3m.cif",
    content: buildSampleCifCsPbBr3(),
  },
  {
    id: "poscar_coreshell",
    label: "Sample POSCAR Core/Shell",
    filename: "POSCAR_CdSe_ZnS_coreshell.vasp",
    content: buildSamplePoscarCdSeZnS(),
  },
];
