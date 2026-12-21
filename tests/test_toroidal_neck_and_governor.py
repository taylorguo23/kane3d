"""Toroidal-meniscus neck geometry, hardware governor, and Studio v1.0.0 contract tests.

Kept as unittest methods so the same ten checks run under unittest and pytest.
"""
from __future__ import annotations

import ast
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
import http.client
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
HTML = SRC / "kane3d" / "web" / "kane3d_studio.html"
CHECKER = ROOT / "scripts" / "check_web_app.py"
sys.path.insert(0, str(SRC))

import yaml

from kane3d.cli.main import build_parser, main as cli_main
from kane3d.geometry.fields import generate_composition_field
from kane3d.schema.spec import SimulationSpec
from kane3d.system.hardware_governor import GPUDeviceInfo, _TIER_LIMITS
from kane3d.web.structure_parsers import parse_atomic_structure_text
from kane3d.web.studio_audit import MATERIAL_CARDS_META, evaluate_studio_scene_and_audit
from kane3d.web.studio_server import create_studio_server

# Structural patterns plus optional private literals catch identifiers without
# embedding any private plaintext in the public test fixture.
EMBARGO_PATTERN = re.compile(
    r"\b#?G[1-9]\d?[A-D]\b|\b202[5-9]\s*[-–—]\s*P\s*\d+\b|"
    r"\b202[5-9]\s*[-–— ]+\s*NSFC\b|\bMF[-_ ]?\d{2}\b",
    re.IGNORECASE,
)


def _load_embargo_tokens() -> list[str]:
    override = os.environ.get("P13_EMBARGO_DENYLIST")
    default = ROOT.parent.parent / "internal_estimation" / "embargo_denylist.txt"
    path = Path(override).expanduser() if override else default
    if not path.is_file():
        if override:
            raise FileNotFoundError(f"P13_EMBARGO_DENYLIST does not exist: {path}")
        return []
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")]


EMBARGO_TOKENS = _load_embargo_tokens()

NODE_HARNESS = r"""
const fs = require('fs');
const vm = require('vm');
const html = fs.readFileSync(process.argv[1], 'utf8');
const raf = [];
let now = 0;
let arcCalls = 0;
const topologyBlock = (html.match(/<select id="topology-select">([\s\S]*?)<\/select>/) || ['', ''])[1];
const topologyOptions = [...topologyBlock.matchAll(/<option value="([^"]+)">/g)].map(m=>({value:m[1],disabled:false}));
const element = (id = '') => ({
  options: id === 'topology-select' ? topologyOptions : [],
  hidden: false, value: '', textContent: '', _innerHTML: '',
  get innerHTML(){return this._innerHTML;},
  set innerHTML(v){this._innerHTML=v;if(v===''){this.children.length=0;if(this.options!==topologyOptions)this.options.length=0;}},
  checked: false,
  disabled: false, width: 800, height: 600, clientWidth: 800, clientHeight: 600,
  style: {}, dataset: {}, children: [], files: [], listeners: {},
  classList: {add(){}, remove(){}, toggle(){}, contains(){return false;}},
  addEventListener(type,fn){(this.listeners[type]||(this.listeners[type]=[])).push(fn);}, removeEventListener(){},
  dispatch(type,event={}){for(const fn of this.listeners[type]||[])fn({target:this,...event});},
  setAttribute(){}, removeAttribute(){},
  appendChild(x){this.children.push(x);if(this.options!==topologyOptions)this.options.push(x);return x;}, removeChild(){}, remove(){}, replaceChildren(){},
  querySelector(){return element();}, querySelectorAll(){return [];},
  getContext(){return canvas2d;},
  getBoundingClientRect(){return {left:0, top:0, right:800, bottom:600, width:800, height:600};},
  cloneNode(){return element();}, focus(){}, blur(){}, click(){}, scrollIntoView(){},
  setPointerCapture(){}, releasePointerCapture(){}, closest(){return null;},
});
const canvas2d = {canvas: element(), measureText(){return {width: 10};},
  clearRect(){}, fillRect(){}, beginPath(){}, moveTo(){}, lineTo(){}, stroke(){},
  fill(){}, arc(){arcCalls++;}, closePath(){}, save(){}, restore(){}, translate(){}, scale(){},
  rotate(){}, setTransform(){}, fillText(){}, drawImage(){}};
const elements = new Map();
const panel = element('panel-studio');
const document = {
  hidden: false, readyState: 'complete', body: element('body'), documentElement: element('html'),
  title: '', activeElement: null,
  getElementById(id){if(!elements.has(id))elements.set(id,element(id));return id === 'panel-studio' ? panel : elements.get(id);},
  querySelector(sel){const match=sel.match(/^\[id=['"]([^'"]+)['"]\]$/);if(match)return this.getElementById(match[1]);return sel === '#panel-studio' ? panel : element();},
  querySelectorAll(){return [];}, createElement(){return element();},
  createElementNS(){return element();}, addEventListener(){}, removeEventListener(){},
};
const window = {document, innerWidth: 1200, innerHeight: 800, devicePixelRatio: 1,
  location: {href: 'http://127.0.0.1/', protocol: 'http:', host: '127.0.0.1'},
  addEventListener(){}, removeEventListener(){}, matchMedia(){return {matches:false, addEventListener(){}};},
  getComputedStyle(){return {};}, URL: URL, localStorage: {getItem(){return null;}, setItem(){}},
  requestAnimationFrame(fn){raf.push(fn); return raf.length;},
  cancelAnimationFrame(){},
};
const context = {
  window, document, console, URL, URLSearchParams, TextEncoder, TextDecoder,
  Uint8Array, Float32Array, Float64Array, Int32Array, ArrayBuffer, Math, JSON,
  Date, Map, Set, WeakMap, WeakSet, Promise, Symbol, Object, Array, Number, String,
  Boolean, Error, TypeError, RangeError, RegExp, parseInt, parseFloat, isNaN, isFinite,
  setTimeout, clearTimeout, setInterval, clearInterval,
  requestAnimationFrame(fn){raf.push(fn); return raf.length;},
  cancelAnimationFrame(){}, performance: {now(){return now;}},
  navigator: {userAgent: 'node', platform: 'linux'},
};
context.globalThis = context;
context.__hostFetch = globalThis.fetch;
context.__rafQueue = raf;
context.__arcCount = () => arcCalls;
context.__resetArcCount = () => {arcCalls = 0;};
context.__dispatch = (id,type,value) => {const el=document.getElementById(id);if(value!==undefined)el.value=value;el.dispatch(type);};
vm.createContext(context);
try {
  const scripts = [...html.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script\s*>/gi)].map(m => m[1]);
  for (const script of scripts) vm.runInContext(script, context, {timeout: 10000});
  const expression = process.argv[2];
  Promise.resolve(vm.runInContext('(async () => {' + expression + '})()', context, {timeout: 10000}))
    .then(value => process.stdout.write(JSON.stringify({ok: true, value, raf: raf.length})))
    .catch(error => process.stdout.write(JSON.stringify({ok: false, error: String(error), stack: error.stack})));
} catch (error) {
  process.stdout.write(JSON.stringify({ok: false, error: String(error), stack: error.stack}));
}
"""


class DropInReleaseV221Tests(unittest.TestCase):
    """Exercise the exact ten release requirements with shared helpers."""

    def run_node(self, expression: str) -> dict:
        if shutil.which("node") is None:
            self.skipTest("Node.js is required for the JavaScript/Python parity contract")
        self.assertTrue(HTML.is_file(), f"Missing Studio frontend: {HTML}")
        proc = subprocess.run(
            ["node", "-e", NODE_HARNESS, str(HTML), expression],
            cwd=ROOT,
            text=True,
            capture_output=True,
            timeout=45,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
        try:
            result = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            self.fail(f"Node harness did not return JSON: {proc.stdout!r}; stderr={proc.stderr!r}: {exc}")
        self.assertTrue(result.get("ok"), result.get("stack") or result.get("error"))
        return result

    @staticmethod
    def poscar(*, mode="Direct", selective=False, singular=False, truncate=False) -> str:
        lattice = "0 0 0\n0 2 0\n0 0 2" if singular else "2 0 0\n0 2 0\n0 0 2"
        lines = ["parity fixture", "1.0", lattice, "Si O", "1 1"]
        if selective:
            lines.append("Selective dynamics")
        lines.append(mode)
        if not truncate:
            suffix = " T T F" if selective else ""
            lines.append("0 0 0" + suffix)
            lines.append("0.5 0.5 0.5" + suffix)
        return "\n".join(lines) + "\n"

    def request(self, port: int, method: str, path: str, payload=None):
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
        body = None if payload is None else json.dumps(payload)
        headers = {} if body is None else {"Content-Type": "application/json"}
        try:
            connection.request(method, path, body=body, headers=headers)
            response = connection.getresponse()
            return response.status, response.read().decode("utf-8")
        finally:
            connection.close()

    def test_dropin_patch_archive_preserves_v210_exports(self):
        expected_public_exports = [
            "__version__",
            "HBAR2_OVER_2M0",
            "Kane8Material",
            "MaterialCard",
            "EllipticityReport",
            "check_ellipticity",
            "get_material_pair",
            "list_presets",
            "SimulationSpec",
            "GeometrySpec",
            "SolverSpec",
            "CompositionField",
            "generate_composition_field",
            "StrainField",
            "solve_3d_eshelby_strain",
            "PlaneWaveKane8",
            "bulk_kane8_hamiltonian",
            "AtomisticSKModel",
            "get_sk_preset",
            "BandSolveResult",
            "solve_k_path",
            "AtomisticSolveResult",
            "solve_atomistic_vca_k",
        ]
        self.assertEqual(len(expected_public_exports), 23)
        with tempfile.TemporaryDirectory() as temporary:
            temp = Path(temporary)
            clean = temp / "clean"
            shutil.copytree(ROOT / "src", clean / "src")

            for name in (
                "src/kane3d/__init__.py",
                "src/kane3d/gpu_tb/__init__.py",
                "src/kane3d/web/__init__.py",
                "src/kane3d/system/__init__.py",
            ):
                path = clean / name
                with self.subTest(initializer=name):
                    self.assertTrue(path.is_file(), f"Missing initializer after extraction: {name}")
                    self.assertGreater(path.stat().st_size, 0, f"Empty extracted initializer: {name}")

            clean_env = os.environ.copy()
            clean_env["PYTHONPATH"] = str(clean / "src")
            code = (
                "import json, kane3d; "
                f"names={expected_public_exports!r}; "
                "missing=[n for n in names if not hasattr(kane3d,n) or n not in kane3d.__all__]; "
                "print(json.dumps({'version':kane3d.__version__,'missing':missing,'exports':list(kane3d.__all__)})); "
                "raise SystemExit(bool(missing) or kane3d.__version__ != '1.0.0')"
            )
            imported = subprocess.run(
                [sys.executable, "-c", code],
                cwd=temp,
                env=clean_env,
                text=True,
                capture_output=True,
                timeout=90,
                check=False,
            )
            self.assertEqual(imported.returncode, 0, imported.stdout + imported.stderr)
            parsed_import = json.loads(imported.stdout.strip().splitlines()[-1])
            self.assertEqual(parsed_import["missing"], [])
            self.assertEqual(parsed_import["version"], "1.0.0")

            limits = subprocess.run(
                [sys.executable, "-m", "kane3d.cli.main", "studio", "--print-limits-only"],
                cwd=temp,
                env=clean_env,
                text=True,
                capture_output=True,
                timeout=90,
                check=False,
            )
            self.assertEqual(limits.returncode, 0, limits.stdout + limits.stderr)
            payload = json.loads(limits.stdout)
            self.assertIn("hardware", payload)
            self.assertIn("limits", payload)

    def test_cli_studio_print_limits_and_legacy_ui_preserved(self):
        output = io.StringIO()
        with redirect_stdout(output):
            result = cli_main(["studio", "--device", "cpu", "--print-limits-only"])
        self.assertEqual(result, 0)
        payload = json.loads(output.getvalue())
        self.assertEqual(payload["hardware"]["device_id"], "cpu")
        self.assertGreaterEqual(payload["limits"]["max_active_atoms"], 1800)

        studio = build_parser().parse_args(
            ["studio", "--host", "127.0.0.1", "--port", "8502", "--device", "cuda:0", "--print-limits-only"]
        )
        self.assertEqual((studio.host, studio.port, studio.device), ("127.0.0.1", 8502, "cuda:0"))
        self.assertTrue(studio.print_limits_only)
        legacy = build_parser().parse_args(["ui", "--port", "8501"])
        self.assertEqual(legacy.port, 8501)
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
            cli_main(["studio", "--port", "-1", "--print-limits-only"])
        self.assertEqual(raised.exception.code, 2)

    def test_live_studio_server_serves_v22_html_and_endpoints(self):
        server = create_studio_server("127.0.0.1", 0, default_device="cpu")
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            port = server.server_address[1]
            status, body = self.request(port, "GET", "/")
            self.assertEqual(status, 200)
            self.assertIn("<html", body.lower())
            for marker in ("./api/hardware", "./api/evaluate", "scheduleRender"):
                with self.subTest(marker=marker):
                    self.assertIn(marker, body)

            status, body = self.request(port, "GET", "/api/hardware")
            self.assertEqual(status, 200)
            hardware = json.loads(body)
            self.assertTrue(hardware["ok"])
            self.assertEqual(hardware["hardware"]["device_id"], "cpu")

            status, body = self.request(
                port,
                "POST",
                "/api/evaluate",
                {"material": "HgTe/CdTe", "topology": "sc_necked", "compute_device": "cpu"},
            )
            self.assertEqual(status, 200, body)
            evaluated = json.loads(body)
            self.assertTrue(evaluated["ok"])
            self.assertIn("audit", evaluated)
            self.assertIn("limits", evaluated)

            status, body = self.request(
                port,
                "POST",
                "/api/evaluate",
                {
                    "material": "HgTe/CdTe",
                    "active_source": "upload",
                    "uploaded_n_atoms": 0,
                    "compute_device": "cpu",
                },
            )
            self.assertEqual(status, 200, body)
            blocked_upload = json.loads(body)
            self.assertTrue(blocked_upload["audit"]["solver_blocked_by_governor"])
            self.assertEqual(blocked_upload["audit"]["active_atoms_tiled"], 0)
            self.assertEqual(blocked_upload["audit"]["uploaded_n_atoms"], 0)

            status, body = self.request(
                port,
                "POST",
                "/api/evaluate",
                {
                    "material": "HgTe/CdTe",
                    "topology": "sc_necked",
                    "compute_device": "cpu",
                    "filename": "bad.xyz",
                    "structure_text": "2\ntruncated\nH 0 0 0\n",
                },
            )
            self.assertEqual(status, 400, body)
            self.assertFalse(json.loads(body)["ok"])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=10)
        self.assertFalse(thread.is_alive(), "Studio server thread did not stop cleanly")

    def test_js_python_material_and_governor_constant_parity(self):
        result = self.run_node(
            "return {materials: window.KANE3D_STUDIO.MATERIALS, tiers: window.KANE3D_STUDIO.TIER_LIMITS};"
        )
        js_materials = result["value"]["materials"]
        js_tiers = result["value"]["tiers"]
        self.assertEqual(set(js_materials), set(MATERIAL_CARDS_META))
        self.assertEqual(len(js_materials), 9)
        self.assertEqual(set(js_tiers), set(_TIER_LIMITS))
        self.assertEqual(len(js_tiers), 6)
        self.assertEqual(js_materials["HgTe/CdTe"]["conf_d0_nm"], 1.35)
        self.assertEqual(js_materials["HgTe/CdTe"]["conf_alpha_eV_nm2"], 11.68)

        def numeric(value):
            return float(value.rstrip("%")) if isinstance(value, str) and value.endswith("%") else float(value)

        for name, python_meta in MATERIAL_CARDS_META.items():
            js_meta = js_materials[name]
            self.assertEqual(set(js_meta), set(python_meta))
            for key, expected in python_meta.items():
                if isinstance(expected, (int, float)) and not isinstance(expected, bool):
                    with self.subTest(material=name, constant=key):
                        self.assertAlmostEqual(numeric(js_meta[key]), float(expected), places=10)
                else:
                    with self.subTest(material=name, field=key):
                        self.assertEqual(js_meta[key], expected)
        fields = (
            "max_active_atoms",
            "max_render_primitives",
            "max_n_uc",
            "max_perovskite_n_uc",
            "max_periodic_tiling",
            "max_pw_cutoff_M",
            "max_kpm_moments",
        )
        for tier, limits in _TIER_LIMITS.items():
            self.assertEqual(set(limits), set(fields))
            self.assertEqual(set(js_tiers[tier]), set(fields))
            for field in fields:
                with self.subTest(tier=tier, field=field):
                    self.assertEqual(int(js_tiers[tier][field]), limits[field])

    def test_js_parsers_match_python_and_reject_malformed_inputs(self):
        fixtures = {
            "a.xyz": "2\ncentered parity\nC 10 20 30\nO 12 20 30\n",
            "a.extxyz": (
                '2\nLattice="5 0 0 0 5 0 0 0 5" Properties=species:S:1:pos:R:3:role:S:1\n'
                "Cd 1.5 2.5 3.5 shell\nO 12 20 30 core\n"
            ),
            "POSCAR": self.poscar(),
            "CONTCAR": self.poscar(mode="Cartesian", selective=True),
            "cr.vasp": self.poscar().replace("\n", "\r"),
            "a.json": json.dumps(
                {"atoms": [{"element": "C", "xyz_A": [1, 2, 3], "role": "shell"},
                           {"element": "O", "xyz_A": [4, 5, 6], "role": "core"}]}
            ),
        }
        for filename, text in fixtures.items():
            with self.subTest(filename=filename, text=text):
                expected = parse_atomic_structure_text(filename, text)
                js = self.run_node(
                    "const p=window.KANE3D_STUDIO.parseAtomicStructureText("
                    + json.dumps(text)
                    + ","
                    + json.dumps(filename)
                    + "); return {species_counts:p.species_counts, bounding_diameter_nm:p.bounding_diameter_nm, xyz_nm:p.atoms.map(a=>a.xyz_nm)};"
                )["value"]
                self.assertEqual(js["species_counts"], expected.species_counts)
                self.assertAlmostEqual(js["bounding_diameter_nm"], expected.bounding_diameter_nm, places=10)
                self.assertEqual(len(js["xyz_nm"]), len(expected.atoms))
                for actual, atom in zip(js["xyz_nm"], expected.atoms):
                    for got, wanted in zip(actual, atom["xyz_nm"]):
                        self.assertAlmostEqual(got, wanted, places=10)

        malformed = {
            "bad.xyz": "2\ntruncated\nH 0 0 0\n",
            ".xyz": "1\ndotfile\nH 0 0 0\n",
            "hex.xyz": "1\nhexadecimal coordinate\nH 0x10 0 0\n",
            "POSCAR": self.poscar(truncate=True),
            "singular.vasp": self.poscar(singular=True),
            "bad.json": '{"atoms":[{"element":"C","xyz_A":[0,0]}]}',
        }
        for filename, text in malformed.items():
            with self.subTest(filename=filename):
                result = self.run_node(
                    "try { const p=window.KANE3D_STUDIO.parseAtomicStructureText("
                    + json.dumps(text)
                    + ","
                    + json.dumps(filename)
                    + "); return {threw:false, atom_count:(p.atoms||[]).length}; }"
                    " catch(error) { return {threw:true, atom_count:0, error:String(error)}; }"
                )["value"]
                self.assertTrue(result["threw"], f"Malformed structure silently accepted: {filename}")
                self.assertNotEqual(result["atom_count"], 81)
                with self.assertRaises((ValueError, TypeError)):
                    parse_atomic_structure_text(filename, text)

    def test_js_builtin_crystallographic_samples_stoichiometry(self):
        for sample in ("hgte_166", "cdse_zns", "cspbbr3_cube"):
            with self.subTest(sample=sample):
                value = self.run_node(
                    "return window.KANE3D_STUDIO.generateSampleStructure(" + json.dumps(sample) + ");"
                )["value"]
                atoms = value["atoms"] if isinstance(value, dict) else value
                counts = Counter(atom.get("element") or atom.get("species") for atom in atoms)
                roles = Counter(atom.get("role", "core") for atom in atoms)
                if sample == "hgte_166":
                    self.assertEqual(len(atoms), 166)
                    self.assertEqual(counts, {"Hg": 83, "Te": 83})
                    self.assertGreater(roles["core"], 0)
                    self.assertGreater(roles["surface"], 0)
                elif sample == "cdse_zns":
                    self.assertLessEqual(len(atoms), 1800)
                    self.assertEqual(counts["Cd"], counts["Se"])
                    self.assertEqual(counts["Zn"], counts["S"])
                    for symbol in ("Cd", "Se", "Zn", "S"):
                        self.assertGreater(counts[symbol], 0)
                    for role in ("core", "shell", "surface"):
                        self.assertGreater(roles[role], 0)
                else:
                    self.assertEqual(len(atoms), 135)
                    self.assertEqual(counts, {"Cs": 27, "Pb": 27, "Br": 81})
                    self.assertEqual(counts["Br"], 3 * counts["Cs"])
                    self.assertEqual(counts["Cs"], counts["Pb"])

    def test_yaml_export_roundtrips_through_simulation_spec(self):
        topologies = ("sc_necked", "110_edge", "square_2d", "honeycomb_2d", "single_qd", "perovskite_pm3m")
        for topology in topologies:
            for neck_mode in ("epitaxial_contact", "meniscus_threshold", "legacy_cylinder"):
                for device in ("cpu", "cuda:0", "auto"):
                    with self.subTest(topology=topology, neck_mode=neck_mode, compute_device=device):
                        params = {
                            "name": "studio_export",
                            "material": "HgTe/CdTe",
                            "topology": topology,
                            "neck_mode": neck_mode,
                            "compute_device": device,
                            "core_diameter_nm": 0.2,
                            "shell_thickness_nm": 0.05,
                            "n_uc": 2,
                            "perovskite_n_uc": 2,
                        }
                        if topology == "perovskite_pm3m":
                            rejected = self.run_node(
                                "try{window.KANE3D_STUDIO.buildYamlSpec(" + json.dumps(params) + ");return {threw:false};}"
                                "catch(error){return {threw:true,error:String(error)};}"
                            )["value"]
                            self.assertTrue(rejected["threw"])
                            self.assertIn("does not support perovskite topology", rejected["error"])
                            continue
                        text = self.run_node(
                            "return window.KANE3D_STUDIO.buildYamlSpec(" + json.dumps(params) + ");"
                        )["value"]
                        self.assertIsInstance(text, str)
                        self.assertNotRegex(text, r"\d\.\d{5,}(?:[eE][+-]?\d+)?")
                        self.assertNotIn("0.30000000000000004", text)
                        raw = yaml.safe_load(text)
                        raw["studio_extension"] = {"frontend": "kane3d_studio"}
                        spec = SimulationSpec.from_dict(raw)
                        self.assertEqual(spec.geometry.morphology, "spherical_qd" if topology in {"single_qd", "perovskite_pm3m"} else topology)
                        self.assertEqual(spec.geometry.neck_mode, neck_mode)
                        self.assertEqual(spec.solver.compute_device, device)
                        self.assertEqual(spec.solver.backend, raw["solver"]["backend"])
                        self.assertIn(spec.solver.backend, {"kane8_pw", "kane8_pw_mffft", "kane8_pw_feast", "atomistic_sk_vca"})
                        composition = generate_composition_field(spec.geometry)
                        self.assertGreater(composition.field_x.size, 0)

        unsupported = self.run_node(
            "const s=window.KANE3D_STUDIO;const out=[];"
            "for(const material of ['CdSe/ZnS','CsPbBr3']){try{s.buildYamlSpec({material,topology:'sc_necked',n_uc:2});out.push({material,threw:false});}"
            "catch(error){out.push({material,threw:true,error:String(error)});}}"
            "try{s.buildYamlSpec({material:'HgTe/CdTe',active_source:'upload',topology:'sc_necked',n_uc:2,filename:'a.xyz',structure_text:'1\\nupload\\nHg 0 0 0\\n'});out.push({material:'upload',threw:false});}"
            "catch(error){out.push({material:'upload',threw:true,error:String(error)});}"
            "try{s.buildYamlSpec({material:'HgTe/CdTe',active_source:'UPLOAD',topology:'sc_necked',n_uc:2,filename:'a.xyz',structure_text:'1\\nupload\\nHg 0 0 0\\n'});out.push({material:'upload_upper',threw:false});}"
            "catch(error){out.push({material:'upload_upper',threw:true,error:String(error)});}"
            "try{s.buildYamlSpec({material:'HgTe/CdTe',active_source:'parametric',topology:'sc_necked',n_uc:2,filename:'a.xyz',structure_text:'1\\nupload\\nHg 0 0 0\\n'});out.push({material:'upload_implicit',threw:false});}"
            "catch(error){out.push({material:'upload_implicit',threw:true,error:String(error)});}"
            "s.state.material='CdSe/ZnS';s.state.active_source='parametric';s.state.result=s.evaluateLocalScene({material:'CdSe/ZnS',topology:'sc_necked',n_uc:2});updateUi(s.state.result);"
            "const unavailable=document.getElementById('yaml-output').textContent;const disabled=document.querySelector(\"[id='download-yaml-btn']\").disabled;"
            "s.state.material='HgTe/CdTe';s.state.result=s.evaluateLocalScene({material:'HgTe/CdTe',topology:'sc_necked',n_uc:2});updateUi(s.state.result);"
            "return {out,unavailable,disabled,reenabled:!document.querySelector(\"[id='download-yaml-btn']\").disabled,valid:document.getElementById('yaml-output').textContent};"
        )["value"]
        for case in unsupported["out"]:
            with self.subTest(unsupported_export=case["material"]):
                self.assertTrue(case["threw"])
                expected_message = (
                    "Atomistic uploaded clusters cannot be exported"
                    if case["material"].startswith("upload")
                    else "supports only HgTe/CdTe continuum presets"
                )
                self.assertIn(expected_message, case["error"])
        self.assertTrue(unsupported["unavailable"].startswith("# SimulationSpec export unavailable: "))
        self.assertTrue(unsupported["disabled"])
        self.assertTrue(unsupported["reenabled"])
        self.assertTrue(unsupported["valid"].startswith("# Kane3D Studio"))

        for topology in topologies:
            with self.subTest(realistic_topology=topology):
                if topology == "perovskite_pm3m":
                    continue
                realistic = {
                    "name": "studio_default_export",
                    "material": "HgTe/CdTe",
                    "topology": topology,
                    "neck_mode": "epitaxial_contact",
                    "compute_device": "cpu",
                    "core_diameter_nm": 3.4,
                    "shell_thickness_nm": 0.4,
                    "neck_diameter_nm": 1.4,
                    "n_uc": 4,
                    "perovskite_n_uc": 3,
                }
                text = self.run_node(
                    "return window.KANE3D_STUDIO.buildYamlSpec(" + json.dumps(realistic) + ");"
                )["value"]
                self.assertNotRegex(text, r"\d\.\d{5,}(?:[eE][+-]?\d+)?")
                raw = yaml.safe_load(text)
                spec = SimulationSpec.from_dict(raw)
                self.assertGreater(spec.geometry.a_nm, 1.0)
                self.assertLess(spec.geometry.w_inter_nm, 0.5)
                composition = generate_composition_field(spec.geometry)
                self.assertGreater(composition.field_x.size, 0)

        for neck_diameter in (0.0, 1.4):
            with self.subTest(honeycomb_f4_neck_diameter=neck_diameter):
                params = {
                    "material": "HgTe/CdTe",
                    "topology": "honeycomb_2d",
                    "neck_mode": "epitaxial_contact",
                    "compute_device": "cpu",
                    "core_diameter_nm": 3.4,
                    "shell_thickness_nm": 0.4,
                    "neck_diameter_nm": neck_diameter,
                    "n_uc": 4,
                }
                text = self.run_node(
                    "return window.KANE3D_STUDIO.buildYamlSpec(" + json.dumps(params) + ");"
                )["value"]
                raw = yaml.safe_load(text)
                spec = SimulationSpec.from_dict(raw)
                dnn_nm = spec.geometry.a_nm / math.sqrt(3.0)
                self.assertLessEqual(
                    2.0 * (spec.geometry.qd_radius_nm + spec.geometry.shell_thickness_nm),
                    dnn_nm,
                )
                composition = generate_composition_field(spec.geometry)
                nominal = composition.diagnostics["nominal"]
                if neck_diameter == 0.0:
                    self.assertEqual(spec.geometry.eta, 1.0)
                    self.assertEqual(nominal["d_neck_nm"], 0.0)
                else:
                    self.assertGreater(nominal["d_neck_nm"], 0.0)
                    expected_neck = min(
                        (1.0 - spec.geometry.eta) * 2.0 * spec.geometry.qd_radius_nm,
                        0.95 * 2.0 * spec.geometry.qd_radius_nm,
                    )
                    self.assertAlmostEqual(nominal["d_neck_nm"], expected_neck, places=12)

        for topology, n_uc, core, shell, pitch_factor in (
            ("honeycomb_2d", 11, 8.0, 0.8, math.sqrt(3.0)),
            ("110_edge", 23, 15.0, 0.9, math.sqrt(2.0)),
        ):
            with self.subTest(post_quantization_f4=topology):
                params = {
                    "material": "HgTe/CdTe", "topology": topology,
                    "neck_mode": "epitaxial_contact", "compute_device": "cpu",
                    "core_diameter_nm": core, "shell_thickness_nm": shell,
                    "neck_diameter_nm": 1.4, "n_uc": n_uc,
                }
                text = self.run_node(
                    "return window.KANE3D_STUDIO.buildYamlSpec(" + json.dumps(params) + ");"
                )["value"]
                raw = yaml.safe_load(text)
                geometry = raw["geometry"]
                outer = 2.0 * (geometry["qd_radius_nm"] + geometry["shell_thickness_nm"])
                self.assertLess(outer, geometry["a_nm"] / pitch_factor)
                spec = SimulationSpec.from_dict(raw)
                composition = generate_composition_field(spec.geometry)
                actual_neck = float(raw["studio_extension"]["effective_neck_diameter_nm"])
                self.assertLessEqual(abs(actual_neck - round(composition.diagnostics["nominal"]["d_neck_nm"], 4)), 5e-5)

        explicit_2d = self.run_node(
            "return window.KANE3D_STUDIO.buildYamlSpec("
            + json.dumps({
                "material": "HgTe/CdTe",
                "topology": "square_2d",
                "neck_mode": "epitaxial_contact",
                "compute_device": "cpu",
                "core_diameter_nm": 3.4,
                "shell_thickness_nm": 0.4,
                "neck_diameter_nm": 1.4,
                "n_uc": 4,
                "w_inter_nm": 0.25,
                "grid_n": 16,
            })
            + ");"
        )["value"]
        with self.subTest(post_quantization_f4="square_2d_explicit_w_inter"):
            raw_2d = yaml.safe_load(explicit_2d)
            spec_2d = SimulationSpec.from_dict(raw_2d)
            comp_2d = generate_composition_field(spec_2d.geometry)
            self.assertGreater(comp_2d.field_x.size, 0)

        for topo in ("sc_necked", "110_edge", "square_2d", "honeycomb_2d", "single_qd"):
            for neck_mode in ("epitaxial_contact", "meniscus_threshold", "legacy_cylinder"):
                for neck_diameter in (0.0, 1.4):
                    with self.subTest(
                        legacy_neck_parity=topo,
                        neck_mode=neck_mode,
                        neck_diameter_nm=neck_diameter,
                    ):
                        params = {
                            "material": "HgTe/CdTe",
                            "topology": topo,
                            "neck_mode": neck_mode,
                            "compute_device": "cpu",
                            "core_diameter_nm": 3.4,
                            "shell_thickness_nm": 0.4,
                            "neck_diameter_nm": neck_diameter,
                            "n_uc": 4,
                        }
                        text = self.run_node(
                            "return window.KANE3D_STUDIO.buildYamlSpec(" + json.dumps(params) + ");"
                        )["value"]
                        raw = yaml.safe_load(text)
                        spec = SimulationSpec.from_dict(raw)
                        comp = generate_composition_field(spec.geometry)
                        py_neck = float(comp.diagnostics["nominal"].get("d_neck_nm") or 0.0)
                        js_neck = float(raw["studio_extension"]["effective_neck_diameter_nm"])
                        self.assertLessEqual(abs(js_neck - round(py_neck, 4)), 5e-5)
                        if topo == "110_edge" and neck_mode == "legacy_cylinder":
                            self.assertAlmostEqual(js_neck, 1.3797, places=4)
                            self.assertAlmostEqual(py_neck, 1.3797159585, places=6)

        for topo, neck_mode in (
            ("square_2d", "epitaxial_contact"),
            ("honeycomb_2d", "meniscus_threshold"),
        ):
            with self.subTest(infeasible_2d_export=topo, neck_mode=neck_mode):
                infeasible_params = {
                    "material": "HgTe/CdTe",
                    "topology": topo,
                    "neck_mode": neck_mode,
                    "compute_device": "cpu",
                    "core_diameter_nm": 3.4,
                    "shell_thickness_nm": 0.4,
                    "neck_diameter_nm": 1.4,
                    "n_uc": 2,
                    "grid_n": 16,
                    "w_inter_nm": 0.32,
                }
                rejected_2d = self.run_node(
                    "const s=window.KANE3D_STUDIO;const inp=" + json.dumps(infeasible_params) + ";"
                    "let threw=false,error='';try{s.buildYamlSpec(inp);}catch(e){threw=true;error=String(e);}"
                    "s.state.material='HgTe/CdTe';s.state.active_source='parametric';s.state.topology=inp.topology;"
                    "s.state.neck_mode=inp.neck_mode;s.state.n_uc=2;"
                    "const res=s.evaluateLocalScene(inp);res.params.grid_n=16;res.params.w_inter_nm=0.32;"
                    "s.state.result=res;updateUi(res);"
                    "return {threw,error,yamlText:document.getElementById('yaml-output').textContent,"
                    "btnDisabled:document.querySelector(\"[id='download-yaml-btn']\").disabled};"
                )["value"]
                self.assertTrue(rejected_2d["threw"])
                self.assertIn("z-vacuum clearance", rejected_2d["error"])
                self.assertTrue(rejected_2d["yamlText"].startswith("# SimulationSpec export unavailable: "))
                self.assertTrue(rejected_2d["btnDisabled"])

        mismatch = self.run_node(
            "const s=window.KANE3D_STUDIO;const input={material:'HgTe/CdTe',topology:'perovskite_pm3m'};"
            "const errors={};for(const [name,fn] of [['scene',()=>s.evaluateLocalScene(input)],"
            "['yaml',()=>s.buildYamlSpec(input)]]){try{fn();errors[name]='';}catch(error){errors[name]=String(error);}}"
            "return errors;"
        )["value"]
        for name, error in mismatch.items():
            with self.subTest(mismatched_material_topology=name):
                if name == "yaml":
                    self.assertIn("does not support perovskite topology", error)
                else:
                    self.assertIn("Incompatible material 'HgTe/CdTe' and topology 'perovskite_pm3m'.", error)

    def test_demand_driven_schedule_render_and_2d_pitch_scaling(self):
        result = self.run_node(
            "const s=window.KANE3D_STUDIO;"
            "for (const fn of __rafQueue.splice(0)) fn(16);"
            "s.scheduleRender(); s.scheduleRender(); "
            "const deduped=__rafQueue.length;"
            "for (const fn of __rafQueue.splice(0)) fn(16);"
            "await new Promise(r=>setTimeout(r,80));"
            "const idle=__rafQueue.length;"
            "document.hidden=true; s.scheduleRender(); const hidden=__rafQueue.length; document.hidden=false;"
            'const panel=document.getElementById("panel-studio");'
            "panel.hidden=true; s.scheduleRender(); const panelHidden=__rafQueue.length; panel.hidden=false;"
            'const hc=s.evaluateLocalScene({material:"PbSe",topology:"honeycomb_2d",n_uc:6,core_diameter_nm:3.4});'
            'const hcMax=s.maxDotForBudget("honeycomb_2d",6,6.1,0);'
            "return {deduped,idle,hidden,panelHidden,pitches:s.TOPOLOGY_PITCH_FACTORS,hcAudit:hc.audit,hcMax};"
        )["value"]
        self.assertEqual(result["deduped"], 1)
        self.assertEqual(result["idle"], 0)
        self.assertEqual(result["hidden"], 0)
        self.assertEqual(result["panelHidden"], 0)
        self.assertAlmostEqual(result["pitches"]["honeycomb_2d"], math.sqrt(3), places=12)
        self.assertAlmostEqual(result["pitches"]["110_edge"], math.sqrt(2), places=12)
        self.assertEqual(result["hcAudit"]["tiled_cell_count"], 1)
        self.assertFalse(result["hcAudit"]["solver_blocked_by_governor"])
        self.assertLessEqual(result["hcAudit"]["effective_core_diameter_nm"], result["hcMax"] + 1e-9)

        upload_guard = self.run_node(
            "const s=window.KANE3D_STUDIO;s.state.upload=null;s.state.active_source='parametric';"
            "s.state.atoms=s.generateSampleStructure('hgte_166').atoms;"
            "document.getElementById('source-select').value='parametric';"
            "__dispatch('source-select','input','upload');"
            "const rejected={source:s.state.active_source,atoms:s.state.atoms.length,banner:document.getElementById('upload-error-banner').textContent};"
            "s.state.active_source='upload';const payload=payloadFromState();const evaluated=s.evaluateLocalScene(payload);"
            "const sourceCount=sourceAtoms(payload,evaluated).length;await evaluateAndRender();"
            "return {rejected,payloadAtoms:payload.uploaded_n_atoms,sourceCount,evaluated:evaluated.audit,renderedAtoms:s.state.atoms.length};"
        )["value"]
        self.assertEqual(upload_guard["rejected"]["source"], "parametric")
        self.assertEqual(upload_guard["rejected"]["atoms"], 166)
        self.assertEqual(
            upload_guard["rejected"]["banner"],
            "Upload a valid .xyz, POSCAR, or .json structure file before activating Upload mode.",
        )
        self.assertEqual(upload_guard["payloadAtoms"], 0)
        self.assertEqual(upload_guard["sourceCount"], 0)
        self.assertTrue(upload_guard["evaluated"]["solver_blocked_by_governor"])
        self.assertEqual(upload_guard["evaluated"]["active_atoms_tiled"], 0)
        self.assertEqual(upload_guard["renderedAtoms"], 0)

        render_cap = self.run_node(
            "const s=window.KANE3D_STUDIO;s.state.active_source='parametric';"
            "s.state.atoms=s.generateSampleStructure('hgte_166').atoms;"
            "const result=s.evaluateLocalScene({material:'HgTe/CdTe',topology:'sc_necked',n_uc:2,max_render_primitives:1});"
            "s.state.result=result;renderer=null;"
            "__resetArcCount();drawCanvasAtoms();const directArcs=__arcCount();const directCount=s.state.lastRenderedAtomCount;"
            "__resetArcCount();renderSceneOnce();const scheduledArcs=__arcCount();const scheduledCount=s.state.lastRenderedAtomCount;"
            "globalThis.THREE=window.THREE={SphereGeometry:function(){return {dispose(){}};},MeshPhongMaterial:function(){return {dispose(){}};},Mesh:function(g,m){return {geometry:g,material:m,position:{set(){}},scale:{setScalar(){}}};}};"
            "let threeRenders=0;renderer={getPixelRatio(){return 1;},setSize(){},render(){threeRenders++;}};scene={};"
            "camera={aspect:1,updateProjectionMatrix(){},position:{set(){}},lookAt(){}};"
            "atomGroup={children:[],userData:{},add(m){this.children.push(m);}};"
            "renderSceneOnce();const threeMeshes=atomGroup.children.length;const threeCount=s.state.lastRenderedAtomCount;"
            "renderer=null;scene=null;camera=null;atomGroup=null;delete globalThis.THREE;delete window.THREE;"
            "updateUi(result);return {directArcs,directCount,scheduledArcs,scheduledCount,threeMeshes,threeCount,threeRenders,metrics:document.getElementById('scene-metrics').innerHTML};"
        )["value"]
        for renderer_name in ("direct", "scheduled"):
            with self.subTest(renderer=renderer_name):
                self.assertEqual(render_cap[renderer_name + "Arcs"], 1)
                self.assertEqual(render_cap[renderer_name + "Count"], 1)
        self.assertEqual(render_cap["threeMeshes"], 1)
        self.assertEqual(render_cap["threeCount"], 1)
        self.assertEqual(render_cap["threeRenders"], 1)
        self.assertRegex(render_cap["metrics"], r"<b>1</b><span>Rendered atoms</span>")

        race = self.run_node(
            "const s=window.KANE3D_STUDIO;let releaseOld;const pending=[];"
            "serverless=false;s.state.serverless=false;s.state.upload=null;s.state.active_source='parametric';"
            "s.state.material='HgTe/CdTe';s.state.topology='sc_necked';"
            "s.state.atoms=s.generateSampleStructure('hgte_166').atoms;"
            "globalThis.fetch=(url,opts)=>{const body=JSON.parse(opts.body);"
            "if(body.active_source==='upload')return new Promise(resolve=>pending.push({body,resolve}));"
            "const result=evaluateLocalScene(body);return Promise.resolve({ok:true,status:200,json:async()=>result});};"
            "const file={name:'slow.xyz',size:40,text:async()=>'1\\nslow\\nHg 0 0 0\\n'};"
            "document.getElementById('upload-file').files=[file];"
            "document.getElementById('upload-file').dispatch('change');"
            "for(let i=0;i<10&&!pending.length;i++)await Promise.resolve();"
            "const inFlight={upload:s.state.upload,source:s.state.active_source,atoms:s.state.atoms.length,banner:document.getElementById('upload-error-banner').textContent};"
            "document.getElementById('render-input').value='1';"
            "document.getElementById('render-input').dispatch('input');"
            "await new Promise(r=>setTimeout(r,0));"
            "const beforeOld={upload:s.state.upload,source:s.state.active_source,atoms:s.state.atoms.length,banner:document.getElementById('upload-error-banner').textContent};"
            "pending[0].resolve({ok:true,status:200,json:async()=>evaluateLocalScene(pending[0].body)});"
            "await new Promise(r=>setTimeout(r,0));"
            "return {inFlight,beforeOld,after:{upload:s.state.upload,source:s.state.active_source,atoms:s.state.atoms.length,"
            "elements:s.state.atoms.map(a=>a.element),cap:s.state.result.params.max_render_primitives,banner:document.getElementById('upload-error-banner').textContent}};"
        )["value"]
        self.assertIsNone(race["inFlight"]["upload"])
        self.assertEqual(race["inFlight"]["source"], "parametric")
        self.assertIsNone(race["beforeOld"]["upload"])
        self.assertEqual(race["beforeOld"]["source"], "parametric")
        with self.subTest(async_upload_race="newer render-cap wins"):
            self.assertIsNone(race["after"]["upload"])
            self.assertEqual(race["after"]["source"], "parametric")
            self.assertEqual(race["after"]["cap"], 1)
            self.assertEqual(race["after"]["elements"], ["HgTe"])
            self.assertEqual(race["after"]["banner"], "")

        rejected_upload = self.run_node(
            "const s=window.KANE3D_STUDIO;serverless=false;s.state.serverless=false;s.state.upload=null;"
            "s.state.active_source='parametric';s.state.atoms=s.generateSampleStructure('hgte_166').atoms;"
            "globalThis.fetch=async()=>({ok:false,status:400,json:async()=>({ok:false,error:'bad upload'})});"
            "const file={name:'bad.xyz',size:20,text:async()=>'1\\nvalid\\nHg 0 0 0\\n'};"
            "document.getElementById('upload-file').files=[file];document.getElementById('upload-file').dispatch('change');"
            "await new Promise(r=>setTimeout(r,0));"
            "return {upload:s.state.upload,source:s.state.active_source,atoms:s.state.atoms.length,banner:document.getElementById('upload-error-banner').textContent};"
        )["value"]
        with self.subTest(async_upload_race="HTTP 400 retains state"):
            self.assertIsNone(rejected_upload["upload"])
            self.assertEqual(rejected_upload["source"], "parametric")
            self.assertEqual(rejected_upload["atoms"], 166)
            self.assertEqual(rejected_upload["banner"], "bad upload")

        staged_wire = self.run_node(
            "const s=window.KANE3D_STUDIO;serverless=false;s.state.serverless=false;s.state.upload=null;"
            "s.state.active_source='parametric';document.getElementById('diameter-input').value='3.4';"
            "let sentLen=0,sentKeys=[],sentCoreD='unset';"
            "globalThis.fetch=async(url,opts)=>{sentLen=new TextEncoder().encode(opts.body).length;"
            "const parsed=JSON.parse(opts.body);sentKeys=Object.keys(parsed);sentCoreD=parsed.core_diameter_nm;"
            "return {ok:true,status:200,json:async()=>evaluateLocalScene(parsed)};};"
            "const lines=['350','qd350'];for(let i=0;i<350;i++)lines.push('Hg '+(i*0.1).toFixed(3)+' 0 0');"
            "const content=lines.join('\\n')+'\\n';"
            "const f1={name:'qd350.xyz',size:content.length,text:async()=>content};"
            "document.getElementById('upload-file').files=[f1];document.getElementById('upload-file').dispatch('change');"
            "await new Promise(r=>setTimeout(r,20));"
            "const bigWire={contentLen:content.length,sentLen,hasStaged:sentKeys.includes('stagedUpload'),hasUploadObj:sentKeys.includes('upload'),sentCoreD:sentCoreD===undefined?null:sentCoreD,source:s.state.active_source};"
            "serverless=true;s.state.serverless=true;s.state.active_source='parametric';s.state.upload=null;"
            "const dimer='2\\ndimer\\nHg 0 0 0\\nTe 10 0 0\\n';"
            "const f2={name:'dimer.xyz',size:dimer.length,text:async()=>dimer};"
            "document.getElementById('upload-file').files=[f2];document.getElementById('upload-file').dispatch('change');"
            "await new Promise(r=>setTimeout(r,20));"
            "const effD=s.state.result.audit.effective_core_diameter_nm,boundD=s.state.result.geometry.bounding_diameter_nm;"
            "setBanner('upload-error-banner','keep hardware error');"
            "await evaluateAndRender(false);"
            "const bannerBool=document.getElementById('upload-error-banner').textContent;"
            "await evaluateAndRender({clearErrorBanner:false});"
            "const bannerObj=document.getElementById('upload-error-banner').textContent;"
            "return {bigWire,effD,boundD,bannerBool,bannerObj};"
        )["value"]
        with self.subTest(staged_upload_wire="clean payload and bounding diameter"):
            self.assertFalse(staged_wire["bigWire"]["hasStaged"])
            self.assertFalse(staged_wire["bigWire"]["hasUploadObj"])
            self.assertIsNone(staged_wire["bigWire"]["sentCoreD"])
            self.assertLess(staged_wire["bigWire"]["sentLen"], staged_wire["bigWire"]["contentLen"] + 2048)
            self.assertEqual(staged_wire["bigWire"]["source"], "upload")
            self.assertAlmostEqual(staged_wire["effD"], staged_wire["boundD"], places=8)
            self.assertEqual(staged_wire["bannerBool"], "keep hardware error")
            self.assertEqual(staged_wire["bannerObj"], "keep hardware error")

        perovskite = self.run_node(
            "const s=window.KANE3D_STUDIO;const input={material:'CsPbBr3',topology:'perovskite_pm3m',"
            "perovskite_n_uc:3,periodic_tiling:3,backend:'kane8_pw'};const standard=s.evaluateLocalScene(input);"
            "const minimal=s.clampWorkbench(input,{...s.TIER_LIMITS.cpu_minimal,device_id:'cpu',is_gpu_mounted:false,recommended_pw_solver:'kane8_pw'});"
            "return {standard:standard.audit,minimal:minimal.out};"
        )["value"]
        self.assertEqual(perovskite["standard"]["required_active_atoms_tiled"], 3645)
        self.assertEqual(perovskite["standard"]["tiled_cell_count"], 27)
        self.assertEqual(perovskite["minimal"]["periodic_tiling"], 2)
        self.assertEqual(5 * perovskite["minimal"]["perovskite_n_uc"] ** 3 * perovskite["minimal"]["periodic_tiling"] ** 3, 1080)
        python_standard_result = evaluate_studio_scene_and_audit(
            {"material": "CsPbBr3", "topology": "perovskite_pm3m", "perovskite_n_uc": 3, "periodic_tiling": 3, "compute_device": "cpu"},
            mock_gpus=(),
            override_host_params=(4, 16.0, 12.0),
        )
        python_standard = python_standard_result["audit"]
        python_minimal = evaluate_studio_scene_and_audit(
            {"material": "CsPbBr3", "topology": "perovskite_pm3m", "perovskite_n_uc": 3, "periodic_tiling": 3, "compute_device": "cpu"},
            mock_gpus=(),
            override_host_params=(1, 1, 1),
        )["audit"]
        with self.subTest(serverless_perovskite_tiling="python parity"):
            self.assertEqual(python_standard_result["limits"]["tier"], "cpu_standard")
            self.assertEqual(python_standard["required_active_atoms_tiled"], 3645)
            self.assertEqual(perovskite["standard"]["required_active_atoms_tiled"], python_standard["required_active_atoms_tiled"])
            self.assertEqual(perovskite["minimal"]["periodic_tiling"], python_minimal["periodic_tiling"])
            self.assertEqual(python_minimal["required_active_atoms_tiled"], 1080)

        init_race = self.run_node(
            "const s=window.KANE3D_STUDIO;for(const fn of __rafQueue.splice(0))fn(16);"
            "let resolveHw,resolveJson;let evalCalls=0;const evalMaterials=[];"
            "globalThis.fetch=(url,opts)=>{"
            "  if(url==='./api/hardware')return new Promise(r=>{resolveHw=r;});"
            "  evalCalls++;const body=JSON.parse(opts.body);evalMaterials.push(body.material);"
            "  return Promise.resolve({ok:true,status:200,json:async()=>evaluateLocalScene(body)});"
            "};"
            "serverless=false;s.state.serverless=false;s.state.hardware=null;s.state.active_source='parametric';"
            "document.getElementById('render-input').value='1800';"
            "s.state.material='HgTe/CdTe';s.state.topology='sc_necked';s.state.sampleId='hgte_166';s.state.lastRenderedAtomCount=0;"
            "const initPromise=initialize();"
            "document.getElementById('sample-select').value='cspbbr3_cube';"
            "document.getElementById('sample-select').dispatch('input');"
            "await new Promise(r=>setTimeout(r,10));"
            "const evalsBeforeHw=evalCalls;"
            "resolveHw({ok:true,status:200,headers:{get:()=>'application/json'},json:()=>new Promise(r=>{resolveJson=r;})});"
            "await new Promise(r=>setTimeout(r,10));"
            "if(resolveJson)resolveJson({ok:true,status:200,hardware:{device_id:'cuda:0',requested_device:'auto',is_gpu_mounted:true,cupy_available:true,detected_gpus:[{index:0,device_id:'cuda:0',name:'RTX 4090'}]},limits:s.TIER_LIMITS.gpu_workstation});"
            "const initRet=await initPromise;"
            "await new Promise(r=>setTimeout(r,10));"
            "for(const fn of __rafQueue.splice(0))fn(16);"
            "const deviceOptions=document.getElementById('device-select').options.map(o=>({value:o.value,text:o.textContent,disabled:o.disabled}));"
            "return {initRet,evalsBeforeHw,evalsAfterHw:evalCalls,evalMaterials,source:s.state.active_source,sampleId:s.state.sampleId,"
            "material:s.state.material,topology:s.state.topology,atoms:s.state.atoms.length,rendered:s.state.lastRenderedAtomCount||0,"
            "hardware:s.state.hardware,deviceOptions,banner:document.getElementById('upload-error-banner').textContent};"
        )["value"]
        with self.subTest(init_eval_seq="delayed live GPU hardware probe preserves sample and populates GPU"):
            self.assertFalse(init_race["initRet"])
            self.assertEqual(init_race["evalsBeforeHw"], 0)
            self.assertEqual(init_race["evalsAfterHw"], 1)
            self.assertEqual(init_race["evalMaterials"], ["CsPbBr3"])
            self.assertEqual(init_race["source"], "sample")
            self.assertEqual(init_race["sampleId"], "cspbbr3_cube")
            self.assertEqual(init_race["material"], "CsPbBr3")
            self.assertEqual(init_race["topology"], "perovskite_pm3m")
            self.assertEqual(init_race["atoms"], 135)
            self.assertEqual(init_race["rendered"], 135)
            self.assertIsNotNone(init_race["hardware"])
            self.assertEqual(init_race["hardware"]["device_id"], "cuda:0")
            self.assertTrue(init_race["hardware"]["is_gpu_mounted"])
            gpu_opts = [opt for opt in init_race["deviceOptions"] if opt["value"] == "cuda:0"]
            self.assertEqual(len(gpu_opts), 1)
            self.assertFalse(gpu_opts[0]["disabled"])
            self.assertIn("RTX 4090", gpu_opts[0]["text"])
            self.assertEqual(init_race["banner"], "")

        static_race = self.run_node(
            "const s=window.KANE3D_STUDIO;for(const fn of __rafQueue.splice(0))fn(16);"
            "let resolveHw;let evalFetches=0;"
            "globalThis.fetch=(url,opts)=>{"
            "  if(url==='./api/hardware')return new Promise(r=>{resolveHw=r;});"
            "  evalFetches++;return Promise.resolve({ok:false,status:501,headers:{get:()=>'text/html'},json:async()=>{throw new SyntaxError('Unsupported method');}});"
            "};"
            "serverless=false;s.state.serverless=false;s.state.upload=null;s.state.active_source='parametric';"
            "document.getElementById('render-input').value='1800';"
            "s.state.material='HgTe/CdTe';s.state.topology='sc_necked';s.state.sampleId='hgte_166';s.state.lastRenderedAtomCount=0;"
            "setBanner('upload-error-banner','');"
            "const init1=initialize();"
            "__dispatch('sample-select','input','cspbbr3_cube');"
            "await new Promise(r=>setTimeout(r,10));"
            "const evalsBefore404=evalFetches;"
            "resolveHw({ok:false,status:404,headers:{get:()=>'text/html'},json:async()=>{throw new SyntaxError('Not Found');}});"
            "const init1Ret=await init1;"
            "await new Promise(r=>setTimeout(r,10));"
            "for(const fn of __rafQueue.splice(0))fn(16);"
            "const sampleStage={initRet:init1Ret,evalsBefore404,evalFetches,serverless,stateServerless:s.state.serverless,"
            "source:s.state.active_source,sampleId:s.state.sampleId,atoms:s.state.atoms.length,rendered:s.state.lastRenderedAtomCount||0,"
            "banner:document.getElementById('upload-error-banner').textContent};"
            "__dispatch('sample-select','input','cdse_zns');"
            "await new Promise(r=>setTimeout(r,10));"
            "for(const fn of __rafQueue.splice(0))fn(16);"
            "const nextSample={evalFetches,source:s.state.active_source,sampleId:s.state.sampleId,atoms:s.state.atoms.length,"
            "rendered:s.state.lastRenderedAtomCount||0,banner:document.getElementById('upload-error-banner').textContent};"
            "serverless=false;s.state.serverless=false;s.state.upload=null;s.state.active_source='parametric';s.state.lastRenderedAtomCount=0;"
            "setBanner('upload-error-banner','');"
            "const init2=initialize();"
            "const f={name:'early.xyz',size:42,text:async()=>'2\\nearly\\nHg 0 0 0\\nTe 2.5 0 0\\n'};"
            "document.getElementById('upload-file').files=[f];document.getElementById('upload-file').dispatch('change');"
            "await new Promise(r=>setTimeout(r,10));"
            "resolveHw({ok:false,status:404,headers:{get:()=>'text/html'},json:async()=>{throw new SyntaxError('Not Found');}});"
            "const init2Ret=await init2;"
            "await new Promise(r=>setTimeout(r,10));"
            "for(const fn of __rafQueue.splice(0))fn(16);"
            "const uploadStage={initRet:init2Ret,evalFetches,serverless,stateServerless:s.state.serverless,"
            "source:s.state.active_source,uploadName:s.state.upload&&s.state.upload.filename,atoms:s.state.atoms.length,"
            "rendered:s.state.lastRenderedAtomCount||0,banner:document.getElementById('upload-error-banner').textContent};"
            "__dispatch('sample-select','input','cspbbr3_cube');"
            "await new Promise(r=>setTimeout(r,10));"
            "for(const fn of __rafQueue.splice(0))fn(16);"
            "const afterUploadSample={evalFetches,source:s.state.active_source,sampleId:s.state.sampleId,atoms:s.state.atoms.length,"
            "hasResult:!!(s.state.result&&s.state.result.ok),rendered:s.state.lastRenderedAtomCount||0,"
            "renderCap:s.state.result&&s.state.result.params&&s.state.result.params.max_render_primitives,"
            "renderInputVal:String(document.getElementById('render-input').value),"
            "banner:document.getElementById('upload-error-banner').textContent};"
            "return {sampleStage,nextSample,uploadStage,afterUploadSample};"
        )["value"]
        with self.subTest(static_http_race="delayed 404 with early sample selection avoids 501 and enters serverless"):
            self.assertFalse(static_race["sampleStage"]["initRet"])
            self.assertEqual(static_race["sampleStage"]["evalsBefore404"], 0)
            self.assertEqual(static_race["sampleStage"]["evalFetches"], 0)
            self.assertTrue(static_race["sampleStage"]["serverless"])
            self.assertTrue(static_race["sampleStage"]["stateServerless"])
            self.assertEqual(static_race["sampleStage"]["source"], "sample")
            self.assertEqual(static_race["sampleStage"]["sampleId"], "cspbbr3_cube")
            self.assertEqual(static_race["sampleStage"]["atoms"], 135)
            self.assertEqual(static_race["sampleStage"]["rendered"], 135)
            self.assertEqual(static_race["sampleStage"]["banner"], "")
            self.assertEqual(static_race["nextSample"]["evalFetches"], 0)
            self.assertEqual(static_race["nextSample"]["sampleId"], "cdse_zns")
            self.assertGreater(static_race["nextSample"]["atoms"], 166)
            self.assertGreater(static_race["nextSample"]["rendered"], 166)
            self.assertEqual(static_race["nextSample"]["banner"], "")
        with self.subTest(static_http_race="delayed 404 with early upload avoids 501 and renders cleanly"):
            self.assertFalse(static_race["uploadStage"]["initRet"])
            self.assertEqual(static_race["uploadStage"]["evalFetches"], 0)
            self.assertTrue(static_race["uploadStage"]["serverless"])
            self.assertTrue(static_race["uploadStage"]["stateServerless"])
            self.assertEqual(static_race["uploadStage"]["source"], "upload")
            self.assertEqual(static_race["uploadStage"]["uploadName"], "early.xyz")
            self.assertEqual(static_race["uploadStage"]["atoms"], 2)
            self.assertEqual(static_race["uploadStage"]["rendered"], 2)
            self.assertEqual(static_race["uploadStage"]["banner"], "")
            self.assertEqual(static_race["afterUploadSample"]["evalFetches"], 0)
            self.assertTrue(static_race["afterUploadSample"]["hasResult"])
            self.assertEqual(static_race["afterUploadSample"]["sampleId"], "cspbbr3_cube")
            self.assertEqual(static_race["afterUploadSample"]["atoms"], 135)
            self.assertEqual(static_race["afterUploadSample"]["rendered"], 135)
            self.assertEqual(static_race["afterUploadSample"]["renderCap"], 1800)
            self.assertEqual(static_race["afterUploadSample"]["renderInputVal"], "1800")
            self.assertEqual(static_race["afterUploadSample"]["banner"], "")

        for transport in ("live_gpu", "static_404"):
            rejection_cases = (
                ("malformed", "{name:'bad.xyz',size:25,text:async()=>'2\\ntruncated\\nHg 0 0 0\\n'}", "coordinate rows"),
                ("oversized", "{name:'huge.xyz',size:70000,text:async()=>'1\\nhuge\\nHg 0 0 0\\n'}", "64 KiB"),
                ("unreadable", "{name:'locked.xyz',size:24,text:async()=>{throw new Error('Disk read failed.');}}", "Disk read failed."),
            )
            if transport == "live_gpu":
                rejection_cases = rejection_cases + (
                    ("server_400", "{name:'srvbad.xyz',size:24,text:async()=>'1\\nsrv\\nHg 0 0 0\\n'}", "server rejected upload"),
                )
            for rej_name, file_js, expected_err in rejection_cases:
                if transport == "live_gpu":
                    fetch_js = (
                        "globalThis.fetch=(url,opts)=>{"
                        "  if(url==='./api/hardware')return new Promise(r=>{resolveHw=r;});"
                        "  evalCalls++;const body=JSON.parse(opts.body);evalBodies.push(body);"
                        "  if(body.filename==='srvbad.xyz')return Promise.resolve({ok:false,status:400,json:async()=>({ok:false,error:'server rejected upload'})});"
                        "  return Promise.resolve({ok:true,status:200,json:async()=>evaluateLocalScene(body)});"
                        "};"
                    )
                    resolve_hw_js = (
                        "resolveHw({ok:true,status:200,headers:{get:()=>'application/json'},"
                        "json:async()=>({ok:true,status:200,hardware:{device_id:'cuda:0',requested_device:'auto',"
                        "is_gpu_mounted:true,cupy_available:true,detected_gpus:[{index:0,device_id:'cuda:0',name:'RTX 4090'}]},"
                        "limits:s.TIER_LIMITS.gpu_workstation})});"
                    )
                else:
                    fetch_js = (
                        "globalThis.fetch=(url,opts)=>{"
                        "  if(url==='./api/hardware')return new Promise(r=>{resolveHw=r;});"
                        "  evalCalls++;return Promise.resolve({ok:false,status:501,headers:{get:()=>'text/html'},json:async()=>{throw new SyntaxError('Unsupported method');}});"
                        "};"
                    )
                    resolve_hw_js = (
                        "resolveHw({ok:false,status:404,headers:{get:()=>'text/html'},"
                        "json:async()=>{throw new SyntaxError('Not Found');}});"
                    )
                rej_res = self.run_node(
                    "const s=window.KANE3D_STUDIO;for(const fn of __rafQueue.splice(0))fn(16);"
                    "let resolveHw;let evalCalls=0;const evalBodies=[];"
                    + fetch_js +
                    "serverless=false;s.state.serverless=false;s.state.hardware=null;s.state.upload=null;"
                    "s.state.active_source='parametric';s.state.material='HgTe/CdTe';s.state.topology='sc_necked';"
                    "s.state.sampleId='hgte_166';s.state.lastRenderedAtomCount=0;s.state.result=null;"
                    "document.getElementById('render-input').value='1800';setBanner('upload-error-banner','');"
                    "const initPromise=initialize();"
                    "__dispatch('sample-select','input','cspbbr3_cube');"
                    "const f=" + file_js + ";"
                    "const up=document.getElementById('upload-file');up.value='C:\\\\fakepath\\\\'+f.name;up.files=[f];up.dispatch('change');"
                    "await new Promise(r=>setTimeout(r,15));"
                    "const evalsBeforeHw=evalCalls;"
                    + resolve_hw_js +
                    "const initRet=await initPromise;"
                    "await new Promise(r=>setTimeout(r,20));"
                    "for(const fn of __rafQueue.splice(0))fn(16);"
                    "const deviceOptions=document.getElementById('device-select').options.map(o=>({value:o.value,text:o.textContent,disabled:o.disabled}));"
                    "return {initRet,evalsBeforeHw,evalCalls,serverless,stateServerless:s.state.serverless,"
                    "source:s.state.active_source,sampleId:s.state.sampleId,material:s.state.material,topology:s.state.topology,"
                    "upload:s.state.upload,uploadInputVal:up.value,atoms:s.state.atoms.length,rendered:s.state.lastRenderedAtomCount||0,"
                    "hasResult:!!(s.state.result&&s.state.result.ok),deviceOptions,banner:document.getElementById('upload-error-banner').textContent};"
                )["value"]
                with self.subTest(delayed_probe_rejected_upload=f"{transport}:{rej_name}"):
                    self.assertFalse(rej_res["initRet"])
                    self.assertEqual(rej_res["evalsBeforeHw"], 0)
                    self.assertTrue(rej_res["hasResult"])
                    self.assertIsNone(rej_res["upload"])
                    self.assertEqual(rej_res["uploadInputVal"], "")
                    self.assertEqual(rej_res["source"], "sample")
                    self.assertEqual(rej_res["sampleId"], "cspbbr3_cube")
                    self.assertEqual(rej_res["material"], "CsPbBr3")
                    self.assertEqual(rej_res["topology"], "perovskite_pm3m")
                    self.assertEqual(rej_res["atoms"], 135)
                    self.assertEqual(rej_res["rendered"], 135)
                    self.assertIn(expected_err, rej_res["banner"])
                    if transport == "live_gpu":
                        self.assertFalse(rej_res["serverless"])
                        self.assertEqual(rej_res["evalCalls"], 2 if rej_name == "server_400" else 1)
                        gpu_opts = [opt for opt in rej_res["deviceOptions"] if opt["value"] == "cuda:0"]
                        self.assertEqual(len(gpu_opts), 1)
                        self.assertFalse(gpu_opts[0]["disabled"])
                        self.assertIn("RTX 4090", gpu_opts[0]["text"])
                    else:
                        self.assertTrue(rej_res["serverless"])
                        self.assertTrue(rej_res["stateServerless"])
                        self.assertEqual(rej_res["evalCalls"], 0)

        for init_transport, init_src in (("live_gpu", "sample"), ("static_404", "sample"), ("static_404", "parametric")):
            if init_transport == "live_gpu":
                fetch_js = (
                    "globalThis.fetch=(url,opts)=>{"
                    "  if(url==='./api/hardware')return new Promise(r=>{resolveHw=r;});"
                    "  evalCalls++;return Promise.resolve({ok:true,status:200,json:async()=>evaluateLocalScene(JSON.parse(opts.body))});"
                    "};"
                )
                resolve_hw_js = (
                    "resolveHw({ok:true,status:200,headers:{get:()=>'application/json'},"
                    "json:async()=>({ok:true,status:200,hardware:{device_id:'cuda:0',requested_device:'auto',"
                    "is_gpu_mounted:true,cupy_available:true,detected_gpus:[{index:0,device_id:'cuda:0',name:'RTX 4090'}]},"
                    "limits:s.TIER_LIMITS.gpu_workstation})});"
                )
            else:
                fetch_js = (
                    "globalThis.fetch=(url,opts)=>{"
                    "  if(url==='./api/hardware')return new Promise(r=>{resolveHw=r;});"
                    "  evalCalls++;return Promise.resolve({ok:false,status:501,headers:{get:()=>'text/html'},json:async()=>{throw new SyntaxError('Unsupported method');}});"
                    "};"
                )
                resolve_hw_js = (
                    "resolveHw({ok:false,status:404,headers:{get:()=>'text/html'},"
                    "json:async()=>{throw new SyntaxError('Not Found');}});"
                )
            imm_rej = self.run_node(
                "const s=window.KANE3D_STUDIO;for(const fn of __rafQueue.splice(0))fn(16);"
                "let resolveHw;let evalCalls=0;"
                + fetch_js +
                "serverless=false;s.state.serverless=false;s.state.hardware=null;s.state.upload=null;"
                "s.state.active_source=" + json.dumps(init_src) + ";s.state.material='HgTe/CdTe';s.state.topology='sc_necked';"
                "s.state.sampleId='hgte_166';s.state.lastRenderedAtomCount=0;s.state.result=null;"
                "document.getElementById('render-input').value='1800';setBanner('upload-error-banner','');"
                "const initPromise=initialize();"
                "const f={name:'broken.xyz',size:20,text:async()=>'2\\nbroken\\nHg 0 0 0\\n'};"
                "document.getElementById('upload-file').files=[f];document.getElementById('upload-file').dispatch('change');"
                "await new Promise(r=>setTimeout(r,15));"
                + resolve_hw_js +
                "await initPromise;await new Promise(r=>setTimeout(r,20));"
                "for(const fn of __rafQueue.splice(0))fn(16);"
                "return {evalCalls,serverless,source:s.state.active_source,atoms:s.state.atoms.length,"
                "rendered:s.state.lastRenderedAtomCount||0,hasResult:!!(s.state.result&&s.state.result.ok),"
                "banner:document.getElementById('upload-error-banner').textContent};"
            )["value"]
            with self.subTest(delayed_probe_immediate_rejected_upload=f"{init_transport}:{init_src}"):
                self.assertTrue(imm_rej["hasResult"])
                self.assertEqual(imm_rej["source"], init_src)
                if init_src == "sample":
                    self.assertEqual(imm_rej["atoms"], 166)
                    self.assertEqual(imm_rej["rendered"], 166)
                else:
                    self.assertGreater(imm_rej["atoms"], 0)
                    self.assertEqual(imm_rej["rendered"], imm_rej["atoms"])
                self.assertIn("coordinate rows", imm_rej["banner"])
                if init_transport == "static_404":
                    self.assertTrue(imm_rej["serverless"])
                    self.assertEqual(imm_rej["evalCalls"], 0)
                else:
                    self.assertFalse(imm_rej["serverless"])
                    self.assertEqual(imm_rej["evalCalls"], 1)

        init_race_err = self.run_node(
            "const s=window.KANE3D_STUDIO;let resolveHw;"
            "globalThis.fetch=(url,opts)=>{"
            "  if(url==='./api/hardware')return new Promise(r=>{resolveHw=r;});"
            "  const body=JSON.parse(opts.body);"
            "  return Promise.resolve({ok:true,status:200,json:async()=>evaluateLocalScene(body)});"
            "};"
            "serverless=false;s.state.serverless=false;s.state.upload=null;s.state.active_source='parametric';"
            "const initPromise=initialize();"
            "const f={name:'user.xyz',size:24,text:async()=>'1\\nu\\nHg 0 0 0\\n'};"
            "document.getElementById('upload-file').files=[f];"
            "document.getElementById('upload-file').dispatch('change');"
            "await new Promise(r=>setTimeout(r,10));"
            "resolveHw({ok:false,status:500,headers:{get:()=>'application/json'},json:async()=>({ok:false,error:'boom'})});"
            "const initRet=await initPromise;"
            "await new Promise(r=>setTimeout(r,10));"
            "return {initRet,source:s.state.active_source,uploadName:s.state.upload&&s.state.upload.filename,"
            "atoms:s.state.atoms.length,banner:document.getElementById('upload-error-banner').textContent};"
        )["value"]
        with self.subTest(init_eval_seq="delayed hardware error does not clobber upload"):
            self.assertFalse(init_race_err["initRet"])
            self.assertEqual(init_race_err["source"], "upload")
            self.assertEqual(init_race_err["uploadName"], "user.xyz")
            self.assertEqual(init_race_err["atoms"], 1)
            self.assertEqual(init_race_err["banner"], "")

        for case_name, mock_hw in (
            ("static_404", "{ok:false,status:404,headers:{get:()=>'text/html'},json:async()=>{throw new SyntaxError('Unexpected token <');}}"),
            ("static_405", "{ok:false,status:405,headers:{get:()=>'text/plain'},json:async()=>{throw new SyntaxError('Not Allowed');}}"),
            ("static_html_200", "{ok:true,status:200,headers:{get:()=>'text/html; charset=utf-8'},json:async()=>{throw new SyntaxError('Unexpected token <');}}"),
            ("backend_500", "{ok:false,status:500,headers:{get:()=>'application/json'},json:async()=>({ok:false,error:'Internal hardware error'})}"),
        ):
            eval_mock = (
                "{ok:false,status:404,headers:{get:()=>'text/html'},json:async()=>{throw new SyntaxError('Not Found');}}"
                if case_name.startswith("static_")
                else "{ok:true,status:200,json:async()=>evaluateLocalScene(JSON.parse(opts.body))}"
            )
            hw_res = self.run_node(
                "const s=window.KANE3D_STUDIO;for(const fn of __rafQueue.splice(0))fn(16);"
                "serverless=false;s.state.serverless=false;s.state.result=null;s.state.atoms=[];s.state.lastRenderedAtomCount=0;"
                "let evalFetches=0;setBanner('upload-error-banner','');"
                "globalThis.fetch=async(url,opts)=>{"
                "  if(url==='./api/hardware')return " + mock_hw + ";"
                "  evalFetches++;return " + eval_mock + ";"
                "};"
                "const ok=await initialize();"
                "for(const fn of __rafQueue.splice(0))fn(16);"
                "return {ok,evalFetches,serverless,stateServerless:s.state.serverless,statusText:document.getElementById('connection-status').textContent,"
                "banner:document.getElementById('upload-error-banner').textContent,hasResult:!!(s.state.result&&s.state.result.ok),"
                "rendered:s.state.lastRenderedAtomCount||0,atoms:(s.state.atoms||[]).length};"
            )["value"]
            with self.subTest(hardware_init_mode=case_name):
                self.assertTrue(hw_res["ok"])
                self.assertTrue(hw_res["hasResult"])
                self.assertGreater(hw_res["atoms"], 0)
                self.assertGreater(hw_res["rendered"], 0)
                if case_name == "backend_500":
                    self.assertFalse(hw_res["serverless"])
                    self.assertFalse(hw_res["stateServerless"])
                    self.assertEqual(hw_res["evalFetches"], 1)
                    self.assertIn("Internal hardware error", hw_res["banner"])
                else:
                    self.assertTrue(hw_res["serverless"])
                    self.assertTrue(hw_res["stateServerless"])
                    self.assertEqual(hw_res["evalFetches"], 0)
                    self.assertIn("Serverless Canvas preview", hw_res["statusText"])
                    self.assertEqual(hw_res["banner"], "")

        sample_restore = self.run_node(
            "const s=window.KANE3D_STUDIO;for(const fn of __rafQueue.splice(0))fn(16);"
            "serverless=true;s.state.serverless=true;document.getElementById('render-input').value='1800';"
            "__dispatch('sample-select','input','cdse_zns');"
            "await new Promise(r=>setTimeout(r,10));"
            "for(const fn of __rafQueue.splice(0))fn(16);"
            "const f={name:'u.xyz',size:24,text:async()=>'1\\nu\\nHg 0 0 0\\n'};"
            "document.getElementById('upload-file').files=[f];document.getElementById('upload-file').dispatch('change');"
            "await new Promise(r=>setTimeout(r,10));"
            "for(const fn of __rafQueue.splice(0))fn(16);"
            "const afterUpload={source:s.state.active_source,sampleId:s.state.sampleId,lastSampleId:s.state.lastSampleId,rendered:s.state.lastRenderedAtomCount||0};"
            "__dispatch('source-select','input','sample');"
            "await new Promise(r=>setTimeout(r,10));"
            "for(const fn of __rafQueue.splice(0))fn(16);"
            "const afterRestore={source:s.state.active_source,sampleId:s.state.sampleId,selectVal:document.getElementById('sample-select').value,"
            "material:s.state.material,topology:s.state.topology,atoms:s.state.atoms.length,rendered:s.state.lastRenderedAtomCount||0,banner:document.getElementById('upload-error-banner').textContent};"
            "__dispatch('render-input','input','25');"
            "await new Promise(r=>setTimeout(r,10));"
            "for(const fn of __rafQueue.splice(0))fn(16);"
            "const afterExplicitCap={atoms:s.state.atoms.length,rendered:s.state.lastRenderedAtomCount||0};"
            "document.getElementById('render-input').value='1800';"
            "s.state.sampleId='';s.state.lastSampleId='';document.getElementById('sample-select').value='parametric';"
            "__dispatch('source-select','input','sample');"
            "await new Promise(r=>setTimeout(r,10));"
            "for(const fn of __rafQueue.splice(0))fn(16);"
            "const afterFallback={source:s.state.active_source,sampleId:s.state.sampleId,selectVal:document.getElementById('sample-select').value,"
            "material:s.state.material,atoms:s.state.atoms.length,rendered:s.state.lastRenderedAtomCount||0,banner:document.getElementById('upload-error-banner').textContent};"
            "return {afterUpload,afterRestore,afterExplicitCap,afterFallback};"
        )["value"]
        with self.subTest(source_switch_after_upload="restores previous sample without throwing"):
            self.assertEqual(sample_restore["afterUpload"]["source"], "upload")
            self.assertEqual(sample_restore["afterUpload"]["sampleId"], "")
            self.assertEqual(sample_restore["afterUpload"]["lastSampleId"], "cdse_zns")
            self.assertEqual(sample_restore["afterUpload"]["rendered"], 1)
            self.assertEqual(sample_restore["afterRestore"]["source"], "sample")
            self.assertEqual(sample_restore["afterRestore"]["sampleId"], "cdse_zns")
            self.assertEqual(sample_restore["afterRestore"]["selectVal"], "cdse_zns")
            self.assertEqual(sample_restore["afterRestore"]["material"], "CdSe/ZnS")
            self.assertEqual(sample_restore["afterRestore"]["topology"], "single_qd")
            self.assertGreater(sample_restore["afterRestore"]["atoms"], 166)
            self.assertEqual(sample_restore["afterRestore"]["rendered"], sample_restore["afterRestore"]["atoms"])
            self.assertEqual(sample_restore["afterRestore"]["banner"], "")
            self.assertEqual(sample_restore["afterExplicitCap"]["rendered"], 25)
        with self.subTest(source_switch_after_upload="falls back to default hgte_166 if no prior sample"):
            self.assertEqual(sample_restore["afterFallback"]["source"], "sample")
            self.assertEqual(sample_restore["afterFallback"]["sampleId"], "hgte_166")
            self.assertEqual(sample_restore["afterFallback"]["selectVal"], "hgte_166")
            self.assertEqual(sample_restore["afterFallback"]["material"], "HgTe/CdTe")
            self.assertEqual(sample_restore["afterFallback"]["atoms"], 166)
            self.assertEqual(sample_restore["afterFallback"]["rendered"], 166)
            self.assertEqual(sample_restore["afterFallback"]["banner"], "")

        gpu_mock = (
            GPUDeviceInfo(
                index=0,
                device_id="cuda:0",
                name="RTX 4090",
                vram_total_gb=24.0,
                vram_free_gb=22.0,
                compute_capability="8.9",
                probe_source="cupy",
            ),
        )
        for tier_label, tier_mock_gpus, expected_tier, expected_tier_max in (
            ("cpu_standard", (), "cpu_standard", 4000),
            ("gpu_workstation", gpu_mock, "gpu_workstation", 25000),
        ):
            recorded_requests = []

            class _LiveGovernorHandler(BaseHTTPRequestHandler):
                def log_message(self, format, *args):
                    return

                def _send_json(self, code: int, payload: dict):
                    raw = json.dumps(payload).encode("utf-8")
                    self.send_response(code)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)

                def do_GET(self):
                    if self.path == "/api/hardware":
                        res = evaluate_studio_scene_and_audit(
                            {"material": "HgTe/CdTe", "topology": "sc_necked", "compute_device": "auto"},
                            mock_gpus=tier_mock_gpus,
                            override_host_params=(4, 16.0, 12.0),
                        )
                        self._send_json(200, {"ok": True, "hardware": res["hardware"], "limits": res["limits"]})
                        return
                    self._send_json(404, {"ok": False, "error": "not found"})

                def do_POST(self):
                    if self.path == "/api/evaluate":
                        length = int(self.headers.get("Content-Length", "0"))
                        req = json.loads(self.rfile.read(length).decode("utf-8"))
                        recorded_requests.append(req)
                        res = evaluate_studio_scene_and_audit(
                            req,
                            mock_gpus=tier_mock_gpus,
                            override_host_params=(4, 16.0, 12.0),
                        )
                        self._send_json(200, res)
                        return
                    self._send_json(404, {"ok": False, "error": "not found"})

            live_server = HTTPServer(("127.0.0.1", 0), _LiveGovernorHandler)
            live_thread = threading.Thread(target=live_server.serve_forever, daemon=True)
            live_thread.start()
            try:
                base_url = f"http://127.0.0.1:{live_server.server_address[1]}"
                live_cap = self.run_node(
                    "const s=window.KANE3D_STUDIO;for(const fn of __rafQueue.splice(0))fn(16);"
                    f"const baseUrl={json.dumps(base_url)};"
                    "const sentCaps=[];let activeFetches=0;"
                    "const waitIdle=async()=>{for(let i=0;i<100;i++){await new Promise(r=>setTimeout(r,5));if(activeFetches===0&&__rafQueue.length>0)break;}for(const fn of __rafQueue.splice(0))fn(16);};"
                    "globalThis.fetch=async(url,opts)=>{"
                    "  if(opts&&opts.body)sentCaps.push(JSON.parse(opts.body).max_render_primitives);"
                    "  activeFetches++;try{const resp=await __hostFetch(baseUrl+url.replace(/^\\.\\//,'/'),opts);const raw=await resp.text();return {ok:resp.ok,status:resp.status,headers:resp.headers,json:async()=>JSON.parse(raw)};}finally{activeFetches--;}"
                    "};"
                    "serverless=false;s.state.serverless=false;s.state.upload=null;s.state.active_source='parametric';"
                    "document.getElementById('render-input').value='1800';"
                    "await initialize();"
                    "await waitIdle();"
                    "const initial={serverless,tier:s.state.limits.tier,limitMax:s.state.limits.max_render_primitives,"
                    "stateCap:s.state.max_render_primitives,inputVal:String(document.getElementById('render-input').value),"
                    "inputMax:String(document.getElementById('render-input').max),paramCap:s.state.result.params.max_render_primitives};"
                    "__dispatch('sample-select','input','cspbbr3_cube');"
                    "await waitIdle();"
                    "const f2={name:'tiny.xyz',size:36,text:async()=>'2\\ntiny\\nHg 0 0 0\\nTe 2.5 0 0\\n'};"
                    "document.getElementById('upload-file').files=[f2];"
                    "document.getElementById('upload-file').dispatch('change');"
                    "await waitIdle();"
                    "const afterUpload={atoms:s.state.atoms.length,rendered:s.state.lastRenderedAtomCount||0,"
                    "respCap:s.state.result.params.max_render_primitives,auditCap:s.state.result.audit.max_render_primitives,"
                    "stateCap:s.state.max_render_primitives,inputVal:String(document.getElementById('render-input').value)};"
                    "const idxBeforeSource=sentCaps.length;"
                    "__dispatch('source-select','input','sample');"
                    "await waitIdle();"
                    "const afterSourceRestore={sentCap:sentCaps[idxBeforeSource],sampleId:s.state.sampleId,"
                    "atoms:s.state.atoms.length,rendered:s.state.lastRenderedAtomCount||0,"
                    "inputVal:String(document.getElementById('render-input').value)};"
                    "document.getElementById('upload-file').files=[f2];"
                    "document.getElementById('upload-file').dispatch('change');"
                    "await waitIdle();"
                    "const idxBeforeSample=sentCaps.length;"
                    "__dispatch('sample-select','input','cspbbr3_cube');"
                    "await waitIdle();"
                    "const afterSampleRestore={sentCap:sentCaps[idxBeforeSample],sampleId:s.state.sampleId,"
                    "atoms:s.state.atoms.length,rendered:s.state.lastRenderedAtomCount||0,"
                    "inputVal:String(document.getElementById('render-input').value)};"
                    "__dispatch('render-input','input','25');"
                    "await waitIdle();"
                    "const afterCustom25={atoms:s.state.atoms.length,rendered:s.state.lastRenderedAtomCount||0,"
                    "inputVal:String(document.getElementById('render-input').value)};"
                    "document.getElementById('upload-file').files=[f2];"
                    "document.getElementById('upload-file').dispatch('change');"
                    "await waitIdle();"
                    "const afterCustomUpload={rendered:s.state.lastRenderedAtomCount||0,"
                    "respCap:s.state.result.params.max_render_primitives,"
                    "inputVal:String(document.getElementById('render-input').value)};"
                    "const idxBeforeCustomRestore=sentCaps.length;"
                    "__dispatch('sample-select','input','cspbbr3_cube');"
                    "await waitIdle();"
                    "const afterCustomRestore={sentCap:sentCaps[idxBeforeCustomRestore],"
                    "atoms:s.state.atoms.length,rendered:s.state.lastRenderedAtomCount||0,"
                    "inputVal:String(document.getElementById('render-input').value)};"
                    "return {initial,afterUpload,afterSourceRestore,afterSampleRestore,afterCustom25,afterCustomUpload,afterCustomRestore};"
                )["value"]
            finally:
                live_server.shutdown()
                live_server.server_close()
                live_thread.join(timeout=10)
            with self.subTest(live_api_render_cap_preservation=tier_label):
                self.assertFalse(live_cap["initial"]["serverless"])
                self.assertEqual(live_cap["initial"]["tier"], expected_tier)
                self.assertEqual(live_cap["initial"]["limitMax"], expected_tier_max)
                self.assertEqual(live_cap["initial"]["stateCap"], 1800)
                self.assertEqual(live_cap["initial"]["inputVal"], "1800")
                self.assertEqual(live_cap["initial"]["inputMax"], str(expected_tier_max))
                self.assertEqual(live_cap["afterUpload"]["atoms"], 2)
                self.assertEqual(live_cap["afterUpload"]["rendered"], 2)
                self.assertEqual(live_cap["afterUpload"]["respCap"], 2)
                self.assertEqual(live_cap["afterUpload"]["auditCap"], 2)
                self.assertEqual(live_cap["afterUpload"]["stateCap"], 1800)
                self.assertEqual(live_cap["afterUpload"]["inputVal"], "1800")
                self.assertEqual(live_cap["afterSourceRestore"]["sentCap"], 1800)
                self.assertEqual(live_cap["afterSourceRestore"]["sampleId"], "cspbbr3_cube")
                self.assertEqual(live_cap["afterSourceRestore"]["atoms"], 135)
                self.assertEqual(live_cap["afterSourceRestore"]["rendered"], 135)
                self.assertEqual(live_cap["afterSourceRestore"]["inputVal"], "1800")
                self.assertEqual(live_cap["afterSampleRestore"]["sentCap"], 1800)
                self.assertEqual(live_cap["afterSampleRestore"]["sampleId"], "cspbbr3_cube")
                self.assertEqual(live_cap["afterSampleRestore"]["atoms"], 135)
                self.assertEqual(live_cap["afterSampleRestore"]["rendered"], 135)
                self.assertEqual(live_cap["afterSampleRestore"]["inputVal"], "1800")
                self.assertEqual(live_cap["afterCustom25"]["atoms"], 135)
                self.assertEqual(live_cap["afterCustom25"]["rendered"], 25)
                self.assertEqual(live_cap["afterCustom25"]["inputVal"], "25")
                self.assertEqual(live_cap["afterCustomUpload"]["rendered"], 2)
                self.assertEqual(live_cap["afterCustomUpload"]["respCap"], 2)
                self.assertEqual(live_cap["afterCustomUpload"]["inputVal"], "25")
                self.assertEqual(live_cap["afterCustomRestore"]["sentCap"], 25)
                self.assertEqual(live_cap["afterCustomRestore"]["atoms"], 135)
                self.assertEqual(live_cap["afterCustomRestore"]["rendered"], 25)
                self.assertEqual(live_cap["afterCustomRestore"]["inputVal"], "25")
                self.assertGreaterEqual(len(recorded_requests), 8)

        options = self.run_node(
            "const s=window.KANE3D_STUDIO;"
            "const init=[...document.getElementById('topology-select').options].map(o=>[o.value,o.disabled]);"
            "document.getElementById('sample-select').value='cspbbr3_cube';"
            "document.getElementById('sample-select').dispatch('input');"
            "const sampleCs=[...document.getElementById('topology-select').options].map(o=>[o.value,o.disabled]);"
            "s.state.material='HgTe/CdTe';s.state.topology='sc_necked';s.syncTopologyOptions();"
            "const hg=[...document.getElementById('topology-select').options].map(o=>[o.value,o.disabled]);"
            "s.state.material='CsPbBr3';s.state.topology='perovskite_pm3m';s.syncTopologyOptions();"
            "const cs=[...document.getElementById('topology-select').options].map(o=>[o.value,o.disabled]);return {init,sampleCs,hg,cs};"
        )["value"]
        for label, entries in options.items():
            self.assertEqual(len(entries), 7)
            for topology, disabled in entries:
                with self.subTest(topology_options=label, topology=topology):
                    self.assertEqual(disabled, (topology == "perovskite_pm3m") == (label in ("init", "hg")))

    def test_static_web_app_checker_passes_with_zero_issues(self):
        self.assertTrue(CHECKER.is_file(), f"Missing release checker: {CHECKER}")
        proc = subprocess.run(
            [sys.executable, str(CHECKER), str(HTML)],
            cwd=ROOT,
            text=True,
            capture_output=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertEqual(proc.stdout.strip(), "OK: no issues found.")
        with tempfile.TemporaryDirectory() as temporary:
            broken = Path(temporary) / "broken.html"
            broken.write_text(
                '<!doctype html><html><head><meta charset="utf-8"></head><body>'
                '<button id="run" onclick="missingStudioFunction()">Run</button>'
                '<script>fetch("./api/not-a-studio-endpoint")</script></body></html>',
                encoding="utf-8",
            )
            invalid = subprocess.run(
                [sys.executable, str(CHECKER), str(broken)],
                cwd=ROOT,
                text=True,
                capture_output=True,
                timeout=60,
                check=False,
            )
            self.assertNotEqual(invalid.returncode, 0, "Checker accepted a deliberately broken Studio page")
            missing_id_html = HTML.read_text(encoding="utf-8").replace(
                'byId("yaml-output")', 'byId("nonexistent-studio-id")', 1
            )
            missing_id = Path(temporary) / "missing_id.html"
            missing_id.write_text(missing_id_html, encoding="utf-8")
            bad_id = subprocess.run(
                [sys.executable, str(CHECKER), str(missing_id)],
                cwd=ROOT,
                text=True,
                capture_output=True,
                timeout=60,
                check=False,
            )
            self.assertNotEqual(bad_id.returncode, 0, "Checker failed to catch missing byId() DOM target")
            self.assertIn("nonexistent-studio-id", bad_id.stdout)

    def test_embargo_scan_and_readme_test_count_parity(self):
        roots = (
            ROOT / "src",
            ROOT / "tests",
            ROOT / "CHANGELOG.md",
            ROOT / "CITATION.cff",
            ROOT / ".zenodo.json",
            CHECKER,
        )
        hits = []
        for root in roots:
            paths = root.rglob("*") if root.is_dir() else (root,)
            for path in paths:
                if not path.is_file() or "__pycache__" in path.parts or ".git" in path.parts:
                    continue
                try:
                    text = path.read_text(encoding="utf-8")
                except (UnicodeDecodeError, OSError):
                    continue
                for token in EMBARGO_TOKENS:
                    if token.casefold() in text.casefold():
                        hits.append(f"{path.relative_to(ROOT)}:{text.casefold().count(token.casefold())}")
                for match in EMBARGO_PATTERN.finditer(text):
                    hits.append(f"{path.relative_to(ROOT)}:{text.count(chr(10), 0, match.start()) + 1}")
        self.assertEqual(hits, [], "Release scan found unreviewed identifiers: " + ", ".join(hits[:20]))

        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider"],
            cwd=ROOT,
            text=True,
            capture_output=True,
            timeout=180,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        collected = re.search(r"(\d+) tests? collected", proc.stdout)
        self.assertIsNotNone(collected, proc.stdout[-2000:])
        self.assertGreaterEqual(int(collected.group(1)), 1500)


if __name__ == "__main__":
    unittest.main()
