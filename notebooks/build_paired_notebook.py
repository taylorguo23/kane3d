"""Write the portable paired-column tutorial for the release wheel."""
import argparse
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
import nbformat as nb

def build(wheel, target, *, colab=False):
    digest = sha256(wheel.read_bytes()).hexdigest()
    with ZipFile(wheel) as z:
        if z.testzip() or "kane3d/discovery/runner/portable.py" not in z.namelist():
            raise ValueError("Expected the complete paired-column wheel")
    cells = []
    def md(content):
        cells.append(nb.v4.new_markdown_cell(content.strip()))
    def code(content):
        cells.append(nb.v4.new_code_cell(content.strip()))
    md(r"""
# Kane3D | Where does a parity contrast come from?

## Goal

Compare two 2 × 2 × 6 PbSe columns at 77 K with the same disorder, contact model, and voltage profile. The odd step reverses the signs of two hopping columns in a four-valley model. The classical network keeps the same magnitudes. We will check the input hashes, integrated transmission and current balance before taking a ratio.

This example uses a simulated array. It cannot establish experimental detectability or out-of-sample prediction. The optional reduced screen checks the accelerator and restart path separately.
""")
    md("""
## Setup

Use Python 3.11 or newer with NumPy 2+, SciPy 1.14+, threadpoolctl, PyYAML, Matplotlib and IPython. On Windows also install psutil. Put the release wheel in the working directory or specify its path below. On Colab, use the file upload prompt if needed. Only the selected wheel is installed into the new working directory. No Drive mount is used.

A CPU suffices for the physical calculation. On a GPU runtime the screening step also needs CuPy built for its CUDA version. Export the results and disconnect a paid runtime when finished.
""")
    code(f"""from pathlib import Path
import os, sys, subprocess, hashlib, json, tempfile, importlib.util
from zipfile import ZipFile

wheel = Path({wheel.name!r}).resolve()
expected_sha256 = {digest!r}
in_colab = "google.colab" in sys.modules
if not wheel.exists() and in_colab:
    from google.colab import files
    files.upload()
if not wheel.is_file() or hashlib.sha256(wheel.read_bytes()).hexdigest() != expected_sha256:
    raise ValueError("Missing wheel or SHA-256 mismatch. Check the release manifest.")
print("Verified", wheel.name, expected_sha256)
work = Path(tempfile.mkdtemp(prefix="kane3d-pair-", dir=Path.cwd()))
print("Results", work.name)""")
    code(f"""import importlib.metadata as metadata
if any(k == 'kane3d' or k.startswith('kane3d.') for k in sys.modules):
    raise RuntimeError("Restart the kernel before verifying a different or previously loaded wheel")
target = work / "installed"
# The wheel is pure Python. Verify paths and hashes before importing it.
with ZipFile(wheel) as z:
    if z.testzip() is not None:
        raise ValueError("Wheel CRC failure")
    for entry in z.namelist():
        if not (target / entry).resolve().is_relative_to(target):
            raise ValueError("Invalid wheel path")
    z.extractall(target)
sys.path.insert(0, str(target))
from kane3d.discovery.runner.portable import installed_wheel, run_screen
info = installed_wheel(wheel, expected_sha256)
assert Path(info["package_path"]).resolve() == (target / "kane3d").resolve()
assert info["version"] == {wheel.name.split("-")[1]!r}
# Keep the path check and omit the local account path from the portable archive.
info.pop("package_path")
print(info)""")
    md("""
## Step 1 · Test the selected hardware and restart

The two-mode screen approximates reinjection through a series rule. Its incident flux check runs before reinjection. The full calculation below resolves eight modes per dot and floats the probes at every energy. GPU and CPU agreement for the reduced model alone would leave the validity of the reduction open.
""")
    code("""import platform
tier = "cpu-ci"
if in_colab or os.environ.get("KANE3D_NOTEBOOK_CUDA") == "1":
    if importlib.util.find_spec("cupy") and __import__("shutil").which("nvidia-smi"):
        from kane3d.discovery.runner.tier_router import auto_detect_tier
        tier = auto_detect_tier()
        if tier == "cpu-ci":
            raise RuntimeError("CUDA not available to CuPy. Inspect the runtime or select a CPU kernel.")
    elif __import__("shutil").which("nvidia-smi"):
        raise RuntimeError("Install the matching CuPy package or select a CPU kernel.")
print(platform.python_version(), "Precision tier", tier)
spec = dict(tier=tier, wheel_info=info, n=256, batch=128, lz=10)
resume = work / "restart"
first = run_screen(resume, **spec, stop_after=2)
assert not first["complete"] and first["written"] == 2
print("Stopped after two complete checkpoints.")""")
    code("""def read(path):
    return json.loads(path.read_text(encoding="utf8"))
continued = run_screen(resume, **spec)
reference = run_screen(work / "uninterrupted", **spec)
assert continued["complete"] and continued["reused"] == 2
assert len(continued["batches"]) == len(reference["batches"]) == 8
for row in reference["batches"]:
    reports = [read(folder / row["name"])["result"] for folder in (resume, work / "uninterrupted")]
    for item in reports:
        item.pop("performance")
    assert reports[0] == reports[1]
assert read(resume / "contract.json")["wheel_sha256"] == expected_sha256
print("All 1,024 reduced outputs reproduced.", read(resume / "contract.json")["hardware"])""")
    md(r"""
## Step 2 · Float the probes and integrate over energy

At fixed electrostatic profile $\phi(V)$ the reported conductance is
$G_Q/G_0=\int dE\, \mathcal T(E;\phi)(-\partial f/\partial E)$ including the model spin weight.
The secant current uses a separate occupation window $f_L-f_R$. Neither quantity equals the general differential conductance at finite bias. Here $V=40$ mV. Each adaptive grid checks both moments.

The paired example seeds PCG64 directly. To follow an A2 discovery screen, use `stream="discover"` in the next cell and the same sample dimensions, seed and controls. That stream uses a structural hash and interleaves normal and uniform draws. Check the odd Hamiltonian digest against the screen before comparing values.
""")
    code("""import numpy as np
from kane3d.discovery.paired import write_example
out = work / "full_pair"
pair = write_example(out, lz=6, seed=101, paths=True)
print("Structural stream", pair["disorder_stream"])
assert pair["pair"]["accepted"] and pair["pair"]["classical_passed"]
assert pair["even"]["matched_inputs_sha256"] == pair["odd"]["matched_inputs_sha256"]
spectra = {}
for key in ("even", "odd"):
    row = pair[key]
    file = out / (key + ".npz")
    assert hashlib.sha256(file.read_bytes()).hexdigest() == row["spectrum_sha256"]
    with np.load(file) as z:
        spectra[key] = dict(z)
    assert max(row["residuals"].values()) < 1.e-10
    assert row["grid_agreement"] and row["cross_solver"]["passed"]
    np.testing.assert_allclose(sum(spectra[key]["contributions_G0"][:, 0]), row["G_Q_G0"],
                               rtol=1.e-11, atol=0.)
    print(key, "G_Q/G0", row["G_Q_G0"], "G_C/G0", row["G_C_G0"],
          "J_Q in A/cm²", row["signed_J_Q_A_cm2"], "grid drift", row["max_final_relative_grid_drift"])
print("Classical difference", pair["pair"]["classical_difference_G0"])""")
    md(r"""
## Step 3 · Inspect the raw signal and the reporting floor

The left plot accumulates the raw weighted contributions below each energy. The right plot varies the common reporting floor $g$ in $S=(G_C/G_0+g)/(G_Q/G_0+g)$. A plateau at very low $g$ gives the unfloored limit. The imposed floor has no instrument calibration.
""")
    code("""import matplotlib.pyplot as plt
from IPython.display import Image, display
colors = {"even": "#175f83", "odd": "#ae4c19"}
fig, (a,b) = plt.subplots(1, 2, figsize=(9, 3.6), constrained_layout=True)
g = np.logspace(-13,-8,121)
suppression = {}
for key,style in zip(("even","odd"),("-","--")):
    row, z = pair[key], spectra[key]
    e = (z["energy_eV"] - row["config"]["fermi_energy_eV"])*1000
    order = np.argsort(e)
    a.step(e[order], np.cumsum(z["contributions_G0"][order,0]), where="post",
           color=colors[key], ls=style, lw=2, label=key.title())
    suppression[key] = (row["G_C_G0"] + g) / (row["G_Q_G0"] + g)
a.axhline(1.e-10, ls=":", color=".3", label="Default floor")
a.set(xlim=(-20,235), ylim=(1.e-14,1.e-6), yscale="log", xlabel=r"$E-E_F$ (meV)",
      ylabel=r"Cumulative $G_Q/G_0$", title="Thermal contribution")
a.legend(frameon=False)
b.loglog(g, suppression["odd"]/suppression["even"], lw=2, color="#335c49")
b.axvline(1.e-10,ls=":",color=".3")
b.set(xlabel=r"Reporting floor $g$ in units of $G_0$", ylabel=r"$S_{odd}/S_{even}$", title="Sensitivity to the floor")
for ax in (a,b):
    ax.spines[["right","top"]].set_visible(False)
    ax.grid(axis="y",color=".93")
fig.savefig(work/"pair.pdf")
fig.savefig(work/"pair.png",dpi=160)
plt.close(fig)
display(Image(filename=str(work/"pair.png")))""")
    md(r"""
## Step 4 · Which reservoirs carry the transmitted weight?

At a fixed energy each coherent block contributes a positive transmission between terminals. After a dephasing event we use the floating-probe equations to sum subsequent visits. A transmitted contribution can avoid both reservoir families, visit only the symmetric family, visit only the shared family, or visit both.

The horizontal axis shows a fraction of the row's total conductance. The odd and even totals can differ greatly. An encounter with a shared reservoir is a property of this model. The calculation does not count microscopic valley flips.
""")
    code("""fig, ax = plt.subplots(figsize=(8, 2.8), constrained_layout=True)
labels = ["Direct", "Symmetric only", "Shared only", "Both"]
palette = ["#18496b", "#4b9384", "#a473bf", "#df8236"]
for i, key in enumerate(("even", "odd")):
    rec = pair[key]["probe_paths"]
    assert rec["classes"] == ["direct", "symmetric_only", "shared_only", "both"]
    path = out / rec["archive"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == rec["sha256"]
    with np.load(path) as parts:
        np.testing.assert_array_equal(parts["energy_eV"], spectra[key]["energy_eV"])
        np.testing.assert_allclose(parts["weights"].sum(axis=1), spectra[key]["transmission"],
                                   rtol=1.e-8, atol=1.e-20)
    shares = np.array(rec["thermal"]["fractions"])
    np.testing.assert_allclose(shares.sum(), 1.)
    print(key, "fractions", np.round(shares, 7), "conditional mean visits",
          np.round(rec["thermal"]["mean_visits"], 5))
    for j, value in enumerate(shares):
        ax.barh(1-i, 100*value, left=100*shares[:j].sum(), height=.53,
                color=palette[j], label=labels[j] if i==0 else None)
ax.set(xlim=(0, 100), yticks=[1, 0], yticklabels=["Even", "Odd"],
       xlabel="Share of thermal conductance (%)")
ax.spines[["top","right","left"]].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.01), ncol=4, frameon=False)
fig.savefig(work/"reservoirs.pdf")
fig.savefig(work/"reservoirs.png", dpi=160)
plt.close(fig)
display(Image(filename=str(work/"reservoirs.png")))""")
    md("""
## Step 5 · Check the optical selection rule on the HgTe body diagonal

This separate example uses compact six-state projections from the HgTe array. It tests a directional limit of the direct gap and a polarization tensor, independently of the transport model. The circular markers in the top panel come from diagonalizing the matrices. The solid line is the symmetry prediction. The bottom panel shows fractions of the total transition strength. The vertical guide marks [111]. The diamond at [100] averages the degenerate initial pair.
""")
    code("""from kane3d.observables.gamma import gamma_response, save_gamma_example
ray = gamma_response(2.5, (1.,1.,1.))
u = np.ones(3) / np.sqrt(3.)
R = np.array(ray["normalized_tensor"])
assert ray["passed"] and abs(u @ R @ u) < 1.e-6
print("Directional gap slope (meV per reciprocal unit)", 1000 * ray["gap_slope_eV"])
print("Polarization tensor eigenvalues", np.linalg.eigvalsh(R))
save_gamma_example(ray, work/"gamma")
display(Image(filename=str(work/"gamma"/"meridian.png")))""")
    md("""
## Checks and next steps

One pair checks a numerical example. Change the material to PbS in a fresh directory, or use the release validation scripts to assess independent paired disorder realizations. Keep both parities together, report every failed solve, and sum the currents of parallel columns before taking a device ratio.

The archive contains the numerical inputs, execution contract, reduced results, paired spectra, reservoir contributions, checks and figures. It excludes the installed package. The wheel hash identifies that package. Download before disconnecting the runtime.
""")
    code("""import zipfile
archive = work / "Kane3D-paired-results.zip"
with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as bundle:
    for p in sorted(work.rglob("*")):
        if p.is_file() and p != archive and not p.is_relative_to(target):
            bundle.write(p,p.relative_to(work).as_posix())
print(archive.relative_to(work.parent), hashlib.sha256(archive.read_bytes()).hexdigest())
if in_colab:
    from google.colab import files
    files.download(str(archive))""")
    doc = nb.v4.new_notebook(cells=cells,metadata={"kernelspec": {
        "name":"python3","display_name":"Python 3","language":"python"}})
    if colab:
        doc.metadata.update(accelerator="GPU",colab={"gpuType":"A100","provenance":[]})
    for index,cell in enumerate(doc.cells):
        cell.id = f"kane3d-pair-{index:02d}"
    nb.validate(doc)
    nb.write(doc, target)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("wheel", type=Path)
    ap.add_argument("target",type=Path)
    ap.add_argument("--colab",action="store_true")
    opt=ap.parse_args()
    build(opt.wheel,opt.target,colab=opt.colab)
