# Explore a quantum dot in Studio

From an environment with [Kane3D installed](installation.md), start the local server.

```console
python -m kane3d studio --device cpu
```

Studio opens in a browser with WebGL 2. The default address is [127.0.0.1:8502](http://127.0.0.1:8502). If the tab does not open, follow the URL printed in the terminal. Keep the terminal open while you work. Press **Ctrl+C** there to stop the server. To use another port, run `python -m kane3d studio --port 8510 --no-browser` and open the printed address.

## 1. Inspect a periodic array

Choose **3D Studio & Upload** and select **3D Periodic Necked QDSL** under **Nanostructure Architecture**. QDSL stands for quantum-dot superlattice. Set the material to HgTe/CdTe, the dot diameter to 2.60 nm and the neck diameter to 1.20 nm. Select **Darkroom** under **Studio Lighting Rig** to match this image.

![Studio controls and a two-by-two-by-two array of necked HgTe/CdTe dots](assets/studio-periodic.png)

- Drag to orbit, scroll to zoom and right-drag to pan. **Iso**, **Top** and **Front** restore fixed views.
- Vary **Periodic Tiling** to see how one cell repeats. The repeated display does not prove convergence with respect to the cell size or the number of sampled wave vectors.
- Reduce **Neck Diameter** and inspect the interface between adjacent dots. The legend distinguishes core, shell, surface, neck and trap sites.
- Choose **Export 4K PNG** to save the viewport. Record your preset, parameters and Kane3D version separately.

For your own coordinates, try **Sample XYZ QD** before dropping a structure in the upload area. Check the species and geometry in the rendered scene before interpreting a preview.

## 2. Read a fast audit

Switch to **2-Anion Core/Shell QD + Eshelby Strain**. With the CdSe/ZnS defaults, click **Run Fast kane3d Audit** and scroll below the viewport. Look for **Live Backend**.

![CdSe/ZnS dot and its live fast audit showing a bulk material gap and an archived confined reference](assets/studio-audit.png)

The displayed numbers answer different questions.

| Readout | Meaning for this preset |
| --- | --- |
| Bulk Eg, 1.7780 eV | The CdSe material card supplies the bulk reference. |
| Verified confined gap, 2.3887 eV | A stored benchmark for the reference geometry. Changing a slider does not recalculate that spectrum. |
| Brus exciton correction, −228.9 meV | A size-dependent model estimate. Check its assumptions before comparing to optical data. |
| Kramers splitting | A numerical symmetry check. Values near floating-point precision are expected in this example. |

The elapsed time depends on the machine. The memory budget is an estimate. GPU benchmark data in Studio come from the v2.1 archive.

## 3. Compare another lattice

Choose **Cubic Pm-3m Perovskite Nanocube**. Inspect the corner-sharing octahedra and use the legend to identify the Pb, Br and Cs sites.

![CsPbBr3 nanocube with 64 corner-sharing octahedra and the audit panel](assets/studio-perovskite.png)

A change of material changes the Hamiltonian and its parameters. For a reproducible band calculation, use the [periodic cage example](tutorials.md#the-periodic-cage) and audit the saved arrays. For a controlled transport comparison, use [matched columns](paired.md).
