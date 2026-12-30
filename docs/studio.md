# Run a simulation in Kane3D Studio

Open **Kane3D Studio 2.6.1rc4** from the Windows Start menu. Check the version beside the logo if you also have rc3 installed. Keep the small control window open. It can reopen the browser and stop the server.

With [Python installed](installation.md), you can also run `python -m kane3d studio --device cpu`. Keep the terminal open and visit the local address it prints, normally [127.0.0.1:8502](http://127.0.0.1:8502). Press **Ctrl+C** in that terminal to stop. Use a browser with WebGL 2.

## 1. Run a periodic array

In **3D Studio & Upload**, keep **3D Periodic Necked QDSL** selected. Leave the HgTe/CdTe material card, 2.60 nm diameter, 1.20 nm neck and **Vacuum Pores** checked. With vacuum pores the model contains HgTe and empty space. Drag to rotate or scroll to zoom. **Periodic Tiling** repeats one cell for display.

![The default periodic structure and the green Run Simulation button above the 3D view](assets/studio-periodic.png)

Choose **Run Simulation** at the upper right. The solver uses the settings at the time of the click. Follow the current step, percentage and elapsed time. **Cancel** stops the calculation. **Quick preview** reads material data, estimates and archived references separately.

**Results** opens automatically. The default atomistic calculation includes 290 active sites and 2,900 spin orbitals in one periodic cell. The level spacing at Γ is about **0.627620 eV**. Check the numerical residual and read the interpretation below the charts. A Γ calculation alone cannot establish the smallest gap across the Brillouin zone.

![Calculated HgTe energy levels, state density and export controls](assets/studio-results.png)

## 2. Change one input

Choose **Edit inputs** and move **Neck Diameter** from 1.20 to 1.40 nm. Leave all other inputs unchanged and run again. The Γ gap falls by about **0.203 eV** to **0.424968 eV**. In **History**, select **Compare** on the earlier entry while the second result is selected. The table subtracts the second column from the first. Opening the earlier run for comparison puts it first, so the displayed difference is positive.

Try **1.60 nm** next. The same 314 sites are active as at 1.40 nm and the Γ levels are unchanged. The lattice is discrete, so a slider step can leave the geometry unchanged. Check the input values and run identifiers to distinguish the two calculations.

![Two saved calculations for different neck diameters](assets/studio-compare.png)

Use **Open** to inspect a run without recalculating it. **Edit inputs** restores its controls. Comparison is available for compatible runs. Cancelled and failed entries record their status without partial spectra.

## 3. Plot bands and absorption

Return to **3D Studio & Upload** and select **Try band structure**, then **Run Simulation**. This loads a distinct strained 14 nm HgTe/CdTe continuum cage. The eight-band Kane calculation uses a 48 × 48 × 48 grid and 257 plane waves at cutoff M = 4. It samples Γ–X–M–R–Γ and reuses the first point at the end.

![Strained cage results showing the sampled band energies, absorption, levels and wavefunction density](assets/studio-bands.png)

Expect a Γ spacing of about **0.194721 eV** around the 70 meV target. Lines join independently sorted eigenvalues. The absorption uses Γ transitions for x polarization with Gaussian broadening. Read **Numerical diagnostics** before interpreting the result. A completed solve can still have a convergence warning. For this cage, M = 3 exceeds the high-momentum tolerance. See [the command-line example](tutorials.md#the-periodic-cage) for further checks.

## 4. Save the run

| In Results | What you get |
| --- | --- |
| **JSON** | Run identifier, version, inputs, numerical arrays and diagnostics |
| **CSV** | Plotted data with quantity, coordinates, values and units |
| **PNG** on a chart | An image of that chart |
| **Print / Save PDF** | A printable report. Choose a PDF destination in the print dialog. |

The browser controls the download directory. In the 3D viewer, **Save 3D image** captures the structure. Keep the JSON with your plots to identify the calculation.

Studio saves history locally in `~/.kane3d/studio.sqlite3` (on Windows, `%USERPROFILE%\.kane3d\studio.sqlite3`). Uninstalling the app leaves it in place. To isolate a session, set `KANE3D_STUDIO_HOME` to a different directory before launch.

## What each preset computes

| Presets | Calculation |
| --- | --- |
| Single dot, core/shell dot, 3D periodic, square and honeycomb arrays | Atomistic tight binding. The periodic models sample Γ. The solver reports a gap only when it can establish the filling. |
| Perovskite nanocube and superlattice | Atomistic levels for the finite cube or periodic cell. Use up to four Pb planes for the interactive superlattice. |
| Disordered film and trap supercrystal | Broadened density of states estimated with the kernel polynomial method. Individual levels and the gap remain unresolved. |
| Eight-band continuum cage | Sampled bands, Γ levels, density slice and Γ optical absorption. |

Studio runs one CPU calculation at a time on the local machine. A run stops after ten minutes. If the geometry or basis is too large, reduce it and check convergence separately. Uploaded coordinates are available for inspection only. Choose a preset to supply a Hamiltonian and boundary conditions. For PbSe/PbS transport use the [matched-column workflow](paired.md).
