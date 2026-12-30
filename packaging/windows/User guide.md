# Kane3D Studio 2.6.1rc4 for Windows

This per-user installer includes the Python runtime, local CPU solvers and
browser interface. You need Windows 10 or 11 x64, .NET Framework 4.8 and a
WebGL 2 browser. The installed app works offline.

## Install and start

1. Compare the SHA-256 of `Kane3D-Studio-2.6.1rc4-Setup.exe` with the
   checksum on the GitHub release page. This preview installer is unsigned.
2. Open setup, select **Install** and choose your shortcuts. Start **Kane3D
   Studio 2.6.1rc4** from the Start menu or desktop. If you installed rc3,
   make sure the version next to the Studio logo is **v2.6.1rc4**.
3. Keep the small control window open. **Open Studio** reopens the browser
   if you closed the tab. Studio uses an available port on 127.0.0.1.

## Your first calculation

1. In **3D Studio & Upload**, leave the 3D periodic HgTe array at 2.6 nm
   with a 1.2 nm neck and vacuum pores. Select **Run Simulation** above
   the 3D view. You can follow the current step, elapsed time and progress
   or select **Cancel**.
2. **Results** opens automatically. Expect about **0.62762 eV** for the
   computed Γ gap of one cell with 290 active sites. Display tiling only
   repeats the cell on screen. **Quick preview** reads material and archive
   information separately.
3. Select **Edit inputs** and change the neck to 1.4 nm. Run again.
   In **History**, select **Compare** on the previous run. For these two
   discrete geometries the Γ gaps differ by about 0.203 eV.
4. For a band diagram choose **Try band structure** in Studio, then
   **Run Simulation**. The default strained 14 nm HgTe/CdTe continuum cage
   at M = 4 gives a Γ spacing of about **0.19472 eV**. This is a different
   physical model. Check the numerical diagnostics before interpreting a run.

## Find and save your results

Results shows the numerical data, plots, input parameters and diagnostic
checks. **CSV** saves the plotted numbers, **JSON** saves the complete
result and inputs, and **PNG** saves one chart. Use **Print / Save PDF**
and select a PDF destination. Your browser controls the download directory.

History is stored under `%USERPROFILE%\.kane3d\studio.sqlite3` by default.
**Open** reads saved runs without repeating a calculation. Use **Edit inputs**
to load the controls. Only comparable presets and materials offer **Compare**.
Cancelled and failed runs keep their status without presenting partial results.
The history is local to this Windows account and survives uninstall.

## Limits and troubleshooting

- Solvers operate on the ten built-in presets. File uploads are for inspecting
  coordinates. Select a preset to compute a spectrum.
- Large inputs can exceed the interactive solver limit. Reduce the dimensions
  or basis cutoff and check any numerical warnings. Runs stop after ten minutes.
- The disordered film and trap models calculate a broadened density of states.
  They do not determine individual levels or a gap.
- If the 3D window is blank, check browser WebGL 2 support. If the app loses
  contact with the solver, reopen Studio from the control window.

## Stop and remove

**Stop and exit** stops the server and cancels any active calculation.
Closing the browser tab alone leaves the local server running. Uninstall via
**Settings → Apps → Installed apps → Kane3D Studio 2.6.1rc4** or run
`Uninstall.exe` in `%LOCALAPPDATA%\Programs\Kane3D Studio 2.6.1rc4`.
Setup refuses to overwrite an existing installation. Changed or additional
files are preserved. If local policy prevents the uninstaller removing
itself after exit, its executable may remain in that folder.
