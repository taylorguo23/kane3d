# Kane3D Studio 2.6.1rc3 for Windows

This offline desktop package runs the 3D Studio interface on the CPU. You need
64-bit Windows 10 or 11, .NET Framework 4.8 and a WebGL-capable browser. The
Python runtime, solver, interface and reference data are included. No separate
Python installation, CUDA toolkit, account or cloud session is required.

## Start a session

1. Compare the SHA-256 of the setup file with the checksum from a trusted copy of
   the release materials. This preview installer is unsigned.
2. Open **Kane3D-Studio-2.6.1rc3-Setup.exe** and select **Install**. Setup runs
   for your account. Choose the Start menu shortcut, the desktop shortcut or both.
3. Select **Launch**. The browser opens Studio and a small control window shows
   the local address. If the tab is closed, select **Open Studio** to reopen it.
4. In **3D Studio & Upload**, select a structure and adjust its dimensions.
   The HgTe/CdTe necked array is a useful starting point. Check the material and
   model before interpreting any preview. Archived GPU figures describe v2.1.0.
5. Select **Stop and exit** in the control window to end the local server.
   Closing the browser tab alone leaves the server running.

Studio listens on 127.0.0.1 at an available port. The port can change between
sessions. A blank 3D viewport can indicate disabled WebGL. Try an updated browser.
For command-line calculations or optional CUDA workflows, use the Python
package separately.

## Remove or reinstall

Close Studio and use **Settings → Apps → Installed apps → Kane3D Studio**
or open **Uninstall.exe** in the program folder. The installer uses
`%LOCALAPPDATA%\Programs\Kane3D Studio 2.6.1rc3` and refuses to replace an
existing installation. Removal preserves changed and additional files.
Move any retained files elsewhere before reinstalling. PowerShell removes
the uninstaller itself after it closes. If your system policy blocks this,
the uninstaller file can remain.
