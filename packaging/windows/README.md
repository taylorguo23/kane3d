# Build Kane3D Studio for Windows

For installation, opening Studio and uninstalling, see the [user guide](User%20guide.md).

These scripts build **Kane3D-Studio-2.6.1rc4-Setup.exe** for the current user.
The installer includes a CPU runtime, the prebuilt Studio interface, the solver
and the archived reference files. It opens a browser on a dynamic loopback
port and provides a small control panel to reopen or stop the server.
The desktop build uses local fonts and restricts its HTTP interface to its
own origin. No installer binary is tracked here.

## Build requirements

Use Windows 10 or 11 x64, .NET Framework 4.8 with its x64 C# compiler,
CPython 3.14.7 x64 including Tk, Git, Node.js and npm. A network connection
is needed to fetch build dependencies unless already cached. Running the
finished installer and its simulation interface works offline.

Start in `packaging/windows` in a full checkout. Use a short working path
and fresh build directories. The first block rebuilds the exact release wheel
from the v2.6.1rc4 checkout.
If you already have that wheel, put it in `work` and skip the commands
from `git -C` through `Pop-Location`.

~~~powershell
py -3.14 -m venv .venv
$python = (Resolve-Path .venv/Scripts/python.exe).Path
& $python -m pip install hatchling==1.33.0
New-Item -ItemType Directory work
$work = (Resolve-Path work).Path
git -C ../.. archive --format=zip --output="$work/source.zip" HEAD
& $python -m zipfile -e work/source.zip work/source
Push-Location work/source
& $python -m hatchling build -t wheel -d $work
Pop-Location
~~~

## Package and test

The wheel hash is pinned. The build checks the installed package against the
wheel and obtains frontend license notices from the lockfile-matched npm
modules. The package contains the precompiled Studio client from the wheel.

~~~powershell
$wheel = "work/kane3d-2.6.1rc4-py3-none-any.whl"
$expected = "bb7726361b907e1d54f177c30318bba6d42a841b42acd0010cb68eaba91caf96"
if ((Get-FileHash -Algorithm SHA256 $wheel).Hash -ne $expected) { throw "Wheel mismatch" }
& $python -m pip install $wheel pyinstaller==6.22.3 pillow==13.0.0 setuptools==84.2.1
& $python -m pip check
npm ci --prefix ../../studio --ignore-scripts
& $python -B smoke.py
& $python -B freeze.py $wheel work/frozen
& $python -B package.py work/frozen ../../studio/node_modules work/output
Get-Content work/output/verification.json
~~~

The smoke tests use a mock installation to check invalid ZIP names, collision
handling, cleanup and preservation of edited files. The package builder
then validates all embedded hashes, extracts the actual setup to temporary
storage, and runs the installed application in self-test mode. It checks
the HTML and script assets, the ten presets, a 3D scene, a real HgTe/CdTe
physics preview, rejection of cross-origin requests, control panel creation
and server shutdown. Tests leave the Windows registry and shortcuts unchanged.

The output folder contains the unsigned installer, user guide, checksum and
test report. To verify an installer without starting setup or installing
anything, run the following command and expect exit code zero.

~~~powershell
$exe = "work/output/Kane3D-Studio-2.6.1rc4-Setup.exe"
(Start-Process -FilePath $exe -ArgumentList "--verify" -WindowStyle Hidden -Wait -PassThru).ExitCode
~~~

## Check the installed solver

Use a clean per-user destination and follow the [first calculation](User%20guide.md#your-first-calculation). Confirm that both the Start menu and any optional desktop shortcut launch rc4. The versioned installer leaves rc3 in place. For browser automation, `Kane3D.exe --no-browser` starts the local server and control window without opening a tab. Set `KANE3D_STUDIO_HOME` to an empty test directory to isolate saved runs.

The distributed Windows build also removes local build-path strings from bundled third-party examples and diagnostics, and includes third-party notices. The wheel hash above identifies the application code. Rebuilt Windows executables can differ in packaging metadata and binary hashes.
