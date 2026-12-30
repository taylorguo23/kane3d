"""Run with python -B smoke.py. No GUI, registry, profile or shortcut changes."""
from pathlib import Path
import tempfile
import zipfile

import build


def main():
    with tempfile.TemporaryDirectory(dir=build.HERE, prefix="smoke-") as scratch:
        temp = Path(scratch)
        payload = temp / "portable.zip"
        for bad in ("../escape", "C:/absolute", "server\\..\\file", "CON.txt",
                    "_internal/name:stream", "name.", "mixed//file", "UNINSTALL.exe",
                    "KANE3D.exe", "_internal/lib.dll/child", "\\\\server\\share"):
            with zipfile.ZipFile(payload, "w") as z:
                z.writestr("Kane3D.exe", "sample")
                z.writestr("_internal/lib.dll", "library")
                z.writestr(bad, "invalid")
            try:
                build.write_manifest(payload, temp / "files.tsv")
            except ValueError:
                pass
            else:
                raise AssertionError(f"Accepted {bad!r}")
        print("Invalid ZIP path tests passed.", flush=True)
        with zipfile.ZipFile(payload, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("_internal/", b"")
            z.writestr("_internal/lib.dll", "library")
            z.writestr("Kane3D.exe", "sample")
            z.writestr("_internal/nested/中文 文件.txt", "sample data")
            z.writestr("_internal/empty.dat", b"")
        icon = build.HERE / "icon.ico"
        build.build(payload, temp / "Setup.exe", icon if icon.exists() else None, test=True)


if __name__ == "__main__":
    main()
