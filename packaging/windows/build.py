"""Build an offline, per-user Windows setup from the contents of a portable ZIP."""
import argparse
import hashlib
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import tempfile
import zipfile

HERE = Path(__file__).resolve().parent
DEVICES = re.compile(r"CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|(?:COM|LPT)[0-9¹²³]", re.I)


def digest(stream):
    value = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        value.update(block)
    return value.hexdigest()


def validate_name(entry):
    name = entry.orig_filename.replace("\\", "/")
    directory = name.endswith("/")
    if directory:
        name = name[:-1]
    for part in name.split("/"):
        if (not part or part.endswith((" ", ".")) or part.startswith(" ")
                or any(ord(c) < 32 or c in '<>:"|?*' for c in part)
                or DEVICES.fullmatch(part.partition(".")[0].rstrip())
                or len(part.encode("utf-16-le")) > 510):
            raise ValueError(f"Invalid Windows path in ZIP: {name!r}")
    mode = stat.S_IFMT(entry.external_attr >> 16)
    if ((entry.create_system == 3 and mode not in (0, stat.S_IFREG, stat.S_IFDIR))
            or entry.external_attr & 0x400 or entry.flag_bits & 1
            or entry.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
            or directory and entry.file_size):
        raise ValueError(f"Unsupported entry in ZIP: {name!r}")
    return name, directory


def write_manifest(payload, output):
    # The remover carries its own immutable list. A text file in the install
    # directory cannot direct it to remove extra files.
    owned = {"uninstall.exe": False}
    entries = set()
    rows = []
    with zipfile.ZipFile(payload) as archive:
        for item in archive.infolist():
            name, directory = validate_name(item)
            parts = name.casefold().split("/")
            key = "/".join(parts)
            if key in entries or key in owned and not (directory and owned[key]):
                raise ValueError(f"Duplicate or reserved path in ZIP: {name!r}")
            for index in range(1, len(parts)):
                if not owned.setdefault("/".join(parts[:index]), True):
                    raise ValueError(f"File used as a directory in ZIP: {name!r}")
            entries.add(key)
            owned[key] = directory
            if not directory:
                with archive.open(item) as stream:
                    rows.append(f"{digest(stream)}\t{item.file_size}\t{name}\n")
    if owned.get("kane3d.exe") is not False or not any(
        path.startswith("_internal/") and not folder for path, folder in owned.items()
    ):
        raise ValueError("ZIP root must contain Kane3D.exe and the populated _internal folder.")
    output.write_bytes("".join(rows).encode("utf-8"))


def compile_exe(work, name, symbols, icon=None):
    framework = Path(os.environ["WINDIR"]) / "Microsoft.NET/Framework64/v4.0.30319"
    args = [framework / "csc.exe", "/nologo", "/optimize+", "/platform:x64",
            "/target:exe" if "TEST" in symbols else "/target:winexe",
            "/utf8output", "/codepage:65001", "/warnaserror+",
            f"/out:{name}", f"/define:{';'.join(symbols)}",
            f"/win32manifest:{HERE / 'app.manifest'}", "/resource:files.tsv,files",
            "/reference:System.Windows.Forms.dll", "/reference:System.Drawing.dll",
            "/reference:System.IO.Compression.dll", "/reference:Microsoft.CSharp.dll"]
    if icon:
        args.append(f"/win32icon:{icon}")
    if "SETUP" in symbols:
        args.extend(["/resource:payload.zip,payload", "/resource:Uninstall.exe,remover"])
    args += [HERE / "Engine.cs", HERE / "Window.cs"]
    if "TEST" in symbols:
        args.append(HERE / "Tests.cs")
    subprocess.run(args, cwd=work, check=True, env=dict(os.environ, TMP=str(work), TEMP=str(work)))


def build(payload, output, icon, test=False):
    if output.exists():
        raise FileExistsError(f"Choose a fresh output filename: {output}")
    if output.suffix.casefold() != ".exe":
        raise ValueError("The output name must end in .exe")
    with tempfile.TemporaryDirectory(dir=output.parent, prefix="k3-build-") as scratch:
        work = Path(scratch)
        # Freeze the input before validation and avoid passing arbitrary paths
        # containing commas to csc's resource switch.
        shutil.copyfile(payload, work / "payload.zip")
        write_manifest(work / "payload.zip", work / "files.tsv")
        compile_exe(work, "Uninstall.exe", ["REMOVE"], icon)
        compile_exe(work, "Setup.exe", ["SETUP"], icon)
        subprocess.run([work / "Setup.exe", "--verify"], cwd=work, check=True)
        if test:
            compile_exe(work, "Tests.exe", ["SETUP", "TEST"], icon)
            subprocess.run([work / "Tests.exe"], cwd=work, check=True)
        # On Windows rename fails if another file took the destination.
        (work / "Setup.exe").rename(output)
    with output.open("rb") as handle:
        print(f"Verified {output}\nSHA-256 {digest(handle)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("portable_zip", type=Path)
    parser.add_argument("setup_exe", type=Path)
    parser.add_argument("--icon", type=Path)
    options = parser.parse_args()
    default = HERE / "icon.ico"
    icon = options.icon.resolve() if options.icon else default if default.is_file() else None
    build(options.portable_zip.resolve(strict=True), options.setup_exe.absolute(), icon)
