"""Launch the CPU edition of Kane3D Studio on a private loopback port."""
from contextlib import contextmanager
import http.client
import json
import math
import multiprocessing
import os
from pathlib import Path
import re
import sys
import threading

VERSION = "2.6.1rc4"


@contextmanager
def session():
    import kane3d
    from kane3d.web.studio_server import create_studio_server
    if kane3d.__version__ != VERSION:
        raise RuntimeError("The packaged solver has the wrong version.")
    server = create_studio_server(host="127.0.0.1", port=0, device="cpu")
    host = f"127.0.0.1:{server.server_port}"
    address = "http://" + host

    class LocalHandler(server.RequestHandlerClass):
        def parse_request(self):
            if not super().parse_request():
                return False
            if (self.headers.get_all("Host") != [host]
                    or self.headers.get("Origin", address) != address
                    or self.headers.get("Sec-Fetch-Site") == "cross-site"):
                self.send_error(403)
                return False
            return True

        def _send_cors_headers(self):
            self.send_header("Content-Security-Policy",
                             "default-src 'self'; connect-src 'self'; style-src 'self' 'unsafe-inline'; "
                             "img-src 'self' data: blob:; worker-src 'self' blob:; frame-ancestors 'none'")
            self.send_header("Referrer-Policy", "no-referrer")

    server.RequestHandlerClass = LocalHandler
    thread = threading.Thread(target=server.serve_forever, args=(0.15,), daemon=True)
    with server:
        thread.start()
        try:
            yield address
        finally:
            server.shutdown()
            thread.join()


def verify(address):
    def call(path, payload=None, origin=address, code=200):
        conn = http.client.HTTPConnection(address.split("//")[1], timeout=60)
        try:
            body = json.dumps(payload).encode() if payload is not None else None
            conn.request("POST" if body else "GET", path, body,
                         {"Content-Type": "application/json", "Origin": origin})
            response = conn.getresponse()
            data = response.read()
            if response.status != code:
                raise RuntimeError(f"{path} failed ({response.status})")
            return data
        finally:
            conn.close()

    def check(ok, message):
        if not ok:
            raise RuntimeError(message)

    html = call("/").decode()
    check("fonts.googleapis" not in html and "fonts.gstatic" not in html, "External fonts")
    assets = re.findall(r'(?:src|href)="[.]?(/assets/[^"]+)"', html)
    check(len(assets) >= 4 and all(len(call(a)) > 1024 for a in assets), "Studio assets")
    call("/api/health", origin="https://example.invalid", code=403)
    check(json.loads(call("/api/health"))["version"] == VERSION, "Health")
    catalog = json.loads(call("/api/catalog"))
    check(len(catalog["presets"]) == 10 and catalog["archived_benchmark_version"] == "2.1.0",
          "Catalog or archive version")
    payload = {"preset_id": "qdsl_3d_necked", "max_render_atoms": 5000}
    scene = json.loads(call("/api/scene/parametric", payload))
    check(scene["preset_id"] == payload["preset_id"], "Geometry")
    preview = json.loads(call("/api/simulate/preview", payload))
    check(preview["material"] == "HgTe/CdTe", "Preview material")
    edges = {row["card"]: row["eg_eV"] for row in preview["bulk_verifications"]}
    check(math.isclose(edges["HgTe"], -0.27231, abs_tol=1e-6), "HgTe bulk check")
    check(edges["CdTe"] > 0, "CdTe bulk check")
    return {"version": VERSION, "assets": len(assets), "presets": len(catalog["presets"]),
            "preview": preview["material"], "bulk_gap_eV": edges, "foreign_origin_denied": True}


def control_panel(address, *, test=False):
    import ctypes
    import tkinter as tk

    ctypes.windll.user32.SetProcessDPIAware()
    root = tk.Tk()
    if test:
        root.withdraw()
    root.title("Kane3D Studio " + VERSION)
    root.configure(bg="#ffffff")
    root.resizable(False, False)
    if getattr(sys, "frozen", False):
        root.iconbitmap(sys.executable)
    body = tk.Frame(root, bg="white", padx=24, pady=20)
    body.pack(fill="both")
    label = dict(bg="white", anchor="w")
    tk.Label(body, text="Kane3D Studio", font=("Segoe UI", 17, "bold"),
             fg="#18181b", **label).pack(fill="x")
    tk.Label(body, text=f"Running locally   •   CPU   •   {VERSION}", font=("Segoe UI", 10),
             fg="#0f766e", **label).pack(fill="x")
    entry = tk.Entry(body, font=("Consolas", 11), width=36, relief="flat",
                     fg="#18181b", readonlybackground="#f1f5f9")
    entry.insert(0, address)
    entry.configure(state="readonly")
    entry.pack(fill="x", ipady=8, pady=(16, 8))
    message = tk.StringVar(value="Keep this open. Select Run Simulation in the browser.")
    tk.Label(body, textvariable=message, font=("Segoe UI", 10), fg="#52525b", **label).pack(fill="x")

    def launch():
        try:
            os.startfile(address)
        except OSError:
            message.set("Copy the local address into your web browser.")

    actions = tk.Frame(body, bg="white")
    actions.pack(fill="x", pady=(16, 0))
    style = dict(relief="flat", font=("Segoe UI", 10, "bold"), padx=18, pady=7, cursor="hand2")
    tk.Button(actions, text="Open Studio", command=launch, bg="#0f766e",
              fg="white", activebackground="#115e59", activeforeground="white", **style).pack(side="left")
    tk.Button(actions, text="Stop and exit", command=root.destroy, bg="#f1f5f9",
              fg="#18181b", **style).pack(side="right")
    if test:
        root.after_idle(root.destroy)
    elif "--no-browser" not in sys.argv:
        root.after(250, launch)
    root.mainloop()


def main():
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    check = sys.argv[1:2] == ["--self-test"]
    try:
        with session() as address:
            if check:
                report = verify(address)
                control_panel(address, test=True)
                report["control_panel"] = True
            else:
                control_panel(address)
        if check:
            import socket
            with socket.socket() as sock:
                sock.settimeout(1)
                if sock.connect_ex(("127.0.0.1", int(address.rsplit(":", 1)[1]))) == 0:
                    raise RuntimeError("Server did not stop")
            report["server_stopped"] = True
        if check and len(sys.argv) == 3:
            with Path(sys.argv[2]).open("x", encoding="utf8") as output:
                json.dump(report, output, indent=2)
        return 0
    except Exception as exc:
        if check:
            if sys.stderr:
                print(repr(exc), file=sys.stderr)
        else:
            from tkinter import messagebox
            messagebox.showerror("Kane3D Studio", str(exc))
        return 1


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
