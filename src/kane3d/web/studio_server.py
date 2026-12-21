"""Dependency-free threaded HTTP transport for the local Studio frontend."""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
from typing import Any, Dict, Optional, Sequence
from urllib.parse import parse_qs, urlsplit

from kane3d.system.hardware_governor import compute_simulation_limits, probe_compute_device
from kane3d.web.studio_audit import MATERIAL_CARDS_META, evaluate_studio_scene_and_audit
from kane3d.web.structure_parsers import parse_atomic_structure_text

MAX_REQUEST_BODY_BYTES = 65536
_HEX_SIZE = re.compile(rb"^[0-9A-Fa-f]+$")
_TRAILER_HEADER = re.compile(rb"^[!#$%&'*+\-.^_`|~0-9A-Za-z]+:")


def _reject_json_constant(value: str):
    raise ValueError(f"Non-finite JSON constant {value} is not allowed.")


class StudioHTTPServer(ThreadingHTTPServer):
    """Threaded stdlib HTTP server with address reuse and explicit default device."""
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address, RequestHandlerClass, *, default_device: str = "auto") -> None:
        self.default_device = default_device
        super().__init__(server_address, RequestHandlerClass)


class StudioRequestHandler(BaseHTTPRequestHandler):
    """Stateless request handler; all scene state travels in the request body."""
    protocol_version = "HTTP/1.1"
    server_version = "Kane3DStudio/1.0"
    quiet = True

    def log_message(self, format: str, *args) -> None:
        if not self.quiet:
            super().log_message(format, *args)

    def _send_bytes(self, status: int, content_type: str, body: bytes) -> None:
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close" if self.close_connection else "keep-alive")
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True

    def _json(self, status: int, payload: Dict[str, Any]) -> None:
        body = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode("utf-8")
        self._send_bytes(status, "application/json; charset=utf-8", body)

    def do_GET(self) -> None:
        parsed = urlsplit(self.path)
        if parsed.path in ("/", "/index.html"):
            html = Path(__file__).with_name("kane3d_studio.html")
            if html.is_file():
                body = html.read_bytes()
            else:
                body = b"<!doctype html><html><head><meta charset=\"utf-8\"><title>Studio</title></head><body><h1>Studio API is running</h1></body></html>"
            self._send_bytes(200, "text/html; charset=utf-8", body)
            return
        if parsed.path == "/api/hardware":
            query = parse_qs(parsed.query)
            default_dev = getattr(self.server, "default_device", "auto")
            device = (query.get("device") or [default_dev])[0]
            try:
                profile = probe_compute_device(device)
                limits = compute_simulation_limits(profile)
                self._json(200, {"ok": True, "hardware": profile.to_dict(), "limits": limits.to_dict(), "materials": MATERIAL_CARDS_META})
            except (ValueError, TypeError, KeyError) as exc:
                self._json(400, {"ok": False, "error": str(exc)})
            return
        self._json(404, {"ok": False, "error": "Not found"})

    def _read_chunked(self) -> bytes:
        body = bytearray()
        while True:
            line = self.rfile.readline(8192)
            if not line or len(line) >= 8192 or not line.endswith(b"\r\n"):
                raise ValueError("Malformed chunked request body.")
            size_part = line[:-2].split(b";", 1)[0].strip(b" \t")
            if not _HEX_SIZE.fullmatch(size_part):
                raise ValueError("Malformed chunk size.")
            size = int(size_part, 16)
            if size == 0:
                # Consume optional trailers, with a bounded total trailer size and header syntax validation.
                trailer_bytes = 0
                while True:
                    trailer = self.rfile.readline(8192)
                    trailer_bytes += len(trailer)
                    if not trailer or trailer_bytes > 8192 or not trailer.endswith(b"\r\n"):
                        raise ValueError("Malformed chunked trailers.")
                    if trailer == b"\r\n":
                        return bytes(body)
                    if not _TRAILER_HEADER.match(trailer):
                        raise ValueError("Malformed chunked trailer header.")
            if len(body) + size > MAX_REQUEST_BODY_BYTES:
                self.close_connection = True
                self._json(413, {"ok": False, "error": "Payload exceeds 64 KiB limit (65536 bytes)."})
                raise _PayloadTooLarge()
            chunk = self.rfile.read(size)
            if len(chunk) != size or self.rfile.read(2) != b"\r\n":
                raise ValueError("Truncated chunked request body.")
            body.extend(chunk)

    def _read_body(self) -> bytes:
        transfers = self.headers.get_all("Transfer-Encoding") or []
        lengths = self.headers.get_all("Content-Length") or []
        if transfers:
            if lengths:
                raise ValueError("Cannot combine Transfer-Encoding and Content-Length.")
            if len(transfers) != 1 or transfers[0].strip().lower() != "chunked":
                raise ValueError("Unsupported Transfer-Encoding; use chunked or Content-Length.")
            return self._read_chunked()
        if not lengths:
            raise ValueError("Content-Length is required.")
        if len(lengths) > 1:
            raise ValueError("Multiple Content-Length headers are not allowed.")
        raw_length = lengths[0].strip()
        if not raw_length or not raw_length.isascii() or not raw_length.isdigit():
            raise ValueError("Content-Length must be a non-negative integer.")
        length = int(raw_length)
        if length > MAX_REQUEST_BODY_BYTES:
            self.close_connection = True
            self._json(413, {"ok": False, "error": "Payload exceeds 64 KiB limit (65536 bytes)."})
            raise _PayloadTooLarge()
        body = self.rfile.read(length)
        if len(body) != length:
            raise ValueError("Truncated request body.")
        return body

    def do_POST(self) -> None:
        path = urlsplit(self.path).path
        if path not in ("/api/evaluate", "/api/parse"):
            self.close_connection = True
            self._json(404, {"ok": False, "error": "Not found"})
            return
        try:
            body = self._read_body()
        except _PayloadTooLarge:
            return
        except (ValueError, OSError) as exc:
            self.close_connection = True
            self._json(400, {"ok": False, "error": str(exc)})
            return
        try:
            payload = json.loads(body.decode("utf-8"), parse_constant=_reject_json_constant)
            if not isinstance(payload, dict):
                raise ValueError("Request JSON must be an object.")
            if path == "/api/parse":
                filename = payload.get("filename", "structure.xyz")
                if filename is None:
                    filename = "structure.xyz"
                parsed = parse_atomic_structure_text(filename, payload.get("content"))
                result = {"ok": True, "filename": parsed.filename, "format_name": parsed.format_name,
                          "atoms": parsed.atoms, "species_counts": parsed.species_counts,
                          "bounding_diameter_nm": parsed.bounding_diameter_nm}
            else:
                default_dev = getattr(self.server, "default_device", "auto")
                if default_dev != "auto" and not (payload.get("requested_device") or payload.get("compute_device")):
                    payload = dict(payload)
                    payload["requested_device"] = default_dev
                result = evaluate_studio_scene_and_audit(payload)
            self._json(200, result)
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError, TypeError, KeyError, OverflowError) as exc:
            self._json(400, {"ok": False, "error": str(exc)})


class _PayloadTooLarge(Exception):
    pass


def create_studio_server(host: str = "127.0.0.1", port: int = 8502, default_device: str = "auto") -> StudioHTTPServer:
    return StudioHTTPServer((host, port), StudioRequestHandler, default_device=default_device)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Serve the local Studio frontend and API.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8502)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--print-limits-only", action="store_true")
    args = parser.parse_args(argv)
    if args.print_limits_only:
        profile = probe_compute_device(args.device)
        print(json.dumps({"hardware": profile.to_dict(), "limits": compute_simulation_limits(profile).to_dict()}, indent=2))
        return 0
    server = create_studio_server(args.host, args.port, args.device)
    print(f"Studio listening on http://{args.host}:{server.server_port}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
