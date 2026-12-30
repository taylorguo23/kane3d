"""Local, single-worker numerical jobs for Studio.

Only the parent writes to the history database. Cancellation can stop a native
eigensolve without leaving an incomplete row or interrupting the HTTP server.
"""
from __future__ import annotations

from contextlib import closing
from datetime import datetime, timezone
import json
import multiprocessing as mp
import os
from pathlib import Path
import sqlite3
from threading import RLock, Thread
import time
import uuid

from kane3d import __version__


class RunBusy(RuntimeError):
    pass


def _solve(channel, preset, params):
    """Spawn entry point, also used by the frozen Windows application."""
    with channel:
        try:
            from threadpoolctl import threadpool_limits

            def progress(percent, message):
                channel.send(("progress", int(percent), str(message)))

            progress(2, "Loading the numerical model")
            with threadpool_limits(limits=1):
                if preset == "continuum_kane8_cage":
                    from .studio_kane import solve_kane
                    result = solve_kane(params, progress)
                elif preset.startswith("perovskite_"):
                    from .studio_perovskite import solve_perovskite
                    result = solve_perovskite(preset, params, progress)
                elif preset in ("disordered_cqd_film", "trap_qd_supercrystal"):
                    from .studio_film import solve_film
                    result = solve_film(preset, params, progress)
                else:
                    from .studio_atom import solve_atom
                    result = solve_atom(preset, params, progress)
            if not result.get("levels_eV") and not result.get("dos", {}).get("values"):
                raise ValueError("The solver did not return any energy levels.")
            # Reject invalid numbers before they can reach the UI or history.
            channel.send(("done", json.dumps(result, allow_nan=False)))
        except (ValueError, ArithmeticError, RuntimeError, MemoryError) as exc:
            channel.send(("error", str(exc) or "Insufficient memory. Reduce the problem size."))
        except Exception as exc:
            channel.send(("error", f"{type(exc).__name__}: {exc}"))


class RunStore:
    """Local history and at most one cancellable child for this Studio window."""

    def __init__(self, directory=None):
        base = directory or os.environ.get("KANE3D_STUDIO_HOME") or Path.home() / ".kane3d"
        self.db = Path(base) / "studio.sqlite3"
        self.lock = RLock()
        self.current = None
        self.worker = self.monitor = None
        self.closed = False
        self.unsaved = None
        self.started = 0.0

    def _connect(self):
        self.db.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        db = sqlite3.connect(self.db, timeout=3)
        db.execute("CREATE TABLE IF NOT EXISTS studio_runs "
                   "(id TEXT PRIMARY KEY, summary TEXT NOT NULL, result TEXT)")
        return closing(db)

    def history(self, offset=0):
        with self.lock:
            records = []
            if self.db.is_file():
                with self._connect() as db:
                    records = [json.loads(row[0]) for row in db.execute(
                        "SELECT summary FROM studio_runs ORDER BY rowid DESC LIMIT 26 OFFSET ?",
                        (offset,))]
            active = self._snapshot() if self.current else None
            return dict(active=active, runs=records[:25], more=len(records) > 25)

    def _snapshot(self):
        return dict(self.current, elapsed_s=round(time.monotonic() - self.started, 2))

    def get(self, run_id):
        with self.lock:
            if self.current and self.current["id"] == run_id:
                return self._snapshot()
            if self.unsaved and self.unsaved["id"] == run_id:
                return self.unsaved
            with self._connect() as db:
                row = db.execute("SELECT summary, result FROM studio_runs WHERE id=?", (run_id,)).fetchone()
            if not row:
                raise KeyError("Run not found.")
            info = json.loads(row[0])
            if row[1]:
                info["result"] = json.loads(row[1])
            return info

    def start(self, preset, params):
        with self.lock:
            if self.closed or self.current:
                raise RunBusy("A simulation is already running. Open Results to follow it.")
            # Fail before launching an expensive calculation if storage is unavailable.
            with self._connect() as db:
                db.execute("BEGIN IMMEDIATE")
            ctx = mp.get_context("spawn")
            source, sink = ctx.Pipe(duplex=False)
            worker = ctx.Process(target=_solve, args=(sink, preset, params), daemon=True)
            self.started = time.monotonic()
            try:
                worker.start()
            except Exception:
                source.close()
                raise
            finally:
                sink.close()
            self.current = dict(
                id=uuid.uuid4().hex, version=__version__, preset_id=preset, params=params,
                created=datetime.now(timezone.utc).isoformat(), device="cpu",
                status="running", progress=0, message="Starting the CPU solver",
            )
            self.worker = worker
            self.monitor = Thread(target=self._watch, args=(worker, source), daemon=True)
            self.monitor.start()
            return self._snapshot()

    def _watch(self, worker, source):
        status, message, result = "failed", "Solver stopped. Try a smaller system.", None
        try:
            with source:
                while True:
                    if time.monotonic() - self.started > 600:
                        message = "Reached the 10 minute limit. Try a smaller system."
                        break
                    if not source.poll(0.25):
                        if worker.is_alive():
                            continue
                        break
                    event, *values = source.recv()
                    if event == "done":
                        result = values[0]
                        status, message = "completed", "Calculation complete"
                        break
                    if event == "error":
                        message = values[0]
                        break
                    with self.lock:
                        if self.current["status"] == "running":
                            percent = min(99, max(self.current["progress"], values[0]))
                            self.current.update(progress=percent, message=values[1])
        except (EOFError, OSError):
            pass
        finally:
            worker.join(1)
            if worker.is_alive():
                worker.terminate()
                worker.join(3)
            with self.lock:
                if self.current["status"] == "cancelling":
                    status, message, result = "cancelled", "Cancelled by user", None
                info = dict(self._snapshot(), status=status, message=message)
                if result is not None:
                    output = json.loads(result)
                    info.update(progress=100, title=output["title"], model=output["model"],
                                metrics=output["metrics"],
                                gap_cells=output["diagnostics"].get("gap_cells"),
                                warning=(
                                    bool(output.get("warnings")) or
                                    output["diagnostics"].get("loop2_passed") is False or
                                    output["diagnostics"].get("occupation_matched") is False or
                                    any(n.lower().startswith("warning") for n in output["notes"])
                                ))
                try:
                    with self._connect() as db, db:
                        db.execute("INSERT INTO studio_runs VALUES (?, ?, ?)",
                                   (info["id"], json.dumps(info), result))
                except (OSError, sqlite3.Error):
                    # Keep a completed calculation accessible for export on disk failure.
                    info["storage_error"] = "History could not be saved. Export this run before closing."
                    if result:
                        info["result"] = json.loads(result)
                    self.unsaved = info
                self.current = self.worker = None
                if not worker.is_alive():
                    worker.close()

    def cancel(self, run_id):
        with self.lock:
            if not self.current or self.current["id"] != run_id:
                raise RunBusy("The simulation has already stopped. Refresh Results.")
            self.current.update(status="cancelling", message="Stopping the solver")
            if self.worker.is_alive():
                self.worker.terminate()
            return self._snapshot()

    def close(self):
        with self.lock:
            self.closed = True
            if self.current:
                self.cancel(self.current["id"])
        if self.monitor:
            self.monitor.join(6)
