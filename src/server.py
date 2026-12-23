"""
server.py - standard-library HTTP server serving public/ with no-cache headers
plus JSON endpoints:
  GET  /api/status   -> model availability & metadata
  POST /api/predict  -> 200 prediction | 404 no model | 422 invalid input
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import threading
import time
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable

from src import config
from src.predict import find_best_model_run, predict_one


class UpdateManager:
    """Thread-safe manager for local-only scripts/update_all.ps1 execution."""

    def __init__(self, script_path: Path | None = None, cooldown_s: int | None = None):
        self.script_path = script_path or (config.ROOT / "scripts" / "update_all.ps1")
        self.cooldown_s = config.UPDATE_COOLDOWN_S if cooldown_s is None else cooldown_s
        self.lock = threading.Lock()
        self.running = False
        self.last_finished_at = 0.0
        self.current_step = "idle"
        self.log_tail: list[str] = []
        self.last_summary: dict | None = None

    def status(self) -> dict:
        with self.lock:
            rem = max(0.0, self.cooldown_s - (time.time() - self.last_finished_at)) if self.last_finished_at else 0.0
            return {
                "running": self.running,
                "current_step": self.current_step,
                "log_tail": list(self.log_tail[-25:]),
                "last_summary": self.last_summary,
                "cooldown_remaining_s": round(rem, 1),
                "requires_key": bool(os.environ.get("UPDATE_KEY")),
            }

    def start(self, limit: int = 3, trials: int = 30, force: bool = False) -> tuple[int, dict]:
        with self.lock:
            if self.running:
                return HTTPStatus.CONFLICT, {"error": "An update is already running."}
            if self.last_finished_at and (time.time() - self.last_finished_at) < self.cooldown_s:
                rem = int(self.cooldown_s - (time.time() - self.last_finished_at)) + 1
                return HTTPStatus.TOO_MANY_REQUESTS, {"error": f"Update cooldown active. Wait {rem}s."}
            self.running = True
            self.current_step = "starting"
            self.log_tail = []

        t = threading.Thread(target=self._run_worker, args=(limit, trials, force), daemon=True)
        t.start()
        return HTTPStatus.OK, {"ok": True, "message": "Update started.", "status": self.status()}

    def _run_worker(self, limit: int, trials: int, force: bool) -> None:
        old_mae = None
        if config.TEST_RESULTS_PATH.exists():
            try:
                old_mae = json.loads(config.TEST_RESULTS_PATH.read_text(encoding="utf-8")).get("test_mae")
            except Exception:
                pass

        cmd = [
            "powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
            "-File", str(self.script_path),
            "-Limit", str(limit),
            "-Trials", str(trials),
        ]
        if force:
            cmd.append("-Force")

        rc = 1
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(config.ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                txt = line.rstrip()
                with self.lock:
                    self.log_tail.append(txt)
                    if len(self.log_tail) > 100:
                        self.log_tail = self.log_tail[-100:]
                    if txt.startswith("=== ["):
                        self.current_step = txt.strip("= ")
            rc = proc.wait()
        except Exception as exc:
            with self.lock:
                self.log_tail.append(f"ERROR: {exc}")
        finally:
            new_mae = None
            if config.TEST_RESULTS_PATH.exists():
                try:
                    new_mae = json.loads(config.TEST_RESULTS_PATH.read_text(encoding="utf-8")).get("test_mae")
                except Exception:
                    pass
            with self.lock:
                self.running = False
                self.last_finished_at = time.time()
                self.current_step = "completed" if rc == 0 else f"failed (exit {rc})"
                self.last_summary = {
                    "exit_code": rc,
                    "old_test_mae": old_mae,
                    "new_test_mae": new_mae,
                }


_DEFAULT_UPDATE_MANAGER = UpdateManager()


def make_handler(
    public_dir: Path = config.PUBLIC_DIR,
    predictor_fn: Callable[[dict], dict] = predict_one,
    best_run_finder: Callable[[], str | None] = find_best_model_run,
    update_manager: UpdateManager | None = None,
):
    """Build an HTTP request handler class with injectable dependencies for tests."""
    upd_mgr = update_manager or _DEFAULT_UPDATE_MANAGER

    class LabHandler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(public_dir), **kwargs)

        def end_headers(self):
            # Disable caching so updated JSON/JS/CSS always reload immediately.
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
            self.send_header("Pragma", "no-cache")
            self.send_header("Expires", "0")
            super().end_headers()

        def log_message(self, format: str, *args):  # noqa: A002
            print(f"[server] {self.address_string()} - {format % args}")

        def _send_json(self, status: int, payload: dict) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/api/status":
                run_id = best_run_finder()
                self._send_json(HTTPStatus.OK, {
                    "ok": True,
                    "model_available": run_id is not None,
                    "best_run_id": run_id,
                    "test_evaluated": config.TEST_GUARD_PATH.exists(),
                    "experiment": config.MLFLOW_EXPERIMENT,
                })
                return
            if path == "/api/update/status":
                self._send_json(HTTPStatus.OK, upd_mgr.status())
                return
            super().do_GET()

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            if path == "/api/update":
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    raw = self.rfile.read(length) if length > 0 else b"{}"
                    body = json.loads(raw.decode("utf-8")) if raw else {}
                except Exception:
                    body = {}
                expected_key = os.environ.get("UPDATE_KEY")
                if expected_key:
                    given = self.headers.get("X-Update-Key") or body.get("password")
                    if given != expected_key:
                        self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "Invalid or missing UPDATE_KEY."})
                        return
                code, resp = upd_mgr.start(
                    limit=int(body.get("limit", 3)),
                    trials=int(body.get("trials", 30)),
                    force=bool(body.get("force", False)),
                )
                self._send_json(code, resp)
                return

            if path != "/api/predict":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint {self.path}"})
                return

            # Parse JSON payload
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b""
                payload = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                self._send_json(HTTPStatus.UNPROCESSABLE_ENTITY, {"error": f"Invalid JSON body: {exc}"})
                return

            # Check model availability first so tests expecting 404 when no model get 404 cleanly.
            if best_run_finder() is None:
                self._send_json(
                    HTTPStatus.NOT_FOUND,
                    {"error": "No trained MLflow model found. Run `python -m src.tune` first."},
                )
                return

            try:
                result = predictor_fn(payload)
            except ValueError as exc:
                self._send_json(HTTPStatus.UNPROCESSABLE_ENTITY, {"error": str(exc)})
                return
            except FileNotFoundError as exc:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                return
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"Prediction failed: {exc}"})
                return

            self._send_json(HTTPStatus.OK, result)

    return LabHandler


def create_server(host: str = "127.0.0.1", port: int = 8000, **handler_kwargs) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer bound to (host, port)."""
    handler_cls = make_handler(**handler_kwargs)
    return ThreadingHTTPServer((host, port), handler_cls)


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve F1 Tyre Lab dashboard and /api/predict.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    srv = create_server(args.host, args.port)
    print(f"F1 Tyre Lab serving http://{args.host}:{args.port} (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server.")
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
