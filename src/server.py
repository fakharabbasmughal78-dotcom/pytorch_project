"""
server.py - standard-library HTTP server serving public/ with no-cache headers
plus JSON endpoints:
  GET  /api/status   -> model availability & metadata
  POST /api/predict  -> 200 prediction | 404 no model | 422 invalid input
"""
from __future__ import annotations

import argparse
import functools
import json
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable

from src import config
from src.predict import find_best_model_run, predict_one


def make_handler(
    public_dir: Path = config.PUBLIC_DIR,
    predictor_fn: Callable[[dict], dict] = predict_one,
    best_run_finder: Callable[[], str | None] = find_best_model_run,
):
    """Build an HTTP request handler class with injectable dependencies for tests."""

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
            if self.path.split("?", 1)[0] == "/api/status":
                run_id = best_run_finder()
                self._send_json(HTTPStatus.OK, {
                    "ok": True,
                    "model_available": run_id is not None,
                    "best_run_id": run_id,
                    "test_evaluated": config.TEST_GUARD_PATH.exists(),
                    "experiment": config.MLFLOW_EXPERIMENT,
                })
                return
            super().do_GET()

        def do_POST(self):
            if self.path.split("?", 1)[0] != "/api/predict":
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
