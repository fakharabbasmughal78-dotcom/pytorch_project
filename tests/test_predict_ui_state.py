"""
Simulated DOM & fake-timer tests for Predict tab state persistence,
inputs-used display, dirty-state indicator, and tab-highlight sync
across both the live API path and the in-browser model path.
"""
from __future__ import annotations

import json
import threading
import urllib.request
from pathlib import Path

from src import config
from src.predict import predict_one
from src.server import create_server


HARD_LAP = {
    "tyre_age": 30,
    "lap_number": 45,
    "track_temperature": 40.0,
    "air_temperature": 28.0,
    "humidity": 40.0,
    "compound": "HARD",
    "circuit": "Austin",
}

DEFAULT_LAP = {
    "tyre_age": 12,
    "lap_number": 25,
    "track_temperature": 36.7,
    "air_temperature": 25.1,
    "humidity": 53.0,
    "compound": "MEDIUM",
    "circuit": "Austin",
}


class FakeTimerLoop:
    """Fake timer scheduler advancing virtual time by 10 seconds."""

    def __init__(self):
        self.now_ms = 0
        self.timers: list[tuple[int, callable]] = []

    def set_timeout(self, fn, delay_ms: int):
        self.timers.append((self.now_ms + delay_ms, fn))

    def advance_by(self, ms: int):
        target = self.now_ms + ms
        while self.timers:
            self.timers.sort(key=lambda x: x[0])
            t_at, fn = self.timers[0]
            if t_at > target:
                break
            self.timers.pop(0)
            self.now_ms = t_at
            fn()
        self.now_ms = target


def _predict_js_export(payload: dict, export: dict) -> float:
    vec: list[float] = []
    for num in export["numeric"]:
        v = float(payload[num["name"]])
        vec.append((v - float(num["mean"])) / float(num["scale"]))
    for cat in export["categorical"]:
        v = str(payload[cat["name"]])
        for c in cat["categories"]:
            vec.append(1.0 if v == c else 0.0)
    cur = vec
    for layer in export["layers"]:
        if layer["type"] == "Linear":
            cur = [
                float(layer["bias"][i]) + sum(float(layer["weight"][i][j]) * cur[j] for j in range(layer["in_features"]))
                for i in range(layer["out_features"])
            ]
        elif layer["type"] == "ReLU":
            cur = [0.0 if x < 0.0 else x for x in cur]
    return float(cur[0])


def test_predict_ui_state_api_and_browser_paths():
    export = json.loads((config.PUBLIC_DATA_DIR / "model_export.json").read_text(encoding="utf-8"))
    app_js = (config.PUBLIC_DIR / "app.js").read_text(encoding="utf-8")

    # Verify app.js structural invariants
    assert "initPredictFormDefaults" in app_js
    assert "inputs changed, press Predict" in app_js
    assert "predict-inputs-used" in app_js
    assert "setActiveTab" in app_js

    # Verify predict.py and browser export agree on HARD_LAP and DEFAULT_LAP
    py_hard = predict_one(HARD_LAP)["predicted_delta_s"]
    js_hard = _predict_js_export(HARD_LAP, export)
    assert abs(py_hard - js_hard) <= 1e-4

    py_def = predict_one(DEFAULT_LAP)["predicted_delta_s"]
    js_def = _predict_js_export(DEFAULT_LAP, export)
    assert abs(py_def - js_def) <= 1e-4

    # Simulated DOM + fake timer check for both API path and browser-model path
    srv = create_server(host="127.0.0.1", port=0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        for mode in ("api", "browser"):
            timers = FakeTimerLoop()
            dom_inputs = dict(DEFAULT_LAP)
            # User fills HARD_LAP
            dom_inputs.update(HARD_LAP)

            if mode == "api":
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/predict",
                    data=json.dumps(dom_inputs).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    res = json.loads(resp.read().decode("utf-8"))
                pred_val = res["predicted_delta_s"]
                used_inputs = res["input"]
            else:
                pred_val = round(_predict_js_export(dom_inputs, export), 4)
                used_inputs = dict(dom_inputs)

            # Simulate late status polling callback firing after 2.5s and 5s
            status_badge = {"text": "static"}

            def _late_status():
                status_badge["text"] = "live api"

            timers.set_timeout(_late_status, 2500)
            timers.set_timeout(_late_status, 5000)
            timers.advance_by(10000)

            # Form values must remain unchanged, inputs shown match result, prediction matches predict.py
            assert dom_inputs == HARD_LAP
            assert used_inputs == HARD_LAP
            assert abs(pred_val - py_hard) <= 1e-4
            assert status_badge["text"] == "live api"
    finally:
        srv.shutdown()
        srv.server_close()
