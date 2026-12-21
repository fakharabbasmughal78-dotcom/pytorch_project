"""
Comprehensive pytest suite verifying ML pipeline correctness, leak-free
preprocessing, single-use test guard, input validation, AST code-map integrity,
and HTTP API status codes (200 / 404 / 422).
"""
from __future__ import annotations

import json
import re
import threading
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src import config
from src.build_code_map import build_code_map
from src.data import LapDataset, build_preprocessor, split_races
from src.evaluate import check_test_guard, write_test_guard
from src.explain import GLOSSARY
from src.model import TyreMLP, trace_batch
from src.predict import EXAMPLE_LAP, validate_lap_input
from src.server import create_server


def _make_synthetic_df() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    rows = []
    for race_idx in range(20):
        sk = 1000 + race_idx
        circuit = f"Circuit_{race_idx % 4}"
        for lap in range(1, 21):
            rows.append({
                "session_key": sk,
                "year": 2025,
                "driver_code": "VER",
                "tyre_age": lap,
                "lap_number": lap,
                "track_temperature": float(30.0 + race_idx * 0.5 + rng.normal(0, 1)),
                "air_temperature": float(22.0 + rng.normal(0, 1)),
                "humidity": float(50.0 + rng.normal(0, 5)),
                "compound": ["SOFT", "MEDIUM", "HARD"][lap % 3],
                "circuit": circuit,
                "delta_s": float(0.05 * lap + rng.normal(0, 0.3)),
            })
    return pd.DataFrame(rows)


def test_model_tensor_shapes_every_layer(tmp_path: Path):
    batch_size = 16
    input_dim = 12
    for n_layers in (1, 2, 3):
        model = TyreMLP(input_dim=input_dim, n_layers=n_layers, units=32, dropout=0.2)
        xb = torch.randn(batch_size, input_dim, dtype=torch.float32)
        out = model(xb)
        assert out.shape == (batch_size, 1)

        trace = trace_batch(model, xb, save_path=tmp_path / f"trace_{n_layers}.json")
        layers = trace["layers"]
        assert layers[0]["layer"] == "Input"
        assert layers[0]["output_shape"] == [batch_size, input_dim]
        assert layers[-1]["output_shape"] == [batch_size, 1]
        # Verify continuity: output shape of layer i == input shape of layer i+1
        for prev, curr in zip(layers, layers[1:]):
            assert prev["output_shape"] == curr["input_shape"]


def test_dataset_float32_shapes():
    X = np.ones((10, 5), dtype=np.float64)
    y = np.zeros(10, dtype=np.float64)
    ds = LapDataset(X, y)
    assert len(ds) == 10
    xb, yb = ds[0]
    assert xb.dtype == torch.float32 and xb.shape == (5,)
    assert yb.dtype == torch.float32 and yb.shape == (1,)


def test_no_race_in_two_splits():
    df = _make_synthetic_df()
    train_df, val_df, test_df = split_races(df)
    tr = set(train_df["session_key"].unique())
    va = set(val_df["session_key"].unique())
    te = set(test_df["session_key"].unique())
    assert len(tr) > 0 and len(va) > 0 and len(te) > 0
    assert tr.isdisjoint(va)
    assert tr.isdisjoint(te)
    assert va.isdisjoint(te)
    assert len(train_df) + len(val_df) + len(test_df) == len(df)


def test_preprocessor_fitted_on_train_only():
    df = _make_synthetic_df()
    train_df, val_df, test_df = split_races(df)
    # Shift val/test dramatically; a train-only scaler must NOT see these extremes
    val_shifted = val_df.copy()
    val_shifted["track_temperature"] = 500.0
    test_shifted = test_df.copy()
    test_shifted["track_temperature"] = 900.0

    prep = build_preprocessor()
    prep.fit(train_df[config.FEATURE_COLS])
    scaler = prep.named_transformers_["num"].named_steps["scaler"]
    idx = config.NUMERIC_FEATURES.index("track_temperature")
    expected_mean = float(train_df["track_temperature"].mean())
    assert np.isclose(scaler.mean_[idx], expected_mean, atol=1e-6)

    # Transforming val with shifted values must produce large positive z-scores
    X_val = prep.transform(val_shifted[config.FEATURE_COLS])
    assert float(X_val[:, idx].mean()) > 10.0


def test_test_guard_raises_on_second_use(tmp_path: Path):
    guard = tmp_path / "guard.json"
    check_test_guard(guard)  # first check passes when absent
    write_test_guard("run_test_1", "run_best_1", guard_path=guard)
    with pytest.raises(RuntimeError, match="already evaluated"):
        check_test_guard(guard)


@pytest.mark.parametrize(
    "bad_override,msg_substr",
    [
        ({"tyre_age": -1}, "outside valid physical range"),
        ({"tyre_age": 12.5}, "whole integer"),
        ({"lap_number": 0}, "outside valid physical range"),
        ({"lap_number": 150}, "outside valid physical range"),
        ({"track_temperature": 200.0}, "outside valid physical range"),
        ({"track_temperature": float("nan")}, "finite"),
        ({"humidity": 120.0}, "outside valid physical range"),
        ({"compound": "WET"}, "compound"),
        ({"circuit": ""}, "circuit"),
        ({"tyre_age": None}, "Missing required"),
        ({"air_temperature": "hot"}, "number"),
    ],
)
def test_predict_rejects_bad_input(bad_override: dict, msg_substr: str):
    payload = {**EXAMPLE_LAP, **bad_override}
    with pytest.raises(ValueError, match=msg_substr):
        validate_lap_input(payload)


def test_predict_accepts_example():
    cleaned = validate_lap_input(EXAMPLE_LAP)
    assert cleaned["compound"] == "MEDIUM"
    assert cleaned["tyre_age"] == 12


def test_code_map_and_all_data_refs_resolve():
    payload = build_code_map()
    glossary = payload["glossary"]
    assert len(glossary) >= 30

    # Verify every glossary entry resolves to a real def/class line inside start..end
    for gid, entry in glossary.items():
        src = entry["source"]
        fpath = config.ROOT / src["file"]
        assert fpath.exists(), f"{gid}: missing file {fpath}"
        lines = fpath.read_text(encoding="utf-8").splitlines()
        start, end = src["start_line"], src["end_line"]
        assert 1 <= start <= end <= len(lines), f"{gid}: bad line range {start}-{end}"
        header_line = lines[start - 1].lstrip()
        base_name = src["name"].split(".")[-1]
        assert header_line.startswith((f"def {base_name}", f"async def {base_name}", f"class {base_name}")), (
            f"{gid}: line {start} ({header_line!r}) does not define {base_name}"
        )

    # Scan public/index.html and public/app.js for static data-ref="..." attributes
    html_text = (config.PUBLIC_DIR / "index.html").read_text(encoding="utf-8")
    js_text = (config.PUBLIC_DIR / "app.js").read_text(encoding="utf-8")
    refs = set(re.findall(r'data-ref="([a-z0-9_]+)"', html_text))
    refs.update(re.findall(r'data-ref="([a-z0-9_]+)"', js_text))
    refs.update(re.findall(r'\bref:\s*"([a-z0-9_]+)"', js_text))
    refs.update(re.findall(r'\bref_id:\s*"([a-z0-9_]+)"', (config.ROOT / "src" / "export_results.py").read_text(encoding="utf-8")))

    unresolved = sorted(r for r in refs if r not in GLOSSARY or r not in glossary)
    assert not unresolved, f"Unresolved data-ref IDs: {unresolved}"


def _http_req(url: str, method: str = "GET", body: dict | None = None) -> tuple[int, dict, dict]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8")), dict(resp.headers)
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8")), dict(err.headers)


def test_api_status_and_predict_200_404_422():
    # 1. Server with NO model -> 200 /api/status (model_available=False), 404 /api/predict
    srv_none = create_server(
        host="127.0.0.1",
        port=0,
        predictor_fn=lambda p: {"predicted_delta_s": 0.123, "input": p},
        best_run_finder=lambda: None,
    )
    port_none = srv_none.server_address[1]
    t1 = threading.Thread(target=srv_none.serve_forever, daemon=True)
    t1.start()
    try:
        code, body, hdrs = _http_req(f"http://127.0.0.1:{port_none}/api/status")
        assert code == 200 and body["model_available"] is False
        assert "no-store" in hdrs.get("Cache-Control", "")

        code_p, body_p, _ = _http_req(f"http://127.0.0.1:{port_none}/api/predict", method="POST", body=EXAMPLE_LAP)
        assert code_p == 404 and "No trained MLflow model" in body_p["error"]
    finally:
        srv_none.shutdown()
        srv_none.server_close()

    # 2. Server WITH model -> 200 valid input, 422 invalid input
    def _mock_pred(payload: dict) -> dict:
        cleaned = validate_lap_input(payload)
        return {"predicted_delta_s": 0.25, "run_id": "mock_run", "input": cleaned}

    srv_ok = create_server(
        host="127.0.0.1",
        port=0,
        predictor_fn=_mock_pred,
        best_run_finder=lambda: "mock_run",
    )
    port_ok = srv_ok.server_address[1]
    t2 = threading.Thread(target=srv_ok.serve_forever, daemon=True)
    t2.start()
    try:
        code, body, _ = _http_req(f"http://127.0.0.1:{port_ok}/api/status")
        assert code == 200 and body["model_available"] is True

        code_200, body_200, _ = _http_req(f"http://127.0.0.1:{port_ok}/api/predict", method="POST", body=EXAMPLE_LAP)
        assert code_200 == 200 and body_200["predicted_delta_s"] == 0.25

        bad = {**EXAMPLE_LAP, "tyre_age": -10}
        code_422, body_422, _ = _http_req(f"http://127.0.0.1:{port_ok}/api/predict", method="POST", body=bad)
        assert code_422 == 422 and "outside valid physical range" in body_422["error"]
    finally:
        srv_ok.shutdown()
        srv_ok.server_close()
