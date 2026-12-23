"""
Verify that in-browser prediction (public/data/model_export.json) matches
predict.py / PyTorch + scikit-learn preprocessor within 1e-4 across 20 random
test-split rows plus 5 edge cases.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import torch

from src import config
from src.data import load_lap_table, split_races
from src.predict import find_best_model_run, load_bundle, predict_one


def _predict_from_export(payload: dict, export: dict) -> float:
    """Exact Python mirror of public/app.js predictInBrowser()."""
    vec: list[float] = []
    for num in export["numeric"]:
        raw = payload.get(num["name"])
        if raw is None or (isinstance(raw, float) and math.isnan(raw)):
            v = float(num["median"])
        else:
            v = float(raw)
        vec.append((v - float(num["mean"])) / float(num["scale"]))

    for cat in export["categorical"]:
        raw = payload.get(cat["name"])
        v = str(cat["fill_value"]) if raw is None or str(raw).strip() == "" else str(raw)
        for category in cat["categories"]:
            vec.append(1.0 if v == category else 0.0)

    cur = vec
    for layer in export["layers"]:
        if layer["type"] == "Linear":
            nxt = []
            for i in range(layer["out_features"]):
                s = float(layer["bias"][i])
                w_row = layer["weight"][i]
                for j in range(layer["in_features"]):
                    s += float(w_row[j]) * cur[j]
                nxt.append(s)
            cur = nxt
        elif layer["type"] == "ReLU":
            cur = [0.0 if x < 0.0 else x for x in cur]
    return float(cur[0])


def test_browser_export_matches_pytorch_within_1e4():
    export_path = config.PUBLIC_DATA_DIR / "model_export.json"
    assert export_path.exists(), "Run `python -m src.export_model_js` first."
    export = json.loads(export_path.read_text(encoding="utf-8"))

    run_id = find_best_model_run()
    assert run_id == export["run_id"]
    model, preprocessor = load_bundle(run_id)

    df = load_lap_table()
    train_df, _val_df, test_df = split_races(df)
    sample_df = test_df.sample(n=20, random_state=config.SEED)
    max_train_age = int(train_df["tyre_age"].max())

    cases: list[dict] = []
    for row in sample_df.to_dict(orient="records"):
        cases.append({k: row[k] for k in config.FEATURE_COLS})

    base = dict(cases[0])
    # 5 edge cases: missing value, unknown category, tyre_age=1, max train tyre_age, each compound
    cases.append({**base, "track_temperature": None})
    cases.append({**base, "circuit": "Unknown_Circuit_XYZ"})
    cases.append({**base, "tyre_age": 1})
    cases.append({**base, "tyre_age": min(max_train_age, 70)})
    for comp in ("SOFT", "MEDIUM", "HARD"):
        cases.append({**base, "compound": comp})

    max_diff = 0.0
    for idx, payload in enumerate(cases):
        row_df = pd.DataFrame([payload], columns=config.FEATURE_COLS)
        X = preprocessor.transform(row_df).astype(np.float32)
        with torch.no_grad():
            py_pred = float(model(torch.tensor(X, dtype=torch.float32)).item())

        js_pred = _predict_from_export(payload, export)
        diff = abs(py_pred - js_pred)
        max_diff = max(max_diff, diff)
        assert diff <= 1e-4, f"Case {idx} mismatch: py={py_pred}, js={js_pred}, diff={diff}"

        # Also verify predict_one() matches on valid non-missing payloads
        if payload.get("track_temperature") is not None:
            cli_res = predict_one(payload, run_id=run_id)
            assert abs(cli_res["predicted_delta_s"] - round(js_pred, 4)) <= 1e-4

    print(f"Max abs difference across {len(cases)} cases: {max_diff:.2e}")
