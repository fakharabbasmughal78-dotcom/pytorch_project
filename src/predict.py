"""
predict.py - load the best MLflow run, download its preprocessor.joblib,
validate user input strictly, and predict delta_s for a single lap.
"""
from __future__ import annotations

import argparse
import json
import math
import threading
from functools import lru_cache
from typing import Any

import joblib
import mlflow
import mlflow.pytorch
import pandas as pd
import torch

from src import config
from src.tune import setup_mlflow

EXAMPLE_LAP = {
    "tyre_age": 12,
    "lap_number": 25,
    "track_temperature": 34.0,
    "air_temperature": 24.0,
    "humidity": 48.0,
    "compound": "MEDIUM",
    "circuit": "Bahrain",
}


def validate_lap_input(payload: dict[str, Any]) -> dict[str, Any]:
    """
    Validate a single lap payload and raise ValueError with a clear message
    for any missing, non-numeric, non-finite, or physically impossible input.
    """
    if not isinstance(payload, dict):
        raise ValueError("Input must be a JSON object.")

    cleaned: dict[str, Any] = {}
    for col in config.NUMERIC_FEATURES:
        if col not in payload or payload[col] is None or payload[col] == "":
            raise ValueError(f"Missing required numeric field '{col}'.")
        try:
            val = float(payload[col])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Field '{col}' must be a number, got {payload[col]!r}.") from exc
        if not math.isfinite(val):
            raise ValueError(f"Field '{col}' must be finite (got {val}).")
        lo, hi = config.PREDICT_BOUNDS[col]
        if val < lo or val > hi:
            raise ValueError(f"Field '{col}'={val} is outside valid physical range [{lo}, {hi}].")
        if col in ("tyre_age", "lap_number"):
            if abs(val - round(val)) > 1e-9:
                raise ValueError(f"Field '{col}' must be a whole integer (got {val}).")
            val = int(round(val))
        cleaned[col] = val

    compound = str(payload.get("compound", "")).strip().upper()
    if compound not in config.DRY_COMPOUNDS:
        raise ValueError(
            f"Field 'compound' must be one of {list(config.DRY_COMPOUNDS)}, got {payload.get('compound')!r}."
        )
    cleaned["compound"] = compound

    circuit = str(payload.get("circuit", "")).strip()
    if not circuit:
        raise ValueError("Field 'circuit' must be a non-empty string.")
    cleaned["circuit"] = circuit

    return cleaned


def find_best_model_run() -> str | None:
    """Return the run_id of the best MLflow run that has a logged model, or None."""
    try:
        setup_mlflow()
        exp = mlflow.get_experiment_by_name(config.MLFLOW_EXPERIMENT)
        if exp is None:
            return None
        runs = mlflow.search_runs(
            experiment_ids=[exp.experiment_id],
            filter_string="tags.is_best_trial = 'true'",
            order_by=["metrics.best_val_mae ASC"],
            max_results=1,
        )
        if runs.empty:
            return None
        return str(runs.iloc[0]["run_id"])
    except Exception:
        return None


_BUNDLE_LOCK = threading.Lock()


@lru_cache(maxsize=2)
def _load_bundle_unlocked(run_id: str) -> tuple[torch.nn.Module, Any]:
    """Load PyTorch model and preprocessor.joblib directly from MLflow artifacts."""
    setup_mlflow()
    model = mlflow.pytorch.load_model(f"runs:/{run_id}/model")
    try:
        model.eval()
    except NotImplementedError:
        pass
    prep_local = mlflow.artifacts.download_artifacts(
        run_id=run_id,
        artifact_path="preprocessor.joblib",
    )
    preprocessor = joblib.load(prep_local)
    return model, preprocessor


def load_bundle(run_id: str) -> tuple[torch.nn.Module, Any]:
    """Thread-safe cached loader for the MLflow PyTorch model and preprocessor."""
    with _BUNDLE_LOCK:
        return _load_bundle_unlocked(run_id)


def predict_one(payload: dict[str, Any], run_id: str | None = None) -> dict[str, Any]:
    """Validate input, load best MLflow model bundle, and predict delta_s."""
    cleaned = validate_lap_input(payload)
    target_run_id = run_id or find_best_model_run()
    if target_run_id is None:
        raise FileNotFoundError("No trained MLflow model found. Run `python -m src.tune` first.")

    model, preprocessor = load_bundle(target_run_id)
    row_df = pd.DataFrame([cleaned], columns=config.FEATURE_COLS)
    X = preprocessor.transform(row_df).astype("float32")

    with torch.no_grad():
        pred = float(model(torch.tensor(X, dtype=torch.float32)).item())

    return {
        "predicted_delta_s": round(pred, 4),
        "run_id": target_run_id,
        "input": cleaned,
        "note": "Predicted fuel-adjusted lap time delta vs driver median (s). What-if estimate, not a race forecast.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict delta_s for one F1 lap from MLflow model.")
    parser.add_argument("--json", type=str, default=None, help="JSON string describing one lap.")
    parser.add_argument("--example", action="store_true", help="Run prediction on a valid example lap.")
    parser.add_argument("--run-id", type=str, default=None, help="Optional MLflow run ID.")
    parser.add_argument("--tyre-age", type=int, default=None)
    parser.add_argument("--lap-number", type=int, default=None)
    parser.add_argument("--track-temperature", type=float, default=None)
    parser.add_argument("--air-temperature", type=float, default=None)
    parser.add_argument("--humidity", type=float, default=None)
    parser.add_argument("--compound", type=str, default=None)
    parser.add_argument("--circuit", type=str, default=None)
    args = parser.parse_args()

    if args.example:
        payload = dict(EXAMPLE_LAP)
    elif args.json:
        payload = json.loads(args.json)
    else:
        payload = {
            "tyre_age": args.tyre_age,
            "lap_number": args.lap_number,
            "track_temperature": args.track_temperature,
            "air_temperature": args.air_temperature,
            "humidity": args.humidity,
            "compound": args.compound,
            "circuit": args.circuit,
        }

    result = predict_one(payload, run_id=args.run_id)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
