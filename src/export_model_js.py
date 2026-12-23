"""
export_model_js.py - export the best MLflow PyTorch model and fitted preprocessor
into public/data/model_export.json so the Predict tab works 100% in-browser
on static hosts (e.g. Vercel) with zero Python backend.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

from src import config
from src.build_code_map import build_code_map
from src.data import get_feature_names
from src.predict import find_best_model_run, load_bundle


def export_model_for_browser(
    run_id: str | None = None,
    out_path: Path | None = None,
) -> dict:
    """
    Export the best MLflow run's preprocessor parameters and Linear/ReLU weights
    to public/data/model_export.json. Dropout is ignored at inference (eval mode).
    """
    target_run_id = run_id or find_best_model_run()
    if target_run_id is None:
        raise FileNotFoundError("No trained MLflow model found. Run `python -m src.tune` first.")

    model, preprocessor = load_bundle(target_run_id)
    feature_order = get_feature_names(preprocessor)

    num_pipe = preprocessor.named_transformers_["num"]
    num_imputer = num_pipe.named_steps["imputer"]
    num_scaler = num_pipe.named_steps["scaler"]
    numeric_spec = []
    for i, col in enumerate(config.NUMERIC_FEATURES):
        numeric_spec.append({
            "name": col,
            "median": float(num_imputer.statistics_[i]),
            "mean": float(num_scaler.mean_[i]),
            "scale": float(num_scaler.scale_[i]),
        })

    cat_pipe = preprocessor.named_transformers_["cat"]
    cat_imputer = cat_pipe.named_steps["imputer"]
    cat_encoder = cat_pipe.named_steps["encoder"]
    categorical_spec = []
    for i, col in enumerate(config.CATEGORICAL_FEATURES):
        categorical_spec.append({
            "name": col,
            "fill_value": str(cat_imputer.statistics_[i]),
            "categories": [str(c) for c in cat_encoder.categories_[i]],
        })

    # Extract Linear layers in forward order from state_dict (net.0, net.3, ...)
    # Dropout is omitted because eval mode disables dropout at prediction time.
    sd = model.state_dict()
    weight_keys = sorted(
        (k for k in sd.keys() if k.endswith(".weight")),
        key=lambda k: int(k.split(".")[1]) if len(k.split(".")) > 1 and k.split(".")[1].isdigit() else 0,
    )
    layers: list[dict] = []
    for idx, wk in enumerate(weight_keys):
        bk = wk[:-len(".weight")] + ".bias"
        w = sd[wk].detach().cpu().to(torch.float32).tolist()
        b = sd[bk].detach().cpu().to(torch.float32).tolist()
        layers.append({
            "type": "Linear",
            "in_features": int(len(w[0])),
            "out_features": int(len(w)),
            "weight": w,
            "bias": b,
        })
        if idx < len(weight_keys) - 1:
            layers.append({"type": "ReLU"})

    payload = {
        "run_id": target_run_id,
        "target": config.TARGET_COL,
        "units": "seconds",
        "note": "Dropout is ignored at prediction time (eval mode).",
        "feature_order": feature_order,
        "numeric": numeric_spec,
        "categorical": categorical_spec,
        "layers": layers,
        "bounds": {k: list(v) for k, v in config.PREDICT_BOUNDS.items()},
        "dry_compounds": list(config.DRY_COMPOUNDS),
    }

    dest = out_path if out_path is not None else (config.PUBLIC_DATA_DIR / "model_export.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload), encoding="utf-8")
    build_code_map()
    print(f"Exported browser model ({len(layers)} layers, {len(feature_order)} features) to {dest}")
    return payload


def main() -> None:
    export_model_for_browser()


if __name__ == "__main__":
    main()
