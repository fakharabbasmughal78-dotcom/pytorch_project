"""
export_results.py - export MLflow runs, metrics, training histories, tuning summary,
test results, what-if degradation curves, and viva Q&A answers to public/data/*.json
so the dashboard works both live (via src/server.py) and statically.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
import torch
from mlflow.tracking import MlflowClient

from src import config
from src.build_code_map import build_code_map
from src.data import load_lap_table
from src.predict import find_best_model_run, load_bundle
from src.tune import setup_mlflow


def _read_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(name: str, data: Any) -> Path:
    config.PUBLIC_DATA_DIR.mkdir(parents=True, exist_ok=True)
    out = config.PUBLIC_DATA_DIR / name
    out.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return out


def _fetch_metric_history(client: MlflowClient, run_id: str, keys: tuple[str, ...]) -> list[dict]:
    """Read per-epoch logged metrics from MLflow and merge by step."""
    by_step: dict[int, dict[str, Any]] = {}
    for k in keys:
        try:
            pts = client.get_metric_history(run_id, k)
        except Exception:
            continue
        for p in pts:
            ep = int(p.step)
            if ep <= 0:
                continue
            by_step.setdefault(ep, {"epoch": ep})[k] = round(float(p.value), 6)
    return [by_step[s] for s in sorted(by_step)]


def _list_artifacts_recursive(client: MlflowClient, run_id: str, path: str = "") -> list[dict]:
    """List artifact paths and sizes for an MLflow run."""
    items = []
    try:
        entries = client.list_artifacts(run_id, path)
    except Exception:
        return items
    for e in entries:
        if e.is_dir:
            items.extend(_list_artifacts_recursive(client, run_id, e.path))
        else:
            items.append({"path": e.path, "size_bytes": int(e.file_size or 0)})
    return items


def build_mlflow_runs_payload() -> tuple[dict, dict[str, list[dict]]]:
    """Export all MLflow runs from sqlite:///mlflow.db plus per-epoch trial histories."""
    setup_mlflow()
    client = MlflowClient()
    exp = client.get_experiment_by_name(config.MLFLOW_EXPERIMENT)
    if exp is None:
        return {"experiment": config.MLFLOW_EXPERIMENT, "runs": [], "mlflow_ui_cmd": ""}, {}

    runs = client.search_runs(
        experiment_ids=[exp.experiment_id],
        order_by=["attributes.start_time DESC"],
        max_results=500,
    )
    run_rows = []
    histories: dict[str, list[dict]] = {}
    metric_keys = ("train_loss", "val_loss", "val_mae", "val_rmse", "lr")

    for r in runs:
        run_id = r.info.run_id
        tags = dict(r.data.tags)
        kind = tags.get("run_kind", "other")
        name = r.info.run_name or tags.get("mlflow.runName", run_id[:8])
        params = {k: v for k, v in r.data.params.items()}
        metrics = {k: round(float(v), 6) for k, v in r.data.metrics.items()}
        artifacts = _list_artifacts_recursive(client, run_id)

        run_rows.append({
            "run_id": run_id,
            "run_name": name,
            "status": r.info.status,
            "run_kind": kind,
            "state": tags.get("state", r.info.status),
            "is_best_trial": tags.get("is_best_trial") == "true",
            "parent_run_id": tags.get("mlflow.parentRunId"),
            "artifact_uri": r.info.artifact_uri,
            "start_time_ms": r.info.start_time,
            "end_time_ms": r.info.end_time,
            "duration_s": round((r.info.end_time - r.info.start_time) / 1000.0, 2)
            if r.info.end_time and r.info.start_time
            else None,
            "params": params,
            "metrics": metrics,
            "tags": {k: v for k, v in tags.items() if not k.startswith("mlflow.")},
            "artifacts": artifacts,
        })

        if kind in ("optuna_trial", "overfit_ablation"):
            hist = _fetch_metric_history(client, run_id, metric_keys)
            if hist:
                histories[run_id] = hist

    payload = {
        "experiment": config.MLFLOW_EXPERIMENT,
        "experiment_id": exp.experiment_id,
        "tracking_uri": "sqlite:///mlflow.db",
        "mlflow_ui_cmd": "mlflow ui --backend-store-uri sqlite:///mlflow.db",
        "total_runs": len(run_rows),
        "runs": run_rows,
    }
    return payload, histories


def build_degradation_curves(best_run_id: str | None) -> dict:
    """
    Generate what-if predicted delta_s curves (tyre_age 1..35) for each dry compound
    using the best MLflow model across representative circuits.
    """
    df = load_lap_table()
    circuits = sorted(df["circuit"].dropna().unique().tolist())
    defaults = {
        "lap_number": 25,
        "track_temperature": round(float(df["track_temperature"].median()), 1),
        "air_temperature": round(float(df["air_temperature"].median()), 1),
        "humidity": round(float(df["humidity"].median()), 1),
    }

    # Empirical mean curve from the clean dataset (for reference comparison)
    emp = (
        df[df["tyre_age"].between(1, 35)]
        .groupby(["compound", "tyre_age"])["delta_s"]
        .agg(["mean", "count"])
        .reset_index()
    )
    emp = emp[emp["count"] >= 5]
    empirical_rows = [
        {
            "compound": str(r.compound),
            "tyre_age": int(r.tyre_age),
            "mean_delta_s": round(float(r.mean), 4),
            "n": int(r.count),
        }
        for r in emp.itertuples()
    ]

    if not best_run_id:
        return {"defaults": defaults, "circuits": circuits, "curves": {}, "empirical": empirical_rows}

    model, preprocessor = load_bundle(best_run_id)
    ages = list(range(1, 36))
    curves: dict[str, list[dict]] = {}

    for circuit in circuits:
        rows = []
        for comp in config.DRY_COMPOUNDS:
            for age in ages:
                rows.append({
                    "tyre_age": age,
                    "lap_number": defaults["lap_number"],
                    "track_temperature": defaults["track_temperature"],
                    "air_temperature": defaults["air_temperature"],
                    "humidity": defaults["humidity"],
                    "compound": comp,
                    "circuit": circuit,
                })
        pdf = pd.DataFrame(rows, columns=config.FEATURE_COLS)
        X = preprocessor.transform(pdf).astype(np.float32)
        with torch.no_grad():
            preds = model(torch.tensor(X, dtype=torch.float32)).numpy().reshape(-1)
        curves[circuit] = [
            {"compound": rows[i]["compound"], "tyre_age": rows[i]["tyre_age"], "predicted_delta_s": round(float(preds[i]), 4)}
            for i in range(len(rows))
        ]

    return {
        "best_run_id": best_run_id,
        "defaults": defaults,
        "circuits": circuits,
        "curves": curves,
        "empirical": empirical_rows,
        "note": "What-if curve holding lap_number and weather fixed; not a race strategy forecast.",
    }


def build_explain_data(
    build_stats: dict | None,
    splits_meta: dict | None,
    batch_trace: dict | None,
    tuning_summary: dict | None,
    overfit_summary: dict | None,
    test_results: dict | None,
    mlflow_payload: dict,
) -> dict:
    """Build the 8 viva Q&A answers populated strictly from THIS project's real JSON numbers."""
    best_run_id = (tuning_summary or {}).get("best_run_id") or (test_results or {}).get("best_run_id")
    best_run = next((r for r in mlflow_payload.get("runs", []) if r["run_id"] == best_run_id), None)
    artifact_paths = [a["path"] for a in (best_run or {}).get("artifacts", [])]

    trace_summary = "N/A"
    if batch_trace:
        chain = " -> ".join(f"{l['layer']} {tuple(l['output_shape'])}" for l in batch_trace["layers"])
        trace_summary = f"Batch size {batch_trace['batch_size']}, {batch_trace['total_params']:,} trainable params. Shapes: {chain}."

    ranges_txt = ""
    if tuning_summary:
        parts = []
        for k, v in tuning_summary["search_space"].items():
            if v["type"] == "categorical":
                parts.append(f"{k}: {v['choices']}")
            else:
                parts.append(f"{k}: [{v['low']}, {v['high']}] ({v['type']})")
        ranges_txt = "; ".join(parts)

    best_params = (tuning_summary or {}).get("best_params", {})
    with_reg = (overfit_summary or {}).get("with_regularization", {})
    no_reg = (overfit_summary or {}).get("without_regularization", {})

    qas = [
        {
            "id": 1,
            "question": "Trace one real batch through the network (exact tensor shapes after every layer).",
            "answer": trace_summary,
            "evidence": batch_trace.get("layers", []) if batch_trace else [],
            "ref_id": "batch_trace",
        },
        {
            "id": 2,
            "question": "Why does the training loop call optimizer.zero_grad() every batch?",
            "answer": (
                "PyTorch accumulates gradients inside each parameter's .grad tensor by default. "
                "Without zero_grad(), gradients from earlier mini-batches add onto the current batch, "
                "corrupting the update direction. In src/train.py, train_one_epoch() explicitly executes "
                "zero_grad -> forward -> loss -> backward -> step every mini-batch using HuberLoss(delta=1.0)."
            ),
            "evidence": [
                "1. optimizer.zero_grad()",
                "2. preds = model(xb)",
                "3. loss = loss_fn(preds, yb)",
                "4. loss.backward()",
                "5. optimizer.step()",
            ],
            "ref_id": "train_loop",
        },
        {
            "id": 3,
            "question": "Why do validation and testing use model.eval() and torch.no_grad()?",
            "answer": (
                f"model.eval() disables Dropout (tuned p={best_params.get('dropout', 0):.4f}) so every lap receives "
                "deterministic predictions using the full network. torch.no_grad() turns off autograd graph "
                "recording to cut memory use and speed up CPU scoring. Afterwards, evaluate_loader() restores "
                "model.train() so dropout is active again on the next training epoch."
            ),
            "evidence": [
                f"Best dropout rate: {best_params.get('dropout', 0):.4f}",
                f"Val rows scored each epoch: {(splits_meta or {}).get('splits', {}).get('val', {}).get('rows', 0):,}",
            ],
            "ref_id": "val_eval",
        },
        {
            "id": 4,
            "question": "Which hyperparameters were tuned, over what ranges, and how many trials ran vs pruned?",
            "answer": (
                f"Optuna (TPESampler seed=42 + MedianPruner) ran "
                f"{(tuning_summary or {}).get('trials_requested', 0)} trials: "
                f"{(tuning_summary or {}).get('trials_completed', 0)} completed and "
                f"{(tuning_summary or {}).get('trials_pruned', 0)} pruned. "
                f"Ranges: {ranges_txt}. "
                f"Winning config (trial {(tuning_summary or {}).get('best_trial_number')}): {json.dumps(best_params)}."
            ),
            "evidence": [f"{k} = {v}" for k, v in best_params.items()],
            "ref_id": "optuna_study",
        },
        {
            "id": 5,
            "question": "Which MLflow run is the best, and how does it compare with the baseline?",
            "answer": (
                f"Best run ID: {best_run_id} (trial {(tuning_summary or {}).get('best_trial_number')}). "
                f"Best val MAE = {(tuning_summary or {}).get('best_val_mae', 0):.4f} s vs baseline val MAE = "
                f"{(tuning_summary or {}).get('baseline', {}).get('val_mae', 0):.4f} s. "
                f"Single-use final_test run ({(test_results or {}).get('final_test_run_id')}) scored "
                f"test MAE = {(test_results or {}).get('test_mae', 0):.4f} s vs baseline test MAE = "
                f"{(test_results or {}).get('baseline_test_mae', 0):.4f} s "
                f"({(test_results or {}).get('improvement_pct', 0):.2f}% improvement)."
            ),
            "evidence": [
                f"Parent study run: {(tuning_summary or {}).get('parent_run_id')}",
                f"Best trial run: {best_run_id}",
                f"Final test run: {(test_results or {}).get('final_test_run_id')}",
            ],
            "ref_id": "mlflow_tracking",
        },
        {
            "id": 6,
            "question": "What artifacts were logged for the best run and where are they stored?",
            "answer": (
                f"Tracking metadata lives in sqlite:///mlflow.db under experiment '{config.MLFLOW_EXPERIMENT}'. "
                f"Binary artifacts live at {(best_run or {}).get('artifact_uri', 'mlartifacts/')} "
                f"and include {len(artifact_paths)} files."
            ),
            "evidence": artifact_paths,
            "ref_id": "mlflow_model_bundle",
        },
        {
            "id": 7,
            "question": "How do you load the best model and predict a single lap (with input validation)?",
            "answer": (
                f"src/predict.py calls mlflow.pytorch.load_model('runs:/{best_run_id}/model') and downloads "
                "preprocessor.joblib from the exact same run via mlflow.artifacts.download_artifacts(). "
                "validate_lap_input() checks required fields, finite numbers, integer lap/age, dry compounds, "
                "and physical bounds before scoring; the API returns HTTP 422 on invalid input or 404 if no model exists."
            ),
            "evidence": [
                "python -m src.predict --example",
                "POST /api/predict (200 OK | 404 no model | 422 invalid input)",
            ],
            "ref_id": "predict_form",
        },
        {
            "id": 8,
            "question": "When did overfitting appear, and what did the regularisation ablation show?",
            "answer": (
                f"For the winning trial, best epoch was {(tuning_summary or {}).get('best_epoch')} and the first "
                f"overfitting signal (val loss rising while train loss fell) occurred at epoch "
                f"{(tuning_summary or {}).get('overfitting_epoch')}. "
                f"In the 35-epoch ablation: WITH regularisation (dropout={with_reg.get('dropout')}, "
                f"wd={with_reg.get('weight_decay')}) achieved val MAE={with_reg.get('best_val_mae')} s and "
                f"gap={with_reg.get('generalization_gap')} (overfit ep {with_reg.get('overfitting_epoch')}); "
                f"WITHOUT regularisation (0, 0) achieved val MAE={no_reg.get('best_val_mae')} s and "
                f"gap={no_reg.get('generalization_gap')} (overfit ep {no_reg.get('overfitting_epoch')})."
            ),
            "evidence": [
                f"With reg: best_val_mae={with_reg.get('best_val_mae')}, gap={with_reg.get('generalization_gap')}",
                f"No reg:   best_val_mae={no_reg.get('best_val_mae')}, gap={no_reg.get('generalization_gap')}",
            ],
            "ref_id": "overfit_ablation",
        },
    ]
    return {"questions": qas}


def export_all() -> dict:
    """Write all static JSON files under public/data/ and refresh code_map.json."""
    build_stats = _read_json(config.BUILD_STATS_PATH)
    splits_meta = _read_json(config.SPLITS_PATH)
    batch_trace = _read_json(config.BATCH_TRACE_PATH)
    tuning_summary = _read_json(config.TUNING_SUMMARY_PATH)
    overfit_summary = _read_json(config.OVERFIT_SUMMARY_PATH)
    test_results = _read_json(config.TEST_RESULTS_PATH)

    mlflow_payload, histories = build_mlflow_runs_payload()
    best_run_id = (tuning_summary or {}).get("best_run_id") or find_best_model_run()

    # 1. summary.json
    summary = {
        "project": "F1 Tyre Lab",
        "subtitle": "PyTorch + Optuna + MLflow",
        "dataset_version": config.DATASET_VERSION,
        "seed": config.SEED,
        "build_stats": build_stats,
        "splits": splits_meta.get("splits") if splits_meta else None,
        "baseline": splits_meta.get("baseline") if splits_meta else None,
        "best_run_id": best_run_id,
        "best_trial_number": tuning_summary.get("best_trial_number") if tuning_summary else None,
        "best_val_mae": tuning_summary.get("best_val_mae") if tuning_summary else None,
        "best_epoch": tuning_summary.get("best_epoch") if tuning_summary else None,
        "overfitting_epoch": tuning_summary.get("overfitting_epoch") if tuning_summary else None,
        "test_mae": test_results.get("test_mae") if test_results else None,
        "baseline_test_mae": test_results.get("baseline_test_mae") if test_results else None,
        "improvement_pct": test_results.get("improvement_pct") if test_results else None,
        "mlflow_ui_cmd": "mlflow ui --backend-store-uri sqlite:///mlflow.db",
    }
    _write_json("summary.json", summary)

    # 2. data_quality.json
    _write_json("data_quality.json", build_stats or {})

    # 3. model_info.json
    _write_json("model_info.json", {
        "meta": splits_meta,
        "batch_trace": batch_trace,
        "huber_delta": config.HUBER_DELTA,
        "early_stop_patience": config.EARLY_STOP_PATIENCE,
        "lr_scheduler_patience": config.LR_SCHEDULER_PATIENCE,
        "lr_scheduler_factor": config.LR_SCHEDULER_FACTOR,
        "predict_bounds": config.PREDICT_BOUNDS,
    })

    # 4. training.json
    _write_json("training.json", {
        "best_run_id": best_run_id,
        "best_epoch": tuning_summary.get("best_epoch") if tuning_summary else None,
        "overfitting_epoch": tuning_summary.get("overfitting_epoch") if tuning_summary else None,
        "histories": histories,
        "overfit_ablation": overfit_summary,
    })

    # 5. tuning.json
    _write_json("tuning.json", tuning_summary or {})

    # 6. mlflow_runs.json
    _write_json("mlflow_runs.json", mlflow_payload)

    # 7. results.json
    _write_json("results.json", {
        "test": test_results,
        "overfit_ablation": {
            k: {m: v for m, v in info.items() if m != "history"}
            for k, info in (overfit_summary or {}).items()
        } if overfit_summary else None,
    })

    # 8. degradation_curves.json
    curves = build_degradation_curves(best_run_id)
    _write_json("degradation_curves.json", curves)

    # 9. explain.json
    explain_data = build_explain_data(
        build_stats, splits_meta, batch_trace, tuning_summary, overfit_summary, test_results, mlflow_payload
    )
    _write_json("explain.json", explain_data)

    # 10. code_map.json (AST parsed)
    code_map = build_code_map()

    print(
        f"Exported dashboard JSON files to {config.PUBLIC_DATA_DIR} "
        f"({mlflow_payload['total_runs']} MLflow runs, {code_map['counts']['glossary_entries']} glossary entries)."
    )
    return {"mlflow_runs": mlflow_payload["total_runs"], "code_map": code_map["counts"]}


def main() -> None:
    export_all()


if __name__ == "__main__":
    main()
