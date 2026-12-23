"""
evaluate.py - load the best model from MLflow and evaluate it on the held-out
TEST set EXACTLY ONCE inside MLflow run 'final_test'.

A persistent guard file (outputs/test_eval_guard.json) prevents accidental
re-evaluation of the test set.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.pytorch
import numpy as np
import pandas as pd

from src import config
from src.data import compute_baseline, make_test_loader, prepare_data, seed_everything
from src.train import evaluate_loader, make_loss_fn
from src.tune import get_git_commit, setup_mlflow


def check_test_guard(
    guard_path: Path = config.TEST_GUARD_PATH,
    best_run_id: str | None = None,
    dataset_version: str | None = None,
) -> None:
    """
    Raise RuntimeError if this (best_run_id, dataset_version) has already been evaluated.
    Allows evaluating a new dataset version or new tuning run once.
    """
    if guard_path.exists():
        info = json.loads(guard_path.read_text(encoding="utf-8"))
        same_run = best_run_id is None or info.get("best_run_id") == best_run_id
        same_ds = dataset_version is None or info.get("dataset_version") == dataset_version
        if same_run and same_ds:
            raise RuntimeError(
                f"Test set was already evaluated for run {info.get('best_run_id')} "
                f"(dataset {info.get('dataset_version')}) in MLflow run {info.get('run_id')} "
                f"at {info.get('timestamp')}. Refusing to touch the test set a second time."
            )


def write_test_guard(
    run_id: str,
    best_run_id: str,
    guard_path: Path = config.TEST_GUARD_PATH,
    dataset_version: str | None = None,
) -> None:
    """Record that the single permitted test-set evaluation has occurred."""
    guard_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_id": run_id,
        "best_run_id": best_run_id,
        "dataset_version": dataset_version or config.get_dataset_version(),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    guard_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def find_best_run_id() -> str:
    """Find the best tuned run (lowest best_val_mae tagged as best trial)."""
    setup_mlflow()
    exp = mlflow.get_experiment_by_name(config.MLFLOW_EXPERIMENT)
    if exp is None:
        raise FileNotFoundError(f"MLflow experiment '{config.MLFLOW_EXPERIMENT}' not found.")

    runs = mlflow.search_runs(
        experiment_ids=[exp.experiment_id],
        filter_string="tags.is_best_trial = 'true'",
        order_by=["metrics.best_val_mae ASC"],
        max_results=1,
    )
    if runs.empty:
        runs = mlflow.search_runs(
            experiment_ids=[exp.experiment_id],
            filter_string="tags.run_kind = 'optuna_trial' AND tags.state = 'COMPLETE'",
            order_by=["metrics.best_val_mae ASC"],
            max_results=1,
        )
    if runs.empty:
        raise FileNotFoundError("No completed Optuna trial found in MLflow. Run tune.py first.")
    return str(runs.iloc[0]["run_id"])


def plot_pred_vs_actual(y_true: np.ndarray, y_pred: np.ndarray, save_path: Path) -> Path:
    """Save predicted-vs-actual scatter plot on test laps."""
    rng = np.random.default_rng(config.SEED)
    n = len(y_true)
    idx = rng.choice(n, size=min(n, 4000), replace=False)

    fig, ax = plt.subplots(figsize=(6.4, 5.4), facecolor="#171a21")
    ax.set_facecolor("#171a21")
    ax.scatter(y_true[idx], y_pred[idx], s=8, alpha=0.45, color="#56B4E9", edgecolors="none", label="Test laps (sample)")
    lo = float(np.quantile(y_true, 0.005))
    hi = float(np.quantile(y_true, 0.995))
    ax.plot([lo, hi], [lo, hi], color="#e10600", linestyle="--", linewidth=1.6, label="Perfect (y = x)")
    ax.set_xlim(lo, hi)
    ax.set_ylim(min(lo, float(y_pred.min()) - 0.2), max(hi, float(y_pred.max()) + 0.2))
    ax.set_title("Predicted vs Actual delta_s (Test Set)", color="#e8eaf0")
    ax.set_xlabel("Actual delta_s (s)", color="#98a0b3")
    ax.set_ylabel("Predicted delta_s (s)", color="#98a0b3")
    ax.tick_params(colors="#98a0b3")
    for spine in ax.spines.values():
        spine.set_color("#2a2f3a")
    ax.grid(color="#2a2f3a", linewidth=0.6)
    ax.legend(facecolor="#1e222b", edgecolor="#2a2f3a", labelcolor="#e8eaf0")

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(save_path, dpi=140, facecolor="#171a21")
    plt.close(fig)
    return save_path


def plot_residuals(residuals: np.ndarray, save_path: Path) -> Path:
    """Save residual histogram (prediction - actual) on test laps."""
    lo, hi = np.quantile(residuals, [0.005, 0.995])
    clipped = residuals[(residuals >= lo) & (residuals <= hi)]

    fig, ax = plt.subplots(figsize=(6.8, 4.4), facecolor="#171a21")
    ax.set_facecolor("#171a21")
    ax.hist(clipped, bins=50, color="#E69F00", edgecolor="#171a21", alpha=0.9)
    ax.axvline(0.0, color="#e10600", linestyle="--", linewidth=1.6, label="Zero error")
    ax.set_title("Residual Distribution (pred - actual, Test Set)", color="#e8eaf0")
    ax.set_xlabel("Residual (s)", color="#98a0b3")
    ax.set_ylabel("Lap count", color="#98a0b3")
    ax.tick_params(colors="#98a0b3")
    for spine in ax.spines.values():
        spine.set_color("#2a2f3a")
    ax.grid(color="#2a2f3a", linewidth=0.6, axis="y")
    ax.legend(facecolor="#1e222b", edgecolor="#2a2f3a", labelcolor="#e8eaf0")

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(save_path, dpi=140, facecolor="#171a21")
    plt.close(fig)
    return save_path


def _error_breakdowns(test_df: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray) -> tuple[list[dict], list[dict]]:
    """Compute MAE and RMSE grouped by tyre compound and tyre age bucket."""
    work = test_df[["compound", "tyre_age"]].copy()
    work["err"] = y_pred - y_true
    work["abs_err"] = np.abs(work["err"])
    work["sq_err"] = work["err"] ** 2

    by_compound = []
    for comp, grp in work.groupby("compound"):
        by_compound.append({
            "compound": str(comp),
            "n": int(len(grp)),
            "mae": round(float(grp["abs_err"].mean()), 5),
            "rmse": round(float(np.sqrt(grp["sq_err"].mean())), 5),
            "mean_bias": round(float(grp["err"].mean()), 5),
        })
    by_compound.sort(key=lambda r: r["compound"])

    bins = [0, 5, 10, 15, 20, 30, 100]
    labels = ["1-5", "6-10", "11-15", "16-20", "21-30", "31+"]
    work["age_bin"] = pd.cut(work["tyre_age"], bins=bins, labels=labels, right=True)
    by_age = []
    for b, grp in work.groupby("age_bin", observed=False):
        if len(grp) == 0:
            continue
        by_age.append({
            "age_bin": str(b),
            "n": int(len(grp)),
            "mae": round(float(grp["abs_err"].mean()), 5),
            "rmse": round(float(np.sqrt(grp["sq_err"].mean())), 5),
            "mean_bias": round(float(grp["err"].mean()), 5),
        })
    return by_compound, by_age


def evaluate_once(best_run_id: str | None = None, guard_path: Path = config.TEST_GUARD_PATH) -> dict:
    """Load the best MLflow model and evaluate it on TEST exactly once per (run, dataset_version)."""
    seed_everything(config.SEED)

    run_id = best_run_id or find_best_run_id()
    dataset_version = config.get_dataset_version()
    check_test_guard(guard_path, best_run_id=run_id, dataset_version=dataset_version)
    exp_id = setup_mlflow()

    arrays, _preprocessor, meta = prepare_data(save_artifacts=False)
    baseline = compute_baseline(arrays["y_train"], arrays["y_val"], arrays["y_test"])

    model = mlflow.pytorch.load_model(f"runs:/{run_id}/model")
    test_loader = make_test_loader(arrays["X_test"], arrays["y_test"])
    loss_fn = make_loss_fn()
    eval_res = evaluate_loader(model, test_loader, loss_fn)

    test_mae = float(eval_res["mae"])
    test_rmse = float(eval_res["rmse"])
    test_loss = float(eval_res["loss"])
    base_mae = float(baseline["test_mae"])
    base_rmse = float(baseline["test_rmse"])
    improvement_pct = (base_mae - test_mae) / base_mae * 100.0 if base_mae > 0 else 0.0

    y_true = eval_res["y_true"]
    y_pred = eval_res["y_pred"]
    residuals = y_pred - y_true

    by_compound, by_age = _error_breakdowns(arrays["test_df"], y_true, y_pred)

    # Deterministic scatter sample for interactive dashboard charts
    rng = np.random.default_rng(config.SEED)
    sample_n = min(len(y_true), 1200)
    idx = rng.choice(len(y_true), size=sample_n, replace=False)
    scatter_rows = [
        {
            "actual": round(float(y_true[i]), 4),
            "predicted": round(float(y_pred[i]), 4),
            "residual": round(float(residuals[i]), 4),
            "compound": str(arrays["test_df"].iloc[i]["compound"]),
            "tyre_age": int(arrays["test_df"].iloc[i]["tyre_age"]),
        }
        for i in idx
    ]

    # Residual histogram bins for Chart.js
    lo, hi = np.quantile(residuals, [0.005, 0.995])
    counts, edges = np.histogram(residuals[(residuals >= lo) & (residuals <= hi)], bins=30)
    hist_rows = [
        {
            "bin_start": round(float(edges[i]), 3),
            "bin_end": round(float(edges[i + 1]), 3),
            "label": f"{edges[i]:.2f}",
            "count": int(counts[i]),
        }
        for i in range(len(counts))
    ]

    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    scatter_png = plot_pred_vs_actual(y_true, y_pred, config.OUTPUTS_DIR / "pred_vs_actual.png")
    resid_png = plot_residuals(residuals, config.OUTPUTS_DIR / "residuals.png")

    with mlflow.start_run(experiment_id=exp_id, run_name="final_test") as test_run:
        test_run_id = test_run.info.run_id
        mlflow.set_tags({
            "run_kind": "final_test",
            "model_type": "TyreMLP",
            "dataset_version": dataset_version,
            "git_commit": get_git_commit(),
            "seed": str(config.SEED),
            "source_best_run_id": run_id,
        })
        mlflow.log_metrics({
            "test_mae": test_mae,
            "test_rmse": test_rmse,
            "test_huber_loss": test_loss,
            "baseline_test_mae": base_mae,
            "baseline_test_rmse": base_rmse,
            "improvement_pct": improvement_pct,
            "test_rows": float(len(y_true)),
            "test_races": float(meta["splits"]["test"]["races"]),
        })
        mlflow.log_artifact(str(scatter_png))
        mlflow.log_artifact(str(resid_png))

        results = {
            "final_test_run_id": test_run_id,
            "best_run_id": run_id,
            "test_rows": int(len(y_true)),
            "test_races": int(meta["splits"]["test"]["races"]),
            "test_mae": round(test_mae, 6),
            "test_rmse": round(test_rmse, 6),
            "test_huber_loss": round(test_loss, 6),
            "baseline_train_mean": round(float(baseline["train_mean"]), 6),
            "baseline_test_mae": round(base_mae, 6),
            "baseline_test_rmse": round(base_rmse, 6),
            "improvement_pct": round(improvement_pct, 3),
            "residual_summary": {
                "mean": round(float(np.mean(residuals)), 5),
                "std": round(float(np.std(residuals)), 5),
                "median": round(float(np.median(residuals)), 5),
                "p05": round(float(np.quantile(residuals, 0.05)), 5),
                "p95": round(float(np.quantile(residuals, 0.95)), 5),
            },
            "by_compound": by_compound,
            "by_age_bin": by_age,
            "scatter_sample": scatter_rows,
            "residual_histogram": hist_rows,
        }
        config.TEST_RESULTS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
        mlflow.log_artifact(str(config.TEST_RESULTS_PATH))

    # Persist guard so test set can never be evaluated a second time for this run/dataset
    write_test_guard(test_run_id, run_id, guard_path=guard_path, dataset_version=dataset_version)

    # Refresh AST code map
    from src.build_code_map import build_code_map
    build_code_map()

    print("=== Final Test Evaluation Complete (SINGLE USE) ===")
    print(f"final_test run ID:  {test_run_id}")
    print(f"Loaded best run ID: {run_id}")
    print(f"Test MAE:           {test_mae:.4f} s")
    print(f"Baseline test MAE:  {base_mae:.4f} s")
    print(f"Improvement:        {improvement_pct:.2f}%")
    print(f"Test RMSE:          {test_rmse:.4f} s (baseline {base_rmse:.4f} s)")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate best MLflow model on TEST set once.")
    parser.add_argument("--run-id", type=str, default=None, help="Explicit MLflow run ID to load.")
    args = parser.parse_args()
    evaluate_once(best_run_id=args.run_id)


if __name__ == "__main__":
    main()
