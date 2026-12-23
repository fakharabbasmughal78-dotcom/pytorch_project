"""
tune.py - Optuna hyperparameter tuning with MLflow 3.x nested runs,
artifact logging on the best trial, and a regularisation ablation comparison
(with vs without regularisation) for overfitting analysis.
"""
from __future__ import annotations

import argparse
import copy
import json
import subprocess
import tempfile
from pathlib import Path

import joblib
import mlflow
import mlflow.pytorch
import numpy as np
import optuna
import torch
from mlflow.models import infer_signature

from src import config
from src.data import make_dataloaders, prepare_data, seed_everything
from src.model import TyreMLP, count_parameters, trace_batch
from src.train import fit_model, make_loss_fn, make_optimizer, plot_loss_curve


def get_git_commit() -> str:
    """Return the short git commit hash, or 'unknown' if unavailable."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=config.ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip() or "unknown"
    except Exception:
        return "unknown"


def setup_mlflow() -> str:
    """Configure MLflow SQLite tracking URI, activate experiment, and return experiment ID."""
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    exp = mlflow.get_experiment_by_name(config.MLFLOW_EXPERIMENT)
    if exp is None:
        exp_id = mlflow.create_experiment(
            name=config.MLFLOW_EXPERIMENT,
            artifact_location=config.MLFLOW_ARTIFACT_DIR.as_uri(),
        )
    else:
        exp_id = exp.experiment_id
    # Activate experiment globally so nested child runs inherit it (MLflow 3.x).
    mlflow.set_experiment(config.MLFLOW_EXPERIMENT)
    return exp_id


def suggest_hyperparams(trial: optuna.Trial) -> dict:
    """Sample one hyperparameter configuration from config.SEARCH_SPACE."""
    sp = config.SEARCH_SPACE
    return {
        "lr": float(trial.suggest_float("lr", sp["lr"]["low"], sp["lr"]["high"], log=True)),
        "n_layers": int(trial.suggest_int("n_layers", sp["n_layers"]["low"], sp["n_layers"]["high"])),
        "units": int(trial.suggest_categorical("units", sp["units"]["choices"])),
        "dropout": float(trial.suggest_float("dropout", sp["dropout"]["low"], sp["dropout"]["high"])),
        "weight_decay": float(
            trial.suggest_float("weight_decay", sp["weight_decay"]["low"], sp["weight_decay"]["high"], log=True)
        ),
        "batch_size": int(trial.suggest_categorical("batch_size", sp["batch_size"]["choices"])),
        "optimizer": str(trial.suggest_categorical("optimizer", sp["optimizer"]["choices"])),
    }


def _compute_importances(study: optuna.Study) -> dict[str, float]:
    """Compute Optuna parameter importances safely (needs >= 2 completed trials)."""
    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if len(completed) < 2:
        return {}
    try:
        imp = optuna.importance.get_param_importances(study)
        return {k: round(float(v), 6) for k, v in imp.items()}
    except Exception:
        return {}


def _run_overfit_ablation(
    best_params: dict,
    arrays: dict,
    input_dim: int,
    parent_run_id: str,
    common_tags: dict[str, str],
    overfit_epochs: int = config.OVERFIT_RUN_EPOCHS,
) -> dict:
    """
    Run best config WITH regularisation vs WITHOUT regularisation (dropout=0, weight_decay=0)
    as two nested MLflow runs to quantify the overfitting effect.
    """
    results = {}
    variants = [
        ("with_regularization", float(best_params["dropout"]), float(best_params["weight_decay"])),
        ("without_regularization", 0.0, 0.0),
    ]
    tmp_dir = config.OUTPUTS_DIR / "tmp_artifacts"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    for label, drop_val, wd_val in variants:
        seed_everything(config.SEED)
        cfg = {**best_params, "dropout": drop_val, "weight_decay": wd_val}
        train_loader, val_loader = make_dataloaders(
            arrays["X_train"], arrays["y_train"],
            arrays["X_val"], arrays["y_val"],
            batch_size=cfg["batch_size"],
            seed=config.SEED,
        )
        model = TyreMLP(
            input_dim=input_dim,
            n_layers=cfg["n_layers"],
            units=cfg["units"],
            dropout=drop_val,
        )
        optimizer = make_optimizer(model, cfg["optimizer"], cfg["lr"], wd_val)
        loss_fn = make_loss_fn()

        with mlflow.start_run(run_name=f"overfit_{label}", nested=True, experiment_id=mlflow.get_experiment_by_name(config.MLFLOW_EXPERIMENT).experiment_id) as run:
            mlflow.set_tags({**common_tags, "run_kind": "overfit_ablation", "variant": label})
            mlflow.log_params(cfg)
            mlflow.log_param("max_epochs", overfit_epochs)

            fit_res = fit_model(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                optimizer=optimizer,
                loss_fn=loss_fn,
                max_epochs=overfit_epochs,
                patience=overfit_epochs,  # run full window so divergence is visible
            )

            for rec in fit_res["history"]:
                ep = rec["epoch"]
                mlflow.log_metrics({
                    "train_loss": rec["train_loss"],
                    "val_loss": rec["val_loss"],
                    "val_mae": rec["val_mae"],
                    "val_rmse": rec["val_rmse"],
                    "lr": rec["lr"],
                }, step=ep)

            final_train = fit_res["history"][-1]["train_loss"]
            final_val = fit_res["history"][-1]["val_loss"]
            gen_gap = final_val - final_train
            mlflow.log_metrics({
                "best_val_mae": fit_res["best_val_mae"],
                "best_val_loss": fit_res["best_val_loss"],
                "best_epoch": float(fit_res["best_epoch"]),
                "final_train_loss": final_train,
                "final_val_loss": final_val,
                "generalization_gap": gen_gap,
            })
            if fit_res["overfitting_epoch"] is not None:
                mlflow.log_metric("overfitting_epoch", float(fit_res["overfitting_epoch"]))

            curve_path = tmp_dir / f"overfit_{label}_loss.png"
            plot_loss_curve(
                fit_res["history"],
                fit_res["best_epoch"],
                fit_res["overfitting_epoch"],
                curve_path,
                title=f"Overfit Check: {label.replace('_', ' ')}",
            )
            mlflow.log_artifact(str(curve_path))

            results[label] = {
                "run_id": run.info.run_id,
                "dropout": round(drop_val, 6),
                "weight_decay": round(wd_val, 8),
                "best_val_mae": round(fit_res["best_val_mae"], 6),
                "best_val_loss": round(fit_res["best_val_loss"], 6),
                "best_epoch": fit_res["best_epoch"],
                "overfitting_epoch": fit_res["overfitting_epoch"],
                "final_train_loss": round(final_train, 6),
                "final_val_loss": round(final_val, 6),
                "generalization_gap": round(gen_gap, 6),
                "history": fit_res["history"],
            }

    return results


def _log_best_model_bundle(
    best_run_id: str,
    best_params: dict,
    best_state: dict,
    arrays: dict,
    meta: dict,
    common_tags: dict[str, str],
) -> None:
    """Log the PyTorch model (signature + input_example), preprocessor, trace, and requirements into the best trial run."""
    input_dim = meta["input_dim"]
    best_model = TyreMLP(
        input_dim=input_dim,
        n_layers=best_params["n_layers"],
        units=best_params["units"],
        dropout=best_params["dropout"],
    )
    best_model.load_state_dict(best_state)
    best_model.eval()

    # Record real one-batch tensor shapes for the dashboard
    sample_x = torch.tensor(arrays["X_val"][: best_params["batch_size"]], dtype=torch.float32)
    trace = trace_batch(best_model, sample_x, save_path=config.BATCH_TRACE_PATH)

    input_example = arrays["X_val"][:5].astype(np.float32)
    with torch.no_grad():
        example_out = best_model(torch.tensor(input_example, dtype=torch.float32)).numpy()
    signature = infer_signature(input_example, example_out)

    with mlflow.start_run(run_id=best_run_id):
        mlflow.set_tags({**common_tags, "is_best_trial": "true"})
        mlflow.log_metrics({
            "baseline_train_mean": meta["baseline"]["train_mean"],
            "baseline_val_mae": meta["baseline"]["val_mae"],
            "baseline_val_rmse": meta["baseline"]["val_rmse"],
            "param_count": float(count_parameters(best_model)),
        })
        mlflow.pytorch.log_model(
            pytorch_model=best_model,
            name="model",
            input_example=input_example,
            signature=signature,
        )
        mlflow.log_artifact(str(config.PREPROCESSOR_PATH))
        mlflow.log_artifact(str(config.BATCH_TRACE_PATH))
        mlflow.log_artifact(str(config.SPLITS_PATH))
        req_path = config.ROOT / "requirements.txt"
        if req_path.exists():
            mlflow.log_artifact(str(req_path))
        mlflow.set_tag("trace_total_params", str(trace["total_params"]))


def run_tuning(n_trials: int = config.DEFAULT_TRIALS, max_epochs: int = config.MAX_EPOCHS) -> dict:
    """Execute the Optuna study, log parent + child MLflow runs, and run overfitting ablation."""
    seed_everything(config.SEED)
    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    arrays, _preprocessor, meta = prepare_data(save_artifacts=True)
    input_dim = meta["input_dim"]

    exp_id = setup_mlflow()
    git_commit = get_git_commit()
    dataset_version = config.get_dataset_version()
    common_tags = {
        "model_type": "TyreMLP",
        "dataset_version": dataset_version,
        "git_commit": git_commit,
        "seed": str(config.SEED),
    }

    best_tracker: dict = {
        "val_mae": float("inf"),
        "state": None,
        "params": None,
        "run_id": None,
        "trial_number": None,
        "best_epoch": None,
        "overfitting_epoch": None,
    }
    trial_records: list[dict] = []

    sampler = optuna.samplers.TPESampler(seed=config.SEED)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=5)
    study = optuna.create_study(direction="minimize", sampler=sampler, pruner=pruner)

    with tempfile.TemporaryDirectory() as tmp_str:
        tmp_dir = Path(tmp_str)
        with mlflow.start_run(experiment_id=exp_id, run_name=f"optuna_study_{n_trials}t") as parent_run:
            parent_run_id = parent_run.info.run_id
            mlflow.set_tags({**common_tags, "run_kind": "study_parent"})
            mlflow.log_params({
                "n_trials": n_trials,
                "max_epochs": max_epochs,
                "early_stop_patience": config.EARLY_STOP_PATIENCE,
                "huber_delta": config.HUBER_DELTA,
                "train_rows": meta["splits"]["train"]["rows"],
                "val_rows": meta["splits"]["val"]["rows"],
                "train_races": meta["splits"]["train"]["races"],
                "val_races": meta["splits"]["val"]["races"],
                "input_dim": input_dim,
            })
            mlflow.log_metrics({
                "baseline_val_mae": meta["baseline"]["val_mae"],
                "baseline_val_rmse": meta["baseline"]["val_rmse"],
            })

            def objective(trial: optuna.Trial) -> float:
                seed_everything(config.SEED + trial.number)
                params = suggest_hyperparams(trial)
                train_loader, val_loader = make_dataloaders(
                    arrays["X_train"], arrays["y_train"],
                    arrays["X_val"], arrays["y_val"],
                    batch_size=params["batch_size"],
                    seed=config.SEED + trial.number,
                )
                model = TyreMLP(
                    input_dim=input_dim,
                    n_layers=params["n_layers"],
                    units=params["units"],
                    dropout=params["dropout"],
                )
                optimizer = make_optimizer(model, params["optimizer"], params["lr"], params["weight_decay"])
                loss_fn = make_loss_fn()

                run_name = f"trial_{trial.number:03d}"
                with mlflow.start_run(run_name=run_name, nested=True, experiment_id=exp_id) as child_run:
                    mlflow.set_tags({**common_tags, "run_kind": "optuna_trial", "trial_number": str(trial.number)})
                    mlflow.log_params({**params, "max_epochs": max_epochs, "param_count": count_parameters(model)})

                    def _on_epoch(ep: int, rec: dict) -> bool:
                        mlflow.log_metrics({
                            "train_loss": rec["train_loss"],
                            "val_loss": rec["val_loss"],
                            "val_mae": rec["val_mae"],
                            "val_rmse": rec["val_rmse"],
                            "lr": rec["lr"],
                        }, step=ep)
                        trial.report(rec["val_mae"], step=ep)
                        return bool(trial.should_prune())

                    fit_res = fit_model(
                        model=model,
                        train_loader=train_loader,
                        val_loader=val_loader,
                        optimizer=optimizer,
                        loss_fn=loss_fn,
                        max_epochs=max_epochs,
                        patience=config.EARLY_STOP_PATIENCE,
                        epoch_callback=_on_epoch,
                    )

                    mlflow.log_metrics({
                        "best_val_mae": fit_res["best_val_mae"],
                        "best_val_loss": fit_res["best_val_loss"],
                        "best_epoch": float(fit_res["best_epoch"]),
                        "epochs_run": float(fit_res["epochs_run"]),
                    })
                    if fit_res["overfitting_epoch"] is not None:
                        mlflow.log_metric("overfitting_epoch", float(fit_res["overfitting_epoch"]))
                    mlflow.set_tag("state", "PRUNED" if fit_res["pruned"] else "COMPLETE")

                    # Save per-trial artifacts: loss_curve.png + config.json
                    curve_path = tmp_dir / f"{run_name}_loss_curve.png"
                    plot_loss_curve(
                        fit_res["history"],
                        fit_res["best_epoch"],
                        fit_res["overfitting_epoch"],
                        curve_path,
                        title=f"{run_name} (val MAE={fit_res['best_val_mae']:.4f}s)",
                    )
                    cfg_path = tmp_dir / f"{run_name}_config.json"
                    cfg_payload = {
                        "trial_number": trial.number,
                        "run_id": child_run.info.run_id,
                        "params": params,
                        "best_val_mae": fit_res["best_val_mae"],
                        "best_val_loss": fit_res["best_val_loss"],
                        "best_epoch": fit_res["best_epoch"],
                        "epochs_run": fit_res["epochs_run"],
                        "overfitting_epoch": fit_res["overfitting_epoch"],
                        "pruned": fit_res["pruned"],
                        "input_dim": input_dim,
                    }
                    cfg_path.write_text(json.dumps(cfg_payload, indent=2), encoding="utf-8")
                    mlflow.log_artifact(str(curve_path))
                    mlflow.log_artifact(str(cfg_path))

                    trial_records.append({
                        **cfg_payload,
                        "param_count": count_parameters(model),
                    })

                    if fit_res["pruned"]:
                        raise optuna.TrialPruned()

                    if fit_res["best_val_mae"] < best_tracker["val_mae"]:
                        best_tracker.update({
                            "val_mae": fit_res["best_val_mae"],
                            "state": copy.deepcopy(model.state_dict()),
                            "params": dict(params),
                            "run_id": child_run.info.run_id,
                            "trial_number": trial.number,
                            "best_epoch": fit_res["best_epoch"],
                            "overfitting_epoch": fit_res["overfitting_epoch"],
                        })
                    return fit_res["best_val_mae"]

            study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

            if best_tracker["run_id"] is None:
                raise RuntimeError("No Optuna trial completed successfully.")

            # Log overfitting ablation (with vs without regularisation) as nested runs
            overfit_results = _run_overfit_ablation(
                best_params=best_tracker["params"],
                arrays=arrays,
                input_dim=input_dim,
                parent_run_id=parent_run_id,
                common_tags=common_tags,
                overfit_epochs=min(config.OVERFIT_RUN_EPOCHS, max_epochs),
            )
            config.OVERFIT_SUMMARY_PATH.write_text(json.dumps(overfit_results, indent=2), encoding="utf-8")

            n_pruned = sum(1 for t in study.trials if t.state == optuna.trial.TrialState.PRUNED)
            n_complete = sum(1 for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE)
            importances = _compute_importances(study)

            summary = {
                "parent_run_id": parent_run_id,
                "best_run_id": best_tracker["run_id"],
                "best_trial_number": int(best_tracker["trial_number"]),
                "best_val_mae": round(float(best_tracker["val_mae"]), 6),
                "best_epoch": best_tracker["best_epoch"],
                "overfitting_epoch": best_tracker["overfitting_epoch"],
                "best_params": best_tracker["params"],
                "search_space": config.SEARCH_SPACE,
                "trials_requested": int(n_trials),
                "trials_completed": int(n_complete),
                "trials_pruned": int(n_pruned),
                "max_epochs": int(max_epochs),
                "baseline": meta["baseline"],
                "param_importances": importances,
                "git_commit": git_commit,
                "dataset_version": dataset_version,
                "trials": trial_records,
            }
            config.TUNING_SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

            mlflow.log_metrics({
                "best_val_mae": float(best_tracker["val_mae"]),
                "trials_completed": float(n_complete),
                "trials_pruned": float(n_pruned),
            })
            mlflow.set_tag("best_run_id", best_tracker["run_id"])
            mlflow.log_artifact(str(config.TUNING_SUMMARY_PATH))
            mlflow.log_artifact(str(config.OVERFIT_SUMMARY_PATH))

        # Re-open the best child run AFTER parent closes to attach the model bundle
        _log_best_model_bundle(
            best_run_id=best_tracker["run_id"],
            best_params=best_tracker["params"],
            best_state=best_tracker["state"],
            arrays=arrays,
            meta=meta,
            common_tags=common_tags,
        )

    # Automatically refresh AST code map
    from src.build_code_map import build_code_map
    build_code_map()

    print("=== Tuning Complete ===")
    print(f"Parent run ID:   {summary['parent_run_id']}")
    print(f"Best run ID:     {summary['best_run_id']} (trial {summary['best_trial_number']})")
    print(f"Best val MAE:    {summary['best_val_mae']:.4f} s (baseline {meta['baseline']['val_mae']:.4f} s)")
    print(f"Trials run:      {summary['trials_completed']} complete, {summary['trials_pruned']} pruned")
    print(f"Best params:     {summary['best_params']}")
    print(f"Overfit epoch:   {summary['overfitting_epoch']}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune F1 Tyre Degradation MLP with Optuna + MLflow.")
    parser.add_argument("--trials", type=int, default=config.DEFAULT_TRIALS, help="Number of Optuna trials.")
    parser.add_argument("--max-epochs", type=int, default=config.MAX_EPOCHS, help="Max epochs per trial.")
    args = parser.parse_args()
    run_tuning(n_trials=args.trials, max_epochs=args.max_epochs)


if __name__ == "__main__":
    main()
