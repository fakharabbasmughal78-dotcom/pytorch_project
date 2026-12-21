"""
train.py - explicit PyTorch training loop with HuberLoss, validation mode switching,
ReduceLROnPlateau, early stopping with best-weight restoration, overfitting detection,
and loss curve plotting.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from src import config


def make_loss_fn(delta: float = config.HUBER_DELTA) -> nn.HuberLoss:
    """
    Create HuberLoss(delta=1.0).

    Why HuberLoss instead of MSE or L1?
      - MSE squares residuals (e^2), so rare drying-track/traffic outliers like
        delta_s = -26s or +19s dominate the gradient and destabilise training.
      - L1 (|e|) is robust to outliers, but its gradient jumps abruptly at e=0,
        which slows smooth convergence near the optimum.
      - Huber behaves quadratically (0.5 * e^2) when |e| <= delta for smooth gradients
        near zero, and linearly (delta * (|e| - 0.5 * delta)) when |e| > delta so
        extreme lap outliers cannot pull the weights off course.
    """
    return nn.HuberLoss(delta=delta)


def make_optimizer(
    model: nn.Module,
    optimizer_name: str,
    lr: float,
    weight_decay: float,
) -> torch.optim.Optimizer:
    """Instantiate Adam or AdamW optimizer."""
    if optimizer_name == "Adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    if optimizer_name == "AdamW":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    raise ValueError(f"Unsupported optimizer: {optimizer_name}")


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
) -> float:
    """Run one full training pass with explicit, commented PyTorch steps."""
    model.train()  # enable dropout during training
    total_loss = 0.0
    total_samples = 0

    for xb, yb in loader:
        # 1. zero_grad: clear gradients accumulated from the previous batch
        #    (PyTorch adds new gradients onto .grad by default).
        optimizer.zero_grad()

        # 2. forward: compute predicted delta_s for the current mini-batch.
        preds = model(xb)

        # 3. loss: measure batch HuberLoss between predictions and targets.
        loss = loss_fn(preds, yb)

        # 4. backward: compute d(loss)/d(param) for every trainable weight.
        loss.backward()

        # 5. step: update parameters using the optimizer's gradient step.
        optimizer.step()

        batch_n = xb.size(0)
        total_loss += float(loss.item()) * batch_n
        total_samples += batch_n

    return total_loss / max(total_samples, 1)


def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
) -> dict:
    """Evaluate a DataLoader with model.eval() and torch.no_grad(), then restore train mode."""
    was_training = getattr(model, "training", False)
    # Switch to eval mode so dropout is disabled during scoring.
    try:
        model.eval()
    except NotImplementedError:
        pass

    total_loss = 0.0
    total_samples = 0
    preds_all: list[np.ndarray] = []
    targets_all: list[np.ndarray] = []

    # Disable autograd tracking: saves memory and speeds up validation/testing.
    with torch.no_grad():
        for xb, yb in loader:
            preds = model(xb)
            loss = loss_fn(preds, yb)
            batch_n = xb.size(0)
            total_loss += float(loss.item()) * batch_n
            total_samples += batch_n
            preds_all.append(preds.numpy().reshape(-1))
            targets_all.append(yb.numpy().reshape(-1))

    # Restore training mode so subsequent training steps keep dropout active.
    if was_training:
        try:
            model.train()
        except NotImplementedError:
            pass

    y_pred = np.concatenate(preds_all) if preds_all else np.array([], dtype=np.float32)
    y_true = np.concatenate(targets_all) if targets_all else np.array([], dtype=np.float32)
    err = y_pred - y_true
    return {
        "loss": total_loss / max(total_samples, 1),
        "mae": float(np.mean(np.abs(err))) if len(err) else 0.0,
        "rmse": float(np.sqrt(np.mean(err ** 2))) if len(err) else 0.0,
        "y_pred": y_pred,
        "y_true": y_true,
    }


def find_overfitting_epoch(history: list[dict]) -> int | None:
    """
    Find the first epoch where validation loss rises while training loss falls.
    Returns the 1-based epoch number, or None if never observed.
    """
    for prev, curr in zip(history, history[1:]):
        if curr["train_loss"] < prev["train_loss"] and curr["val_loss"] > prev["val_loss"]:
            return int(curr["epoch"])
    return None


def fit_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module | None = None,
    max_epochs: int = config.MAX_EPOCHS,
    patience: int = config.EARLY_STOP_PATIENCE,
    lr_patience: int = config.LR_SCHEDULER_PATIENCE,
    lr_factor: float = config.LR_SCHEDULER_FACTOR,
    epoch_callback: Callable[[int, dict], bool | None] | None = None,
) -> dict:
    """
    Train model with ReduceLROnPlateau and early stopping on val_mae,
    restoring the best weights at the end.
    """
    criterion = loss_fn if loss_fn is not None else make_loss_fn()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=lr_factor,
        patience=lr_patience,
    )

    best_val_mae = float("inf")
    best_val_loss = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    epochs_no_improve = 0
    history: list[dict] = []
    pruned = False

    for epoch in range(1, max_epochs + 1):
        lr_before = float(optimizer.param_groups[0]["lr"])
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion)
        val_metrics = evaluate_loader(model, val_loader, criterion)
        scheduler.step(val_metrics["loss"])

        record = {
            "epoch": epoch,
            "train_loss": float(train_loss),
            "val_loss": float(val_metrics["loss"]),
            "val_mae": float(val_metrics["mae"]),
            "val_rmse": float(val_metrics["rmse"]),
            "lr": lr_before,
        }
        history.append(record)

        if val_metrics["mae"] < best_val_mae:
            best_val_mae = float(val_metrics["mae"])
            best_val_loss = float(val_metrics["loss"])
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if epoch_callback is not None:
            should_prune = epoch_callback(epoch, record)
            if should_prune:
                pruned = True
                break

        if epochs_no_improve >= patience:
            break

    # Restore weights from the epoch with lowest validation MAE.
    model.load_state_dict(best_state)
    overfit_epoch = find_overfitting_epoch(history)

    return {
        "history": history,
        "best_epoch": int(best_epoch),
        "best_val_mae": float(best_val_mae),
        "best_val_loss": float(best_val_loss),
        "epochs_run": int(len(history)),
        "overfitting_epoch": overfit_epoch,
        "pruned": pruned,
    }


def plot_loss_curve(
    history: list[dict],
    best_epoch: int,
    overfit_epoch: int | None,
    save_path: Path,
    title: str = "Training vs Validation Huber Loss",
) -> Path:
    """Save a clean dark-themed loss curve PNG marking best epoch and overfitting epoch."""
    epochs = [h["epoch"] for h in history]
    train_l = [h["train_loss"] for h in history]
    val_l = [h["val_loss"] for h in history]

    fig, ax = plt.subplots(figsize=(7.5, 4.2), facecolor="#171a21")
    ax.set_facecolor("#171a21")
    ax.plot(epochs, train_l, color="#56B4E9", linewidth=2, label="Train loss")
    ax.plot(epochs, val_l, color="#E69F00", linewidth=2, label="Val loss")

    if best_epoch >= 1:
        ax.axvline(best_epoch, color="#e10600", linestyle="--", linewidth=1.6, label=f"Best epoch ({best_epoch})")
    if overfit_epoch is not None:
        ax.axvline(overfit_epoch, color="#CC79A7", linestyle=":", linewidth=1.5, label=f"Overfit epoch ({overfit_epoch})")

    ax.set_title(title, color="#e8eaf0", fontsize=12)
    ax.set_xlabel("Epoch", color="#98a0b3")
    ax.set_ylabel("Huber Loss (delta=1.0)", color="#98a0b3")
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
