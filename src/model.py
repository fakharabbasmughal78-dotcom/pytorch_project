"""
model.py - configurable PyTorch MLP for F1 tyre degradation regression
and trace_batch() to inspect tensor shapes after every layer.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn

from src import config


class TyreMLP(nn.Module):
    """Feed-forward MLP with 1-3 hidden layers (Linear -> ReLU -> Dropout) and 1 scalar output."""

    def __init__(
        self,
        input_dim: int,
        n_layers: int = 2,
        units: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        if not 1 <= n_layers <= 3:
            raise ValueError(f"n_layers must be between 1 and 3, got {n_layers}")
        self.input_dim = int(input_dim)
        self.n_layers = int(n_layers)
        self.units = int(units)
        self.dropout = float(dropout)

        layers: list[nn.Module] = []
        in_features = self.input_dim
        for _ in range(self.n_layers):
            layers.append(nn.Linear(in_features, self.units))
            layers.append(nn.ReLU())
            if self.dropout > 0.0:
                layers.append(nn.Dropout(p=self.dropout))
            in_features = self.units
        layers.append(nn.Linear(in_features, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters in a PyTorch module."""
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def trace_batch(
    model: TyreMLP,
    batch: torch.Tensor | tuple[torch.Tensor, ...],
    save_path: Path | None = config.BATCH_TRACE_PATH,
) -> dict:
    """
    Pass one real batch through the model and record the tensor shape,
    parameter count, min/max/mean after EVERY layer.
    """
    x = batch[0] if isinstance(batch, (tuple, list)) else batch
    was_training = model.training
    model.eval()

    steps: list[dict] = []
    with torch.no_grad():
        cur = x.to(dtype=torch.float32)
        steps.append({
            "index": 0,
            "layer": "Input",
            "module_type": "Tensor",
            "input_shape": list(cur.shape),
            "output_shape": list(cur.shape),
            "params": 0,
            "mean": round(float(cur.mean().item()), 4),
            "std": round(float(cur.std().item()), 4) if cur.numel() > 1 else 0.0,
            "min": round(float(cur.min().item()), 4),
            "max": round(float(cur.max().item()), 4),
        })

        for idx, layer in enumerate(model.net, start=1):
            in_shape = list(cur.shape)
            cur = layer(cur)
            out_shape = list(cur.shape)
            params = int(sum(p.numel() for p in layer.parameters()))
            if isinstance(layer, nn.Linear):
                label = f"Linear({layer.in_features} -> {layer.out_features})"
            elif isinstance(layer, nn.Dropout):
                label = f"Dropout(p={layer.p:.3f})"
            else:
                label = layer.__class__.__name__

            steps.append({
                "index": idx,
                "layer": label,
                "module_type": layer.__class__.__name__,
                "input_shape": in_shape,
                "output_shape": out_shape,
                "params": params,
                "mean": round(float(cur.mean().item()), 4),
                "std": round(float(cur.std().item()), 4) if cur.numel() > 1 else 0.0,
                "min": round(float(cur.min().item()), 4),
                "max": round(float(cur.max().item()), 4),
            })

    if was_training:
        model.train()

    trace = {
        "batch_size": int(x.shape[0]),
        "input_dim": int(x.shape[1]),
        "total_params": count_parameters(model),
        "n_layers": model.n_layers,
        "units": model.units,
        "dropout": round(model.dropout, 4),
        "layers": steps,
    }
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(json.dumps(trace, indent=2), encoding="utf-8")
    return trace
