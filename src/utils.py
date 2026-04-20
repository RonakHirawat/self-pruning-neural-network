"""
utils.py
========
Visualisation, reporting, and utility helpers.

Functions:
  - set_seed():               Fix global RNG seeds for reproducibility.
  - load_config():            Parse YAML config file.
  - plot_gate_distributions() Plot gate value histograms per λ.
  - plot_sparsity_accuracy(): Scatter/bar plot of sparsity vs accuracy.
  - plot_training_curves():   Loss & accuracy curves over epochs.
  - print_results_table():    Pretty ASCII results table.
  - save_pruned_model():      Save a hard-pruned (masked) model.
"""

import random
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import yaml
import matplotlib
matplotlib.use("Agg")          # headless backend – safe on all platforms
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from src.model import SelfPruningNet


# ─────────────────────────────────────────────────────────────────────────────
# Seeding
# ─────────────────────────────────────────────────────────────────────────────

def set_seed(seed: int = 42) -> None:
    """Fix Python, NumPy and PyTorch seeds for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ─────────────────────────────────────────────────────────────────────────────
# Config loader
# ─────────────────────────────────────────────────────────────────────────────

def load_config(path: str = "configs/config.yaml") -> dict:
    """Parse a YAML config file and return as a nested dict."""
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    return cfg


# ─────────────────────────────────────────────────────────────────────────────
# Plot helpers
# ─────────────────────────────────────────────────────────────────────────────

_PALETTE = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B2"]


def plot_gate_distributions(
    models: Dict[float, SelfPruningNet],
    save_path: str = "./outputs/gate_distributions.png",
    dpi: int = 150,
) -> None:
    """
    Histogram of gate values for each trained model (λ value).

    Args:
        models:    {lambda_value: trained_model}
        save_path: Output file path.
        dpi:       Figure resolution.
    """
    n = len(models)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4), sharey=True)
    if n == 1:
        axes = [axes]

    for ax, (lam, model), color in zip(axes, models.items(), _PALETTE):
        gates = model.all_gate_values().cpu().numpy()
        ax.hist(gates, bins=60, color=color, alpha=0.85, edgecolor="white", linewidth=0.4)
        ax.axvline(x=0.01, color="red", linestyle="--", linewidth=1.2, label="threshold=0.01")
        ax.set_title(f"λ = {lam:.0e}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Gate Value", fontsize=10)
        ax.set_ylabel("Count" if ax == axes[0] else "", fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)

        # Annotate % pruned
        pct_pruned = (gates < 0.01).mean() * 100
        ax.text(
            0.97, 0.95, f"Pruned: {pct_pruned:.1f}%",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=9, color="red",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.7),
        )

    fig.suptitle("Gate Value Distributions per λ", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"[Plot] Saved gate distributions → {save_path}")


def plot_sparsity_accuracy(
    results: List[Dict],
    save_path: str = "./outputs/sparsity_accuracy.png",
    dpi: int = 150,
) -> None:
    """
    Dual-panel plot: (left) sparsity bar chart, (right) accuracy bar chart,
    with a scatter overlay showing the tradeoff.

    Args:
        results:   List of dicts with keys 'lambda', 'accuracy', 'sparsity'.
        save_path: Output path.
        dpi:       Figure resolution.
    """
    lambdas   = [r["lambda"]   for r in results]
    accs      = [r["accuracy"] * 100 for r in results]
    sparsities = [r["sparsity"] * 100 for r in results]
    labels    = [f"{l:.0e}" for l in lambdas]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # ── Left: bar chart of both metrics ───────────────────────────────
    x = np.arange(len(lambdas))
    w = 0.38
    axes[0].bar(x - w/2, accs,       width=w, label="Accuracy (%)",  color=_PALETTE[0], alpha=0.85)
    axes[0].bar(x + w/2, sparsities, width=w, label="Sparsity (%)", color=_PALETTE[1], alpha=0.85)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=10)
    axes[0].set_xlabel("Lambda (λ)", fontsize=11)
    axes[0].set_ylabel("Percentage (%)", fontsize=11)
    axes[0].set_title("Accuracy & Sparsity vs Lambda", fontsize=12, fontweight="bold")
    axes[0].legend(fontsize=10)
    axes[0].grid(axis="y", alpha=0.3)

    for i, (a, s) in enumerate(zip(accs, sparsities)):
        axes[0].text(i - w/2, a + 0.5, f"{a:.1f}", ha="center", va="bottom", fontsize=8)
        axes[0].text(i + w/2, s + 0.5, f"{s:.1f}", ha="center", va="bottom", fontsize=8)

    # ── Right: sparsity-accuracy tradeoff scatter ─────────────────────
    sc = axes[1].scatter(sparsities, accs, c=_PALETTE[:len(lambdas)], s=120, zorder=3)
    for i, lbl in enumerate(labels):
        axes[1].annotate(
            f"λ={lbl}",
            (sparsities[i], accs[i]),
            textcoords="offset points", xytext=(8, 4),
            fontsize=9,
        )
    axes[1].plot(sparsities, accs, "--", color="gray", alpha=0.5, linewidth=1)
    axes[1].set_xlabel("Sparsity (%)", fontsize=11)
    axes[1].set_ylabel("Test Accuracy (%)", fontsize=11)
    axes[1].set_title("Sparsity–Accuracy Tradeoff", fontsize=12, fontweight="bold")
    axes[1].grid(alpha=0.3)

    fig.suptitle("Self-Pruning Network: Effect of Sparsity Regulariser", fontsize=13, fontweight="bold")
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"[Plot] Saved sparsity-accuracy tradeoff → {save_path}")


def plot_training_curves(
    histories: Dict[float, Dict[str, List[float]]],
    save_path: str = "./outputs/training_curves.png",
    dpi: int = 150,
) -> None:
    """
    Training loss and validation accuracy curves for each λ run.

    Args:
        histories: {lambda_value: history_dict_from_Trainer.train()}
        save_path: Output path.
        dpi:       Figure resolution.
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for (lam, hist), color in zip(histories.items(), _PALETTE):
        label = f"λ={lam:.0e}"
        epochs = range(1, len(hist["train_loss"]) + 1)
        axes[0].plot(epochs, hist["train_loss"], color=color, label=label)
        axes[1].plot(epochs, [v * 100 for v in hist["val_acc"]], color=color, label=label)

    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Total Train Loss")
    axes[0].set_title("Training Loss Curves", fontweight="bold")
    axes[0].legend(); axes[0].grid(alpha=0.3)

    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Val Accuracy (%)")
    axes[1].set_title("Validation Accuracy Curves", fontweight="bold")
    axes[1].legend(); axes[1].grid(alpha=0.3)

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"[Plot] Saved training curves → {save_path}")


def plot_layer_sparsity(
    models: Dict[float, SelfPruningNet],
    save_path: str = "./outputs/layer_sparsity.png",
    dpi: int = 150,
    threshold: float = 1e-2,
) -> None:
    """Heatmap of per-layer sparsity for each λ."""
    lambdas = list(models.keys())
    all_layers = list(next(iter(models.values())).layer_sparsities(threshold).keys())
    data = np.array([
        [v * 100 for v in models[lam].layer_sparsities(threshold).values()]
        for lam in lambdas
    ])

    fig, ax = plt.subplots(figsize=(8, 4))
    im = ax.imshow(data, cmap="YlOrRd", aspect="auto", vmin=0, vmax=100)
    ax.set_xticks(range(len(all_layers)))
    ax.set_xticklabels(all_layers, rotation=30, ha="right")
    ax.set_yticks(range(len(lambdas)))
    ax.set_yticklabels([f"λ={l:.0e}" for l in lambdas])
    plt.colorbar(im, ax=ax, label="Sparsity (%)")
    ax.set_title("Per-Layer Sparsity (%) by Lambda", fontweight="bold")

    for i in range(len(lambdas)):
        for j in range(len(all_layers)):
            ax.text(j, i, f"{data[i,j]:.0f}%", ha="center", va="center", fontsize=9)

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"[Plot] Saved layer sparsity heatmap → {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Console results table
# ─────────────────────────────────────────────────────────────────────────────

def print_results_table(results: List[Dict]) -> None:
    """Pretty-print a comparison table of λ sweep results."""
    header = f"{'Lambda':>10} | {'Test Acc (%)':>12} | {'Sparsity (%)':>13}"
    sep    = "-" * len(header)
    print(f"\n{sep}\n{header}\n{sep}")
    for r in results:
        print(
            f"{r['lambda']:>10.0e} | "
            f"{r['accuracy']*100:>12.2f} | "
            f"{r['sparsity']*100:>13.2f}"
        )
    print(sep)


# ─────────────────────────────────────────────────────────────────────────────
# Pruned model export
# ─────────────────────────────────────────────────────────────────────────────

def save_pruned_model(
    model: SelfPruningNet,
    lambda_val: float,
    save_dir: str = "./checkpoints",
    threshold: float = 1e-2,
) -> None:
    """
    Save a hard-pruned snapshot: weights with gate < threshold are zeroed out.

    The hard-pruned weights are saved as a separate state dict. This snapshot
    can be loaded into a standard model for inference without gate parameters.

    Args:
        model:     Trained SelfPruningNet.
        lambda_val: λ used during training (used in filename).
        save_dir:  Directory to save.
        threshold: Gate threshold for hard pruning.
    """
    pruned_state = {}
    for name, param in model.state_dict().items():
        if "weight" in name and "gate" not in name:
            # Find corresponding gate tensor
            gate_name = name.replace("weight", "gate_scores")
            if gate_name in model.state_dict():
                gate_vals = torch.sigmoid(model.state_dict()[gate_name])
                mask = (gate_vals >= threshold).float()
                pruned_state[name] = param * mask
            else:
                pruned_state[name] = param
        else:
            pruned_state[name] = param

    path = Path(save_dir) / f"pruned_model_lambda{lambda_val:.0e}.pth"
    torch.save(pruned_state, path)
    print(f"[Export] Hard-pruned model saved → {path}")
