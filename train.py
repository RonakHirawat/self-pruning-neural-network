"""
train.py
========
Entry point for the Self-Pruning Neural Network experiment.

Usage:
    python train.py                        # uses configs/config.yaml
    python train.py --config configs/config.yaml
    python train.py --lambda_sweep 0 1e-4 1e-3 5e-3
    python train.py --epochs 50 --batch_size 128

What it does:
  1. Loads hyperparameters from YAML config (overridable via CLI).
  2. Downloads CIFAR-10 and builds DataLoaders.
  3. For each λ in the sweep:
       a. Builds a fresh SelfPruningNet.
       b. Trains with composite loss: CrossEntropy + λ * SparsityLoss.
       c. Saves best checkpoint.
       d. Evaluates on test set (accuracy + sparsity).
  4. Generates plots:
       - Gate value distributions.
       - Sparsity vs accuracy tradeoff.
       - Training curves.
       - Per-layer sparsity heatmap.
  5. Prints results table.
"""

import argparse
import sys
import torch
from pathlib import Path

# ── ensure project root is on path ───────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))

from src.dataset  import get_cifar10_loaders
from src.model    import SelfPruningNet
from src.trainer  import Trainer, evaluate
from src.utils    import (
    set_seed, load_config,
    plot_gate_distributions, plot_sparsity_accuracy,
    plot_training_curves, plot_layer_sparsity,
    print_results_table, save_pruned_model,
)


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Self-Pruning NN – Lambda Sweep")
    parser.add_argument("--config",       default="configs/config.yaml")
    parser.add_argument("--lambda_sweep", nargs="+", type=float, default=None,
                        help="Override lambda values from config.")
    parser.add_argument("--epochs",       type=int,   default=None)
    parser.add_argument("--batch_size",   type=int,   default=None)
    parser.add_argument("--lr",           type=float, default=None)
    parser.add_argument("--seed",         type=int,   default=None)
    return parser.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    # ── Config ───────────────────────────────────────────────────────
    cfg = load_config(args.config)

    # CLI overrides — all numeric values explicitly cast to correct types
    # so PyYAML scientific notation strings (e.g. "1e-3") never cause TypeErrors
    epochs       = int(args.epochs     or cfg["training"]["epochs"])
    batch_size   = int(args.batch_size or cfg["training"]["batch_size"])
    lr           = float(args.lr       or cfg["training"]["learning_rate"])
    weight_decay = float(cfg["training"]["weight_decay"])
    seed         = int(args.seed       or cfg["training"]["seed"])
    lambdas      = [float(l) for l in (args.lambda_sweep or cfg["lambda_sweep"])]

    set_seed(seed)

    # ── Device: GPU first, CPU fallback with warning ──────────────────
    if torch.cuda.is_available():
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        total_mem = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
        print(f"\n[Device] ✓ GPU detected : {gpu_name}  ({total_mem:.1f} GB VRAM)")
        print(f"[Device]   CUDA version  : {torch.version.cuda}")
        torch.backends.cudnn.benchmark = True   # faster training with fixed input size
    else:
        device = torch.device("cpu")
        print("\n[Device] ⚠  No CUDA-capable GPU found — falling back to CPU.")
        print("[Device]    Training will be significantly slower.")
        print("[Device]    To enable GPU: https://pytorch.org/get-started/locally/\n")

    print(f"[Config] Device: {device} | Epochs: {epochs} | Batch: {batch_size} | Seed: {seed}")
    print(f"[Config] Lambda sweep: {lambdas}\n")

    # ── Data ─────────────────────────────────────────────────────────
    train_loader, val_loader, test_loader = get_cifar10_loaders(
        root=cfg["dataset"]["root"],
        batch_size=batch_size,
        train_split=cfg["dataset"]["train_split"],
        num_workers=cfg["dataset"]["num_workers"],
        seed=seed,
    )

    # ── Sweep ─────────────────────────────────────────────────────────
    results: list        = []
    histories: dict      = {}
    trained_models: dict = {}

    for lam in lambdas:
        # Fresh model for each λ — moved to GPU immediately after construction
        model = SelfPruningNet(
            input_dim=cfg["dataset"]["input_size"],
            hidden_dims=cfg["model"]["hidden_dims"],
            num_classes=cfg["dataset"]["num_classes"],
            dropout_rate=cfg["model"]["dropout_rate"],
            gate_init_mean=cfg["model"]["gate_init_mean"],
            gate_init_std=cfg["model"]["gate_init_std"],
        ).to(device)   # ← push entire model (weights + gates) to GPU

        param_info = model.count_parameters()
        print(
            f"[Model] Params → "
            f"Weights: {param_info['weight_params']:,} | "
            f"Gates: {param_info['gate_params']:,} | "
            f"Total: {param_info['total_params']:,}"
        )

        if torch.cuda.is_available():
            mem_mb = torch.cuda.memory_allocated(device) / 1024 ** 2
            print(f"[Device] GPU memory after model load: {mem_mb:.1f} MB")

        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            lambda_sparse=lam,
            lr=lr,
            weight_decay=weight_decay,
            epochs=epochs,
            device=device,           # ← Trainer moves all batches to this device
            checkpoint_dir=cfg["checkpoints"]["save_dir"],
            log_dir=cfg["logging"]["log_dir"],
            print_every=cfg["logging"]["print_every"],
            gate_threshold=cfg["training"]["gate_threshold"],
        )

        history = trainer.train()
        histories[lam] = history

        # Load best checkpoint for evaluation
        trainer.load_best_checkpoint()

        # Evaluate on test set
        test_metrics = evaluate(
            model=model,
            loader=test_loader,
            device=device,
            gate_threshold=cfg["training"]["gate_threshold"],
        )
        test_metrics["lambda"] = lam

        results.append(test_metrics)
        trained_models[lam] = model

        print(
            f"\n[Test] λ={lam:.0e} → "
            f"Accuracy: {test_metrics['accuracy']*100:.2f}%  "
            f"Sparsity: {test_metrics['sparsity']*100:.1f}%\n"
        )

        # Save hard-pruned model
        save_pruned_model(
            model=model,
            lambda_val=lam,
            save_dir=cfg["checkpoints"]["save_dir"],
            threshold=cfg["training"]["gate_threshold"],
        )

        # Free GPU memory before the next λ run
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ── Results table ─────────────────────────────────────────────────
    print_results_table(results)

    # ── Visualisations ────────────────────────────────────────────────
    out_dir = cfg["output"]["results_dir"]
    dpi     = cfg["output"]["plot_dpi"]

    plot_gate_distributions(trained_models,
        save_path=f"{out_dir}/gate_distributions.png", dpi=dpi)

    plot_sparsity_accuracy(results,
        save_path=f"{out_dir}/sparsity_accuracy.png", dpi=dpi)

    plot_training_curves(histories,
        save_path=f"{out_dir}/training_curves.png", dpi=dpi)

    plot_layer_sparsity(trained_models,
        save_path=f"{out_dir}/layer_sparsity.png", dpi=dpi,
        threshold=cfg["training"]["gate_threshold"])

    print("\n✓ All done. Check ./outputs/ for plots and ./checkpoints/ for saved models.\n")


if __name__ == "__main__":
    main()