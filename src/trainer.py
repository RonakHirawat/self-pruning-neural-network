"""
trainer.py
==========
Training and evaluation logic for the Self-Pruning Neural Network.

Key responsibilities:
  - Full training loop (forward → loss → backward → step).
  - Composite loss: CrossEntropy + λ * SparsityLoss.
  - Validation pass after each epoch.
  - Model checkpoint saving (best val accuracy).
  - TensorBoard logging (optional).
  - Per-epoch console logging.
"""

import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from src.model import SelfPruningNet


# ─────────────────────────────────────────────────────────────────────────────
# Helper: AverageMeter
# ─────────────────────────────────────────────────────────────────────────────

class AverageMeter:
    """Tracks a running average of a scalar metric."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


# ─────────────────────────────────────────────────────────────────────────────
# Trainer
# ─────────────────────────────────────────────────────────────────────────────

class Trainer:
    """
    Encapsulates training, validation, and checkpointing.

    Args:
        model:          SelfPruningNet instance.
        train_loader:   DataLoader for training split.
        val_loader:     DataLoader for validation split.
        lambda_sparse:  Weight of the sparsity regulariser (λ).
        lr:             Adam learning rate.
        weight_decay:   Adam weight-decay.
        epochs:         Number of training epochs.
        device:         torch.device.
        checkpoint_dir: Directory to save best checkpoints.
        log_dir:        TensorBoard log directory.
        print_every:    Log console output every N epochs.
        gate_threshold: Gate value below which a weight is "pruned".
    """

    def __init__(
        self,
        model: SelfPruningNet,
        train_loader: DataLoader,
        val_loader: DataLoader,
        lambda_sparse: float = 1e-3,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        epochs: int = 30,
        device: Optional[torch.device] = None,
        checkpoint_dir: str = "./checkpoints",
        log_dir: str = "./logs",
        print_every: int = 5,
        gate_threshold: float = 1e-2,
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.lambda_sparse = lambda_sparse
        self.epochs = epochs
        self.print_every = print_every
        self.gate_threshold = gate_threshold

        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.model.to(self.device)

        # ── Loss & optimiser ──────────────────────────────────────────
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = Adam(
            self.model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
        )

        # ── Checkpoint dir ────────────────────────────────────────────
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # ── TensorBoard ───────────────────────────────────────────────
        tb_tag = f"lambda_{lambda_sparse:.0e}"
        self.writer = SummaryWriter(log_dir=os.path.join(log_dir, tb_tag))

        # ── History containers ────────────────────────────────────────
        self.history: Dict[str, List[float]] = {
            "train_loss": [], "train_ce_loss": [], "train_sp_loss": [],
            "train_acc":  [],
            "val_loss":   [], "val_acc":   [],
            "sparsity":   [],
        }
        self.best_val_acc = 0.0

    # ── Private: one training epoch ───────────────────────────────────

    def _train_epoch(self) -> Tuple[float, float, float, float]:
        """Run one full pass over the training set.

        Returns:
            (total_loss, ce_loss, sparsity_loss, accuracy)
        """
        self.model.train()
        loss_meter  = AverageMeter()
        ce_meter    = AverageMeter()
        sp_meter    = AverageMeter()
        acc_meter   = AverageMeter()

        for images, labels in self.train_loader:
            images, labels = images.to(self.device), labels.to(self.device)

            # ── Forward ───────────────────────────────────────────────
            logits = self.model(images)

            # ── Loss ──────────────────────────────────────────────────
            ce_loss = self.criterion(logits, labels)
            sp_loss = self.model.sparsity_loss()
            loss    = ce_loss + self.lambda_sparse * sp_loss

            # ── Backward ──────────────────────────────────────────────
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            # ── Metrics ───────────────────────────────────────────────
            bs = images.size(0)
            preds = logits.argmax(dim=1)
            acc = (preds == labels).float().mean().item()

            loss_meter.update(loss.item(), bs)
            ce_meter.update(ce_loss.item(), bs)
            sp_meter.update(sp_loss.item(), bs)
            acc_meter.update(acc, bs)

        return loss_meter.avg, ce_meter.avg, sp_meter.avg, acc_meter.avg

    # ── Private: validation ───────────────────────────────────────────

    @torch.no_grad()
    def _validate(self) -> Tuple[float, float]:
        """Evaluate on the validation set.

        Returns:
            (loss, accuracy)
        """
        self.model.eval()
        loss_meter = AverageMeter()
        acc_meter  = AverageMeter()

        for images, labels in self.val_loader:
            images, labels = images.to(self.device), labels.to(self.device)
            logits = self.model(images)
            ce_loss = self.criterion(logits, labels)

            bs = images.size(0)
            preds = logits.argmax(dim=1)
            acc = (preds == labels).float().mean().item()

            loss_meter.update(ce_loss.item(), bs)
            acc_meter.update(acc, bs)

        return loss_meter.avg, acc_meter.avg

    # ── Public: full training run ─────────────────────────────────────

    def train(self) -> Dict[str, List[float]]:
        """
        Execute the complete training loop for `self.epochs` epochs.

        Returns:
            History dictionary with per-epoch metrics.
        """
        print(
            f"\n{'='*60}\n"
            f"  Training | λ = {self.lambda_sparse:.0e} | "
            f"Device: {self.device}\n"
            f"{'='*60}"
        )

        for epoch in range(1, self.epochs + 1):
            t0 = time.time()

            # ── Train ─────────────────────────────────────────────────
            tr_loss, tr_ce, tr_sp, tr_acc = self._train_epoch()

            # ── Validate ──────────────────────────────────────────────
            val_loss, val_acc = self._validate()

            # ── Sparsity ──────────────────────────────────────────────
            sparsity = self.model.overall_sparsity(self.gate_threshold)

            # ── Record history ────────────────────────────────────────
            self.history["train_loss"].append(tr_loss)
            self.history["train_ce_loss"].append(tr_ce)
            self.history["train_sp_loss"].append(tr_sp)
            self.history["train_acc"].append(tr_acc)
            self.history["val_loss"].append(val_loss)
            self.history["val_acc"].append(val_acc)
            self.history["sparsity"].append(sparsity)

            # ── TensorBoard ───────────────────────────────────────────
            self.writer.add_scalar("Loss/train_total",    tr_loss,  epoch)
            self.writer.add_scalar("Loss/train_ce",       tr_ce,    epoch)
            self.writer.add_scalar("Loss/train_sparsity", tr_sp,    epoch)
            self.writer.add_scalar("Loss/val",            val_loss, epoch)
            self.writer.add_scalar("Accuracy/train",      tr_acc,   epoch)
            self.writer.add_scalar("Accuracy/val",        val_acc,  epoch)
            self.writer.add_scalar("Sparsity/overall",    sparsity, epoch)

            # ── Checkpoint ────────────────────────────────────────────
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self._save_checkpoint(epoch, val_acc)

            # ── Console log ───────────────────────────────────────────
            if epoch % self.print_every == 0 or epoch == 1:
                elapsed = time.time() - t0
                print(
                    f"Epoch [{epoch:3d}/{self.epochs}] "
                    f"| Train Loss: {tr_loss:.4f} (CE: {tr_ce:.4f}, SP: {tr_sp:.2f}) "
                    f"| Train Acc: {tr_acc*100:.2f}% "
                    f"| Val Acc: {val_acc*100:.2f}% "
                    f"| Sparsity: {sparsity*100:.1f}% "
                    f"| Time: {elapsed:.1f}s"
                )

        self.writer.close()
        print(f"\n✓ Best Val Accuracy: {self.best_val_acc*100:.2f}%")
        return self.history

    # ── Checkpoint I/O ────────────────────────────────────────────────

    def _save_checkpoint(self, epoch: int, val_acc: float) -> None:
        """Save model + gate state to disk."""
        fname = self.checkpoint_dir / f"best_lambda{self.lambda_sparse:.0e}.pth"
        torch.save(
            {
                "epoch":      epoch,
                "val_acc":    val_acc,
                "lambda":     self.lambda_sparse,
                "model_state": self.model.state_dict(),
                "opt_state":  self.optimizer.state_dict(),
            },
            fname,
        )

    def load_best_checkpoint(self) -> None:
        """Restore best checkpoint weights into self.model."""
        fname = self.checkpoint_dir / f"best_lambda{self.lambda_sparse:.0e}.pth"
        if fname.exists():
            ckpt = torch.load(fname, map_location=self.device)
            self.model.load_state_dict(ckpt["model_state"])
            print(f"[Checkpoint] Loaded: {fname}  (val_acc={ckpt['val_acc']*100:.2f}%)")
        else:
            print(f"[Checkpoint] File not found: {fname}")


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation helper (test set)
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(
    model: SelfPruningNet,
    loader: DataLoader,
    device: torch.device,
    gate_threshold: float = 1e-2,
) -> Dict[str, float]:
    """
    Evaluate a trained model on any DataLoader.

    Args:
        model:         Trained SelfPruningNet.
        loader:        DataLoader to evaluate on.
        device:        Compute device.
        gate_threshold: Threshold for sparsity computation.

    Returns:
        Dict with "accuracy" and "sparsity".
    """
    model.eval()
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    loss_meter = AverageMeter()
    acc_meter  = AverageMeter()

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        loss   = criterion(logits, labels)
        preds  = logits.argmax(dim=1)
        acc    = (preds == labels).float().mean().item()
        bs = images.size(0)
        loss_meter.update(loss.item(), bs)
        acc_meter.update(acc, bs)

    sparsity = model.overall_sparsity(gate_threshold)
    return {
        "accuracy":  acc_meter.avg,
        "loss":      loss_meter.avg,
        "sparsity":  sparsity,
    }
