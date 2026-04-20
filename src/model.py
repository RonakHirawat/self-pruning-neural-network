"""
model.py
========
Core model definitions for the Self-Pruning Neural Network.

Architecture:
  - PrunableLinear: Custom linear layer with learnable gate parameters.
    Each weight w_ij has an associated gate score g_ij (learnable).
    Effective weight = w_ij * sigmoid(g_ij).
    During training, the L1 penalty on gates drives low-importance
    gates toward zero, effectively "pruning" those connections.

  - SelfPruningNet: Feedforward network composed of PrunableLinear
    layers with ReLU activations and optional Dropout.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────
# PrunableLinear Layer
# ─────────────────────────────────────────────────────────────

class PrunableLinear(nn.Module):
    """
    A drop-in replacement for nn.Linear with per-weight learnable gates.

    Forward pass:
        gate_values  = sigmoid(gate_scores)          # ∈ (0, 1)
        pruned_weights = weight * gate_values        # element-wise
        out = x @ pruned_weights.T + bias

    The gate_scores are initialised close to 1.0 so that gates start
    nearly open and the network can discover which ones to close.

    Args:
        in_features  (int): Size of each input sample.
        out_features (int): Size of each output sample.
        bias         (bool): Whether to add a learnable bias. Default: True.
        gate_init_mean (float): Mean for gate_score initialisation.
        gate_init_std  (float): Std  for gate_score initialisation.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        gate_init_mean: float = 1.0,
        gate_init_std: float = 0.1,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # ── Learnable weight matrix (same as nn.Linear) ──────────────
        self.weight = nn.Parameter(
            torch.empty(out_features, in_features)
        )

        # ── Learnable gate scores (one per weight element) ───────────
        # Initialised near gate_init_mean so sigmoid(score) ≈ sigmoid(1) ≈ 0.73
        # (gates start mostly open, close as training progresses)
        self.gate_scores = nn.Parameter(
            torch.empty(out_features, in_features)
        )

        # ── Optional bias ────────────────────────────────────────────
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)

        self._init_parameters(gate_init_mean, gate_init_std)

    def _init_parameters(self, gate_mean: float, gate_std: float) -> None:
        """Kaiming uniform for weights; Gaussian for gate scores."""
        nn.init.kaiming_uniform_(self.weight, nonlinearity="relu")
        nn.init.normal_(self.gate_scores, mean=gate_mean, std=gate_std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute forward pass with dynamically gated weights.

        Args:
            x: Input tensor of shape (batch, in_features).

        Returns:
            Output tensor of shape (batch, out_features).
        """
        # Gate values in (0, 1); gradients flow through sigmoid
        gate_values = torch.sigmoid(self.gate_scores)

        # Element-wise multiplication: prune low-gate weights
        pruned_weights = self.weight * gate_values

        return F.linear(x, pruned_weights, self.bias)

    def get_gate_values(self) -> torch.Tensor:
        """Return detached gate values (for analysis / visualisation)."""
        return torch.sigmoid(self.gate_scores).detach()

    def sparsity(self, threshold: float = 1e-2) -> float:
        """
        Fraction of weights whose gate value falls below `threshold`.

        Args:
            threshold: Gates below this value are considered pruned.

        Returns:
            Sparsity ratio in [0, 1].
        """
        gate_vals = self.get_gate_values()
        pruned = (gate_vals < threshold).float().sum()
        return (pruned / gate_vals.numel()).item()

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, "
            f"out_features={self.out_features}, "
            f"bias={self.bias is not None}"
        )


# ─────────────────────────────────────────────────────────────
# Self-Pruning Feedforward Network
# ─────────────────────────────────────────────────────────────

class SelfPruningNet(nn.Module):
    """
    Feedforward neural network built from PrunableLinear layers.

    Architecture (example with hidden_dims=[1024, 512, 256, 128]):
        Input  (3072)
          → PrunableLinear(3072, 1024) → BN → ReLU → Dropout
          → PrunableLinear(1024,  512) → BN → ReLU → Dropout
          → PrunableLinear( 512,  256) → BN → ReLU → Dropout
          → PrunableLinear( 256,  128) → BN → ReLU → Dropout
          → PrunableLinear( 128,   10)
        Output logits (10 classes)

    Args:
        input_dim    (int): Flattened input dimension (3072 for CIFAR-10).
        hidden_dims  (list[int]): Sizes of hidden layers.
        num_classes  (int): Number of output classes.
        dropout_rate (float): Dropout probability.
        gate_init_mean (float): Gate score initialisation mean.
        gate_init_std  (float): Gate score initialisation std.
    """

    def __init__(
        self,
        input_dim: int = 3072,
        hidden_dims: list = None,
        num_classes: int = 10,
        dropout_rate: float = 0.3,
        gate_init_mean: float = 1.0,
        gate_init_std: float = 0.1,
    ):
        super().__init__()

        if hidden_dims is None:
            hidden_dims = [1024, 512, 256, 128]

        self.prunable_layers: list[PrunableLinear] = []
        layers = []

        dims = [input_dim] + hidden_dims
        for i in range(len(dims) - 1):
            pl = PrunableLinear(
                dims[i], dims[i + 1],
                gate_init_mean=gate_init_mean,
                gate_init_std=gate_init_std,
            )
            self.prunable_layers.append(pl)
            layers += [
                pl,
                nn.BatchNorm1d(dims[i + 1]),
                nn.ReLU(inplace=True),
                nn.Dropout(p=dropout_rate),
            ]

        # Final classifier (also prunable)
        final = PrunableLinear(
            hidden_dims[-1], num_classes,
            gate_init_mean=gate_init_mean,
            gate_init_std=gate_init_std,
        )
        self.prunable_layers.append(final)
        layers.append(final)

        self.network = nn.Sequential(*layers)

        # Register prunable layers as submodules so optimiser sees them
        for idx, pl in enumerate(self.prunable_layers):
            self.add_module(f"prunable_{idx}", pl)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (batch, C, H, W) for CIFAR-10.

        Returns:
            Logits of shape (batch, num_classes).
        """
        x = x.view(x.size(0), -1)   # flatten spatial dims
        return self.network(x)

    # ── Sparsity helpers ─────────────────────────────────────────────

    def sparsity_loss(self) -> torch.Tensor:
        """
        L1 sparsity regulariser: sum of all gate values across all
        PrunableLinear layers.

        Minimising this term during training pushes gates toward 0,
        encouraging the network to drop unimportant weights.

        Returns:
            Scalar tensor (requires_grad=True).
        """
        total = torch.tensor(0.0, device=next(self.parameters()).device)
        for layer in self.prunable_layers:
            total = total + torch.sigmoid(layer.gate_scores).sum()
        return total

    def overall_sparsity(self, threshold: float = 1e-2) -> float:
        """
        Global fraction of weights below the gate threshold.

        Args:
            threshold: Gate value below which a weight is "pruned".

        Returns:
            Sparsity ratio in [0, 1].
        """
        pruned = 0
        total = 0
        for layer in self.prunable_layers:
            gate_vals = layer.get_gate_values()
            pruned += (gate_vals < threshold).float().sum().item()
            total += gate_vals.numel()
        return pruned / total if total > 0 else 0.0

    def all_gate_values(self) -> torch.Tensor:
        """Concatenate all gate values into a single flat tensor."""
        return torch.cat(
            [layer.get_gate_values().flatten() for layer in self.prunable_layers]
        )

    def layer_sparsities(self, threshold: float = 1e-2) -> dict:
        """Per-layer sparsity breakdown."""
        return {
            f"layer_{i}": layer.sparsity(threshold)
            for i, layer in enumerate(self.prunable_layers)
        }

    def count_parameters(self) -> dict:
        """Return weight and gate parameter counts."""
        weight_params = sum(
            p.numel() for name, p in self.named_parameters()
            if "gate" not in name
        )
        gate_params = sum(
            p.numel() for name, p in self.named_parameters()
            if "gate" in name
        )
        return {
            "weight_params": weight_params,
            "gate_params": gate_params,
            "total_params": weight_params + gate_params,
        }
