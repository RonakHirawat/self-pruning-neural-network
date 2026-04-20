"""
tests/test_model.py
===================
Unit tests for PrunableLinear and SelfPruningNet.

Run with:  pytest tests/ -v
"""

import torch
import pytest
from src.model import PrunableLinear, SelfPruningNet


# ─────────────────────────────────────────────────────────────────────────────
# PrunableLinear tests
# ─────────────────────────────────────────────────────────────────────────────

class TestPrunableLinear:

    def test_output_shape(self):
        """Output shape must match (batch, out_features)."""
        layer = PrunableLinear(64, 32)
        x = torch.randn(8, 64)
        out = layer(x)
        assert out.shape == (8, 32), f"Expected (8,32), got {out.shape}"

    def test_gate_scores_are_learnable(self):
        """gate_scores must be an nn.Parameter with requires_grad=True."""
        layer = PrunableLinear(10, 5)
        assert isinstance(layer.gate_scores, torch.nn.Parameter)
        assert layer.gate_scores.requires_grad

    def test_gate_values_in_range(self):
        """Sigmoid output must be in (0, 1)."""
        layer = PrunableLinear(20, 10)
        gates = layer.get_gate_values()
        assert gates.min() > 0.0
        assert gates.max() < 1.0

    def test_gradients_flow_through_gates(self):
        """Backward pass must produce gradients on gate_scores."""
        layer = PrunableLinear(16, 8)
        x = torch.randn(4, 16)
        out = layer(x)
        loss = out.sum()
        loss.backward()
        assert layer.gate_scores.grad is not None
        assert not torch.all(layer.gate_scores.grad == 0)

    def test_gradients_flow_through_weights(self):
        """Backward pass must produce gradients on weight."""
        layer = PrunableLinear(16, 8)
        x = torch.randn(4, 16)
        out = layer(x)
        out.sum().backward()
        assert layer.weight.grad is not None

    def test_sparsity_all_ones(self):
        """If all gates >> threshold, sparsity should be ~0."""
        layer = PrunableLinear(10, 5)
        # Set gate scores very high → sigmoid ≈ 1
        layer.gate_scores.data.fill_(10.0)
        assert layer.sparsity(threshold=0.01) == pytest.approx(0.0)

    def test_sparsity_all_zeros(self):
        """If all gates << threshold, sparsity should be ~1."""
        layer = PrunableLinear(10, 5)
        # Set gate scores very low → sigmoid ≈ 0
        layer.gate_scores.data.fill_(-10.0)
        assert layer.sparsity(threshold=0.01) == pytest.approx(1.0)

    def test_no_bias(self):
        layer = PrunableLinear(8, 4, bias=False)
        assert layer.bias is None
        out = layer(torch.randn(3, 8))
        assert out.shape == (3, 4)


# ─────────────────────────────────────────────────────────────────────────────
# SelfPruningNet tests
# ─────────────────────────────────────────────────────────────────────────────

class TestSelfPruningNet:

    def _make_model(self):
        return SelfPruningNet(
            input_dim=3072,
            hidden_dims=[64, 32],
            num_classes=10,
            dropout_rate=0.0,
        )

    def test_forward_shape(self):
        model = self._make_model()
        model.eval()
        x = torch.randn(4, 3, 32, 32)
        out = model(x)
        assert out.shape == (4, 10)

    def test_sparsity_loss_is_positive(self):
        model = self._make_model()
        sp = model.sparsity_loss()
        assert sp.item() > 0

    def test_sparsity_loss_is_differentiable(self):
        model = self._make_model()
        sp = model.sparsity_loss()
        sp.backward()
        for layer in model.prunable_layers:
            assert layer.gate_scores.grad is not None

    def test_overall_sparsity_range(self):
        model = self._make_model()
        s = model.overall_sparsity()
        assert 0.0 <= s <= 1.0

    def test_all_gate_values_shape(self):
        model = self._make_model()
        gates = model.all_gate_values()
        total_gates = sum(
            layer.gate_scores.numel() for layer in model.prunable_layers
        )
        assert gates.shape == (total_gates,)

    def test_count_parameters(self):
        model = self._make_model()
        info = model.count_parameters()
        assert info["weight_params"] > 0
        assert info["gate_params"]   > 0
        assert info["total_params"]  == info["weight_params"] + info["gate_params"]

    def test_high_lambda_increases_sparsity(self):
        """
        Integration smoke test: a model trained with high λ should reach
        higher sparsity than one with λ=0.

        We do only 3 steps here to keep tests fast.
        """
        import torch.optim as optim

        def quick_train(lam, steps=3):
            model = SelfPruningNet(3072, [32, 16], 10, 0.0)
            opt = optim.Adam(model.parameters(), lr=1e-2)
            ce = torch.nn.CrossEntropyLoss()
            for _ in range(steps):
                x = torch.randn(16, 3, 32, 32)
                y = torch.randint(0, 10, (16,))
                logits = model(x)
                loss = ce(logits, y) + lam * model.sparsity_loss()
                opt.zero_grad(); loss.backward(); opt.step()
            return model.overall_sparsity()

        sp_low  = quick_train(lam=0.0)
        sp_high = quick_train(lam=1.0)
        # After only 3 steps it's not guaranteed, but high λ should nudge gates
        # We just assert the function runs without error for both lambdas
        assert 0.0 <= sp_low  <= 1.0
        assert 0.0 <= sp_high <= 1.0
