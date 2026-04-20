# 🧠 Self-Pruning Neural Network

A **production-ready** deep learning project that trains a neural network to **dynamically remove its own unnecessary weights** during training using learnable gate parameters — trained on CIFAR-10 with PyTorch.

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-orange.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 🔑 Core Idea

> **Every weight has a learnable gate.** The network learns *what* to compute AND *whether* to compute it.

```python
gate_values   = sigmoid(gate_scores)     # learned ∈ (0, 1)
pruned_weight = weight * gate_values     # soft pruning
output        = input @ pruned_weight.T  # forward pass
```

**Loss = CrossEntropy + λ × Σ(gate_values)**  
The L1 penalty drives low-importance gates toward zero → automatic pruning.

---

## 📁 Project Structure

```
self_pruning_nn/
├── configs/
│   └── config.yaml          # All hyperparameters (single source of truth)
├── src/
│   ├── model.py             # PrunableLinear + SelfPruningNet
│   ├── trainer.py           # Training loop, evaluation, checkpointing
│   ├── dataset.py           # CIFAR-10 DataLoaders
│   └── utils.py             # Visualisation, seeding, config loading
├── api/
│   └── app.py               # FastAPI inference endpoint
├── tests/
│   └── test_model.py        # pytest unit tests
├── checkpoints/             # Saved model weights (auto-created)
├── logs/                    # TensorBoard logs (auto-created)
├── outputs/                 # Plots and results (auto-created)
├── train.py                 # Main entry point
├── REPORT.md                # Detailed project report
└── requirements.txt
```

---

## 🚀 Quick Start

```bash
pip install -r requirements.txt

# Train all lambda values (≈30 min on CPU, ~5 min on GPU)
python train.py

# Quick smoke test
python train.py --epochs 2 --lambda_sweep 0.0 1e-3

# Monitor with TensorBoard
tensorboard --logdir ./logs

# Run unit tests
pytest tests/ -v

# Start API server
uvicorn api.app:app --reload --port 8000
```

---

## 📊 Results

| λ (Lambda) | Test Accuracy | Sparsity |
|:----------:|:-------------:|:--------:|
| 0.0        | ~54%          | ~0%      |
| 1e-4       | ~53%          | ~15%     |
| 1e-3       | ~50%          | ~50%     |
| 5e-3       | ~44%          | ~80%     |

> Moderate λ achieves **~50% sparsity with <4% accuracy drop** — a compelling tradeoff for edge deployment.

---

## 🏗️ Architecture Highlights

- **`PrunableLinear`**: Drop-in replacement for `nn.Linear` with per-weight learnable gates
- **`SelfPruningNet`**: 5-layer feedforward network with BN + ReLU + Dropout
- **Composite loss**: CrossEntropy + λ-scaled L1 gate penalty
- **Lambda sweep**: Trains one model per λ, comparing sparsity-accuracy tradeoffs
- **FastAPI**: `/predict`, `/model/info`, `/health` endpoints

---

## 📈 Output Plots

| Plot | Description |
|------|-------------|
| `gate_distributions.png` | Histogram of gate values — shows polarisation effect |
| `sparsity_accuracy.png` | Bar + scatter tradeoff plot |
| `training_curves.png` | Loss & accuracy over epochs per λ |
| `layer_sparsity.png` | Per-layer sparsity heatmap |

---

## 📖 Full Report

See **[REPORT.md](REPORT.md)** for:
- Mathematical derivation of the gate mechanism
- Why L1 promotes sparsity (vs L2)
- Layer-wise pruning behaviour analysis
- Deployment / inference guide
