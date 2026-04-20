"""
api/app.py
==========
FastAPI inference endpoint for the trained Self-Pruning Neural Network.

Endpoints:
    GET  /health        – liveness check
    GET  /model/info    – model parameter and sparsity info
    POST /predict       – classify a CIFAR-10 image (raw bytes or base64)

Usage:
    # Install deps first:  pip install fastapi uvicorn pillow python-multipart
    uvicorn api.app:app --reload --port 8000

Example cURL:
    curl -X POST "http://localhost:8000/predict" \
         -F "file=@/path/to/image.png"
"""

import io
import base64
import sys
from pathlib import Path
from typing import Optional

import torch
import numpy as np
from PIL import Image
from torchvision import transforms

# ── path fix so we can import from project root ───────────────────────────────
sys.path.insert(0, str(Path(__file__).parent.parent))

from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.model   import SelfPruningNet
from src.dataset import CIFAR10_CLASSES
from src.utils   import load_config


# ─────────────────────────────────────────────────────────────────────────────
# Application setup
# ─────────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Self-Pruning Neural Network API",
    description=(
        "Classify CIFAR-10 images using a trained Self-Pruning Neural Network. "
        "Select the λ (sparsity regulariser) checkpoint to use."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─────────────────────────────────────────────────────────────────────────────
# Model registry
# ─────────────────────────────────────────────────────────────────────────────

cfg     = load_config("configs/config.yaml")
DEVICE  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODELS: dict[str, SelfPruningNet] = {}


def _load_model(lambda_val: float) -> SelfPruningNet:
    """Load (and cache) the best checkpoint for a given λ."""
    key = f"{lambda_val:.0e}"
    if key in MODELS:
        return MODELS[key]

    model = SelfPruningNet(
        input_dim=cfg["dataset"]["input_size"],
        hidden_dims=cfg["model"]["hidden_dims"],
        num_classes=cfg["dataset"]["num_classes"],
        dropout_rate=cfg["model"]["dropout_rate"],
    )
    ckpt_path = Path(cfg["checkpoints"]["save_dir"]) / f"best_lambda{key}.pth"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=DEVICE)
    model.load_state_dict(ckpt["model_state"])
    model.to(DEVICE)
    model.eval()
    MODELS[key] = model
    return model


# ─────────────────────────────────────────────────────────────────────────────
# Image preprocessing (same as test transform)
# ─────────────────────────────────────────────────────────────────────────────

_PREPROCESS = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.4914, 0.4822, 0.4465),
        std=(0.2023, 0.1994, 0.2010),
    ),
])


def _preprocess_image(image_bytes: bytes) -> torch.Tensor:
    """Convert raw image bytes → normalised tensor (1, C, H, W)."""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    return _PREPROCESS(img).unsqueeze(0).to(DEVICE)


# ─────────────────────────────────────────────────────────────────────────────
# Response schemas
# ─────────────────────────────────────────────────────────────────────────────

class PredictionResponse(BaseModel):
    predicted_class: str
    class_index:     int
    confidence:      float
    all_probabilities: dict[str, float]
    lambda_used:     float
    sparsity:        float


class ModelInfoResponse(BaseModel):
    lambda_value:   float
    sparsity:       float
    weight_params:  int
    gate_params:    int
    total_params:   int
    layer_sparsities: dict[str, float]


# ─────────────────────────────────────────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    """Liveness check."""
    return {"status": "ok", "device": str(DEVICE)}


@app.get("/model/info", response_model=ModelInfoResponse)
async def model_info(
    lambda_val: float = Query(default=1e-3, description="Lambda checkpoint to inspect"),
):
    """Return parameter counts and sparsity statistics for a checkpoint."""
    try:
        model = _load_model(lambda_val)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))

    param_info = model.count_parameters()
    return ModelInfoResponse(
        lambda_value=lambda_val,
        sparsity=model.overall_sparsity(cfg["training"]["gate_threshold"]),
        weight_params=param_info["weight_params"],
        gate_params=param_info["gate_params"],
        total_params=param_info["total_params"],
        layer_sparsities={
            k: round(v, 4)
            for k, v in model.layer_sparsities(cfg["training"]["gate_threshold"]).items()
        },
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict(
    file: UploadFile = File(..., description="Image file to classify"),
    lambda_val: float = Query(default=1e-3, description="Lambda checkpoint to use"),
):
    """
    Classify a CIFAR-10 image.

    Upload any image (PNG / JPEG / etc.); it will be resized to 32×32
    and classified into one of the 10 CIFAR-10 categories.
    """
    try:
        model = _load_model(lambda_val)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))

    image_bytes = await file.read()
    try:
        tensor = _preprocess_image(image_bytes)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Cannot decode image: {e}")

    with torch.no_grad():
        logits = model(tensor)
        probs  = torch.softmax(logits, dim=1).squeeze().cpu().tolist()

    class_idx = int(np.argmax(probs))
    return PredictionResponse(
        predicted_class=CIFAR10_CLASSES[class_idx],
        class_index=class_idx,
        confidence=round(probs[class_idx], 4),
        all_probabilities={
            cls: round(p, 4) for cls, p in zip(CIFAR10_CLASSES, probs)
        },
        lambda_used=lambda_val,
        sparsity=model.overall_sparsity(cfg["training"]["gate_threshold"]),
    )


@app.post("/predict/base64", response_model=PredictionResponse)
async def predict_base64(
    image_b64: str,
    lambda_val: float = Query(default=1e-3),
):
    """Classify from a base64-encoded image string."""
    try:
        model = _load_model(lambda_val)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))

    try:
        image_bytes = base64.b64decode(image_b64)
        tensor = _preprocess_image(image_bytes)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Cannot decode base64 image: {e}")

    with torch.no_grad():
        logits = model(tensor)
        probs  = torch.softmax(logits, dim=1).squeeze().cpu().tolist()

    class_idx = int(np.argmax(probs))
    return PredictionResponse(
        predicted_class=CIFAR10_CLASSES[class_idx],
        class_index=class_idx,
        confidence=round(probs[class_idx], 4),
        all_probabilities={
            cls: round(p, 4) for cls, p in zip(CIFAR10_CLASSES, probs)
        },
        lambda_used=lambda_val,
        sparsity=model.overall_sparsity(cfg["training"]["gate_threshold"]),
    )
