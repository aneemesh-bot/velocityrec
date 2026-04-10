"""Train the Two-Tower model on synthetic data, then export to ONNX.

Writes artefacts to ``ARTIFACT_DIR`` (default: ``./artifacts``):
  - two_tower.pt        (raw PyTorch state dict)
  - two_tower.onnx      (ONNX graph)
  - two_tower_quantized.onnx (int8-quantised ONNX)
  - products.json       (product catalog with pre-computed features)
"""

from __future__ import annotations

import json
import os
import random
import sys

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# Allow running as ``python src/train.py`` from the model/ directory
sys.path.insert(0, os.path.dirname(__file__))

from dataset import RecommendationDataset, NUM_CATEGORIES, NUM_BRANDS
from two_tower_model import TwoTowerModel
from export_onnx import export_onnx, quantize_onnx

ARTIFACT_DIR = os.environ.get("ARTIFACT_DIR", os.path.join(os.path.dirname(__file__), "..", "artifacts"))
NUM_PRODUCTS = 100
EPOCHS = 5
BATCH_SIZE = 256
LR = 1e-3


def generate_product_catalog() -> list[dict]:
    """Produce a deterministic product catalog (mirrors feature_store/setup_feast.py)."""
    products = []
    for pid in range(NUM_PRODUCTS):
        random.seed(pid)
        cat_idx = pid % NUM_CATEGORIES
        brand_idx = pid % NUM_BRANDS
        price = round(random.uniform(20.0, 250.0), 2)

        brands = [
            "Nike", "Adidas", "Puma", "Reebok", "NewBalance",
            "Converse", "Vans", "Asics", "Saucony", "Fila",
        ]
        categories = [
            "sneakers", "boots", "sandals", "loafers", "heels",
            "flats", "running", "basketball", "tennis", "hiking",
            "casual", "formal", "slippers", "clogs", "mules",
            "espadrilles", "wedges", "platforms", "oxfords", "derby",
        ]

        features: list[float] = [0.0] * NUM_CATEGORIES
        features[cat_idx] = 1.0
        brand_vec = [0.0] * NUM_BRANDS
        brand_vec[brand_idx] = 1.0
        features.extend(brand_vec)
        features.append(price / 250.0)

        products.append({
            "product_id": f"p{pid:04d}",
            "name": f"{brands[brand_idx]} {categories[cat_idx].title()} #{pid}",
            "category": categories[cat_idx],
            "brand": brands[brand_idx],
            "price": price,
            "features": features,
        })
    return products


def train() -> None:
    os.makedirs(ARTIFACT_DIR, exist_ok=True)

    dataset = RecommendationDataset(size=20_000, seed=42)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    model = TwoTowerModel()
    criterion = nn.BCEWithLogitsLoss()
    optimiser = torch.optim.Adam(model.parameters(), lr=LR)

    model.train()
    for epoch in range(EPOCHS):
        total_loss = 0.0
        for user_feat, prod_feat, label in loader:
            # The model expects user_features of shape [B, 21] and
            # product_features of the same batch dimension for training.
            # We score element-wise (paired examples).
            scores = _forward_paired(model, user_feat, prod_feat)
            loss = criterion(scores, label)

            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            total_loss += loss.item()

        avg = total_loss / len(loader)
        print(f"Epoch {epoch + 1}/{EPOCHS}  loss={avg:.4f}")

    # ── Save artefacts ──────────────────────────────────────────
    pt_path = os.path.join(ARTIFACT_DIR, "two_tower.pt")
    torch.save(model.state_dict(), pt_path)
    print(f"Saved PyTorch weights → {pt_path}")

    model.eval()
    onnx_path = os.path.join(ARTIFACT_DIR, "two_tower.onnx")
    export_onnx(model, onnx_path)
    print(f"Exported ONNX model   → {onnx_path}")

    quant_path = os.path.join(ARTIFACT_DIR, "two_tower_quantized.onnx")
    quantize_onnx(onnx_path, quant_path)
    print(f"Quantised ONNX model  → {quant_path}")

    products = generate_product_catalog()
    products_path = os.path.join(ARTIFACT_DIR, "products.json")
    with open(products_path, "w") as f:
        json.dump(products, f)
    print(f"Saved product catalog → {products_path}")


def _forward_paired(
    model: TwoTowerModel,
    user_feat: torch.Tensor,
    prod_feat: torch.Tensor,
) -> torch.Tensor:
    """Score paired (user, product) examples during training.

    During training, both tensors have shape [B, dim].  We compute
    element-wise dot products instead of the matrix-vector product
    used in serving (where user is [1, dim]).
    """
    user_emb = model.user_tower(user_feat)      # [B, E]
    prod_emb = model.product_tower(prod_feat)    # [B, E]
    return (user_emb * prod_emb).sum(dim=-1)     # [B]


if __name__ == "__main__":
    train()
