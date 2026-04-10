"""Synthetic dataset generator for the Two-Tower model.

Creates (user_features, product_features, label) triplets where the label
is 1.0 when the user's affinity for the product's category is high.
"""

from __future__ import annotations

import random
from typing import Iterator

import torch
from torch.utils.data import Dataset

NUM_CATEGORIES = 20
NUM_BRANDS = 10
USER_DIM = NUM_CATEGORIES + 1     # 20 category affinities + total_clicks
PRODUCT_DIM = NUM_CATEGORIES + NUM_BRANDS + 1  # one-hot cat + brand + normalised price


def _random_user_features(rng: random.Random) -> list[float]:
    """Random category affinities (sparse) + total_clicks."""
    affinities = [0.0] * NUM_CATEGORIES
    active = rng.sample(range(NUM_CATEGORIES), k=rng.randint(1, 5))
    for idx in active:
        affinities[idx] = float(rng.randint(1, 10))
    total_clicks = sum(affinities)
    return affinities + [total_clicks]


def _random_product_features(rng: random.Random) -> tuple[list[float], int]:
    """One-hot category + one-hot brand + normalised price."""
    cat_idx = rng.randint(0, NUM_CATEGORIES - 1)
    brand_idx = rng.randint(0, NUM_BRANDS - 1)
    price = rng.uniform(0.0, 1.0)

    vec = [0.0] * NUM_CATEGORIES
    vec[cat_idx] = 1.0
    brand_vec = [0.0] * NUM_BRANDS
    brand_vec[brand_idx] = 1.0
    vec.extend(brand_vec)
    vec.append(price)
    return vec, cat_idx


class RecommendationDataset(Dataset):
    """Pre-generated synthetic dataset of (user, product, label) tuples."""

    def __init__(self, size: int = 10_000, seed: int = 42):
        rng = random.Random(seed)
        self.user_features: list[list[float]] = []
        self.product_features: list[list[float]] = []
        self.labels: list[float] = []

        for _ in range(size):
            uf = _random_user_features(rng)
            pf, cat_idx = _random_product_features(rng)

            # Label: positive if user has affinity for the product category
            affinity = uf[cat_idx]
            label = 1.0 if affinity > 0 else 0.0

            self.user_features.append(uf)
            self.product_features.append(pf)
            self.labels.append(label)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return (
            torch.tensor(self.user_features[idx], dtype=torch.float32),
            torch.tensor(self.product_features[idx], dtype=torch.float32),
            torch.tensor(self.labels[idx], dtype=torch.float32),
        )
