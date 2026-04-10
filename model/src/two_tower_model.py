"""Two-Tower Recommendation Model.

User tower  : user feature vector  → dense embedding
Product tower: product feature vector → dense embedding
Scoring      : dot-product of the two embeddings
"""

from __future__ import annotations

import torch
import torch.nn as nn


class UserTower(nn.Module):
    def __init__(self, input_dim: int = 21, embedding_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.LayerNorm(128),
            nn.Linear(128, embedding_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ProductTower(nn.Module):
    def __init__(self, input_dim: int = 31, embedding_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.LayerNorm(128),
            nn.Linear(128, embedding_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TwoTowerModel(nn.Module):
    """Score (user, product) pairs via dot-product of learned embeddings.

    Forward signature:
        user_features   : float32 [1, user_dim]
        product_features: float32 [N, product_dim]
    Returns:
        scores : float32 [N]
    """

    def __init__(
        self,
        user_dim: int = 21,
        product_dim: int = 31,
        embedding_dim: int = 64,
    ):
        super().__init__()
        self.user_tower = UserTower(user_dim, embedding_dim)
        self.product_tower = ProductTower(product_dim, embedding_dim)

    def forward(
        self,
        user_features: torch.Tensor,
        product_features: torch.Tensor,
    ) -> torch.Tensor:
        user_emb = self.user_tower(user_features)          # [1, E]
        prod_emb = self.product_tower(product_features)     # [N, E]
        # Matrix-vector product: [N, E] @ [E, 1] → [N, 1] → [N]
        scores = torch.matmul(prod_emb, user_emb.squeeze(0))
        return scores

    def get_user_embedding(self, user_features: torch.Tensor) -> torch.Tensor:
        return self.user_tower(user_features)

    def get_product_embedding(self, product_features: torch.Tensor) -> torch.Tensor:
        return self.product_tower(product_features)
