"""Tests for the Two-Tower model architecture."""

import sys
import os

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from two_tower_model import TwoTowerModel, UserTower, ProductTower

USER_DIM = 21
PRODUCT_DIM = 31
EMBEDDING_DIM = 64


class TestUserTower:
    def test_output_shape(self):
        tower = UserTower(input_dim=USER_DIM, embedding_dim=EMBEDDING_DIM)
        x = torch.randn(8, USER_DIM)
        out = tower(x)
        assert out.shape == (8, EMBEDDING_DIM)

    def test_single_sample(self):
        tower = UserTower(input_dim=USER_DIM, embedding_dim=EMBEDDING_DIM)
        tower.eval()
        x = torch.randn(1, USER_DIM)
        out = tower(x)
        assert out.shape == (1, EMBEDDING_DIM)

    def test_deterministic_in_eval(self):
        tower = UserTower(input_dim=USER_DIM, embedding_dim=EMBEDDING_DIM)
        tower.eval()
        x = torch.randn(1, USER_DIM)
        with torch.no_grad():
            a = tower(x)
            b = tower(x)
        assert torch.allclose(a, b)


class TestProductTower:
    def test_output_shape(self):
        tower = ProductTower(input_dim=PRODUCT_DIM, embedding_dim=EMBEDDING_DIM)
        x = torch.randn(100, PRODUCT_DIM)
        out = tower(x)
        assert out.shape == (100, EMBEDDING_DIM)


class TestTwoTowerModel:
    def test_forward_shape(self):
        model = TwoTowerModel(user_dim=USER_DIM, product_dim=PRODUCT_DIM, embedding_dim=EMBEDDING_DIM)
        model.eval()
        user = torch.randn(1, USER_DIM)
        products = torch.randn(50, PRODUCT_DIM)
        scores = model(user, products)
        assert scores.shape == (50,)

    def test_forward_100_products(self):
        model = TwoTowerModel()
        model.eval()
        user = torch.randn(1, USER_DIM)
        products = torch.randn(100, PRODUCT_DIM)
        scores = model(user, products)
        assert scores.shape == (100,)

    def test_scores_are_finite(self):
        model = TwoTowerModel()
        model.eval()
        user = torch.randn(1, USER_DIM)
        products = torch.randn(10, PRODUCT_DIM)
        with torch.no_grad():
            scores = model(user, products)
        assert torch.isfinite(scores).all()

    def test_get_embeddings(self):
        model = TwoTowerModel()
        model.eval()
        user_emb = model.get_user_embedding(torch.randn(1, USER_DIM))
        prod_emb = model.get_product_embedding(torch.randn(5, PRODUCT_DIM))
        assert user_emb.shape == (1, EMBEDDING_DIM)
        assert prod_emb.shape == (5, EMBEDDING_DIM)

    def test_save_load_roundtrip(self, tmp_path):
        model = TwoTowerModel()
        model.eval()
        test_input_u = torch.randn(1, USER_DIM)
        test_input_p = torch.randn(10, PRODUCT_DIM)

        with torch.no_grad():
            original_scores = model(test_input_u, test_input_p)

        path = tmp_path / "model.pt"
        torch.save(model.state_dict(), path)

        loaded = TwoTowerModel()
        loaded.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        loaded.eval()

        with torch.no_grad():
            loaded_scores = loaded(test_input_u, test_input_p)

        assert torch.allclose(original_scores, loaded_scores)
