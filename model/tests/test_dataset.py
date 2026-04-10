"""Tests for the synthetic dataset generator."""

import sys
import os

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from dataset import RecommendationDataset, USER_DIM, PRODUCT_DIM


class TestRecommendationDataset:
    def test_correct_length(self):
        ds = RecommendationDataset(size=100, seed=0)
        assert len(ds) == 100

    def test_item_shapes(self):
        ds = RecommendationDataset(size=10, seed=0)
        uf, pf, label = ds[0]
        assert uf.shape == (USER_DIM,)
        assert pf.shape == (PRODUCT_DIM,)
        assert label.shape == ()

    def test_label_is_binary(self):
        ds = RecommendationDataset(size=500, seed=42)
        for i in range(len(ds)):
            _, _, label = ds[i]
            assert label.item() in (0.0, 1.0)

    def test_deterministic(self):
        ds1 = RecommendationDataset(size=50, seed=123)
        ds2 = RecommendationDataset(size=50, seed=123)
        for i in range(50):
            uf1, pf1, l1 = ds1[i]
            uf2, pf2, l2 = ds2[i]
            assert torch.equal(uf1, uf2)
            assert torch.equal(pf1, pf2)
            assert l1 == l2

    def test_features_are_finite(self):
        ds = RecommendationDataset(size=100, seed=0)
        for i in range(len(ds)):
            uf, pf, _ = ds[i]
            assert torch.isfinite(uf).all()
            assert torch.isfinite(pf).all()
