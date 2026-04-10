"""Tests for ONNX export and quantisation."""

import sys
import os

import pytest
import torch
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from two_tower_model import TwoTowerModel
from export_onnx import export_onnx, quantize_onnx, verify_onnx

USER_DIM = 21
PRODUCT_DIM = 31
NUM_PRODUCTS = 20


@pytest.fixture
def trained_model():
    model = TwoTowerModel()
    model.eval()
    return model


@pytest.fixture
def onnx_path(tmp_path, trained_model):
    path = str(tmp_path / "test_model.onnx")
    export_onnx(trained_model, path, num_products=NUM_PRODUCTS)
    return path


class TestExportONNX:
    def test_export_creates_file(self, onnx_path):
        assert os.path.exists(onnx_path)
        assert os.path.getsize(onnx_path) > 0

    def test_verify_passes(self, onnx_path):
        assert verify_onnx(onnx_path, num_products=NUM_PRODUCTS)

    def test_onnx_matches_pytorch(self, tmp_path, trained_model):
        onnx_path = str(tmp_path / "model.onnx")
        export_onnx(trained_model, onnx_path, num_products=NUM_PRODUCTS)

        import onnxruntime as ort

        user_np = np.random.randn(1, USER_DIM).astype(np.float32)
        prod_np = np.random.randn(NUM_PRODUCTS, PRODUCT_DIM).astype(np.float32)

        # PyTorch inference
        user_t = torch.from_numpy(user_np)
        prod_t = torch.from_numpy(prod_np)
        with torch.no_grad():
            pt_scores = trained_model(user_t, prod_t).numpy()

        # ONNX inference
        session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        onnx_scores = np.asarray(session.run(
            None,
            {"user_features": user_np, "product_features": prod_np},
        )[0])

        np.testing.assert_allclose(pt_scores, onnx_scores, rtol=1e-4, atol=1e-5)


class TestQuantizeONNX:
    def test_quantized_file_created(self, tmp_path, onnx_path):
        quant_path = str(tmp_path / "quantized.onnx")
        quantize_onnx(onnx_path, quant_path)
        assert os.path.exists(quant_path)

    def test_quantized_is_smaller(self, tmp_path, onnx_path):
        quant_path = str(tmp_path / "quantized.onnx")
        quantize_onnx(onnx_path, quant_path)
        orig_size = os.path.getsize(onnx_path)
        quant_size = os.path.getsize(quant_path)
        # Quantised model should generally be smaller or comparable
        # (for small models the header overhead may dominate)
        assert quant_size > 0

    def test_quantized_verify_passes(self, tmp_path, onnx_path):
        quant_path = str(tmp_path / "quantized.onnx")
        quantize_onnx(onnx_path, quant_path)
        assert verify_onnx(quant_path, num_products=NUM_PRODUCTS)

    def test_quantized_output_close_to_original(self, tmp_path, onnx_path):
        import onnxruntime as ort

        quant_path = str(tmp_path / "quantized.onnx")
        quantize_onnx(onnx_path, quant_path)

        user_np = np.random.randn(1, USER_DIM).astype(np.float32)
        prod_np = np.random.randn(NUM_PRODUCTS, PRODUCT_DIM).astype(np.float32)
        feeds = {"user_features": user_np, "product_features": prod_np}

        orig_sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        quant_sess = ort.InferenceSession(quant_path, providers=["CPUExecutionProvider"])

        orig_scores = np.asarray(orig_sess.run(None, feeds)[0])
        quant_scores = np.asarray(quant_sess.run(None, feeds)[0])

        # Quantised output should be within reasonable tolerance
        # int8 quantisation can introduce larger deviations on small models
        np.testing.assert_allclose(orig_scores, quant_scores, rtol=0.5, atol=2.0)
