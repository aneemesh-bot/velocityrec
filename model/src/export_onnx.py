"""Export a trained TwoTowerModel to ONNX and apply int8 weight quantisation."""

from __future__ import annotations

import os
import sys

import torch
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType

sys.path.insert(0, os.path.dirname(__file__))
from two_tower_model import TwoTowerModel

NUM_PRODUCTS = 100
USER_DIM = 21
PRODUCT_DIM = 31


def export_onnx(
    model: TwoTowerModel,
    output_path: str,
    user_dim: int = USER_DIM,
    product_dim: int = PRODUCT_DIM,
    num_products: int = NUM_PRODUCTS,
    opset_version: int = 17,
) -> str:
    """Export the model to ONNX with dynamic ``num_products`` axis."""
    model.eval()
    dummy_user = torch.randn(1, user_dim)
    dummy_product = torch.randn(num_products, product_dim)

    torch.onnx.export(
        model,
        (dummy_user, dummy_product),
        output_path,
        input_names=["user_features", "product_features"],
        output_names=["scores"],
        dynamic_axes={
            "product_features": {0: "num_products"},
            "scores": {0: "num_products"},
        },
        opset_version=opset_version,
        dynamo=False,
    )
    return output_path


def quantize_onnx(input_path: str, output_path: str) -> str:
    """Apply dynamic int8 weight quantisation to an ONNX model."""
    quantize_dynamic(
        model_input=input_path,
        model_output=output_path,
        weight_type=QuantType.QInt8,
    )
    return output_path


def verify_onnx(onnx_path: str, user_dim: int = USER_DIM, product_dim: int = PRODUCT_DIM, num_products: int = NUM_PRODUCTS) -> bool:
    """Run a smoke-test inference through ONNX Runtime and return True on success."""
    import numpy as np

    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    user_input = np.random.randn(1, user_dim).astype(np.float32)
    product_input = np.random.randn(num_products, product_dim).astype(np.float32)

    outputs = session.run(
        None,
        {"user_features": user_input, "product_features": product_input},
    )
    scores = np.asarray(outputs[0])
    assert scores.shape == (num_products,), f"Unexpected shape {scores.shape}"
    return True


if __name__ == "__main__":
    # Standalone export from a saved state dict
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True, help="Path to .pt state dict")
    parser.add_argument("--output", default="two_tower.onnx")
    parser.add_argument("--quantized-output", default="two_tower_quantized.onnx")
    args = parser.parse_args()

    model = TwoTowerModel()
    model.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
    model.eval()

    export_onnx(model, args.output)
    print(f"Exported → {args.output}")

    quantize_onnx(args.output, args.quantized_output)
    print(f"Quantised → {args.quantized_output}")

    verify_onnx(args.output)
    verify_onnx(args.quantized_output)
    print("Verification passed for both models.")
