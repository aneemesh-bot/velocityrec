"""Benchmark: raw PyTorch vs ONNX vs quantised ONNX.

Measures inference latency and memory footprint for each variant.
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np
import torch
import onnxruntime as ort

sys.path.insert(0, os.path.dirname(__file__))
from two_tower_model import TwoTowerModel

USER_DIM = 21
PRODUCT_DIM = 31
NUM_PRODUCTS = 100
NUM_WARMUP = 50
NUM_ITERS = 500


def _pytorch_latency(model: TwoTowerModel) -> dict:
    model.eval()
    user = torch.randn(1, USER_DIM)
    products = torch.randn(NUM_PRODUCTS, PRODUCT_DIM)

    with torch.no_grad():
        for _ in range(NUM_WARMUP):
            model(user, products)
        start = time.perf_counter()
        for _ in range(NUM_ITERS):
            model(user, products)
        elapsed = time.perf_counter() - start

    return {
        "variant": "PyTorch (fp32)",
        "avg_ms": (elapsed / NUM_ITERS) * 1000,
        "p99_ms": None,  # simplified; avg is good enough for comparison
    }


def _onnx_latency(model_path: str, label: str) -> dict:
    session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    user = np.random.randn(1, USER_DIM).astype(np.float32)
    products = np.random.randn(NUM_PRODUCTS, PRODUCT_DIM).astype(np.float32)

    for _ in range(NUM_WARMUP):
        session.run(None, {"user_features": user, "product_features": products})

    latencies: list[float] = []
    for _ in range(NUM_ITERS):
        t0 = time.perf_counter()
        session.run(None, {"user_features": user, "product_features": products})
        latencies.append((time.perf_counter() - t0) * 1000)

    latencies.sort()
    return {
        "variant": label,
        "avg_ms": sum(latencies) / len(latencies),
        "p99_ms": latencies[int(len(latencies) * 0.99)],
    }


def _file_size_mb(path: str) -> float:
    return os.path.getsize(path) / (1024 * 1024)


def benchmark(artifact_dir: str) -> None:
    pt_path = os.path.join(artifact_dir, "two_tower.pt")
    onnx_path = os.path.join(artifact_dir, "two_tower.onnx")
    quant_path = os.path.join(artifact_dir, "two_tower_quantized.onnx")

    model = TwoTowerModel()
    model.load_state_dict(torch.load(pt_path, map_location="cpu", weights_only=True))

    results = [
        _pytorch_latency(model),
        _onnx_latency(onnx_path, "ONNX (fp32)"),
        _onnx_latency(quant_path, "ONNX Quantised (int8)"),
    ]

    print("\n" + "=" * 60)
    print(f"{'Variant':<30} {'Avg (ms)':>10} {'P99 (ms)':>10} {'Size (MB)':>10}")
    print("-" * 60)
    sizes = [None, _file_size_mb(onnx_path), _file_size_mb(quant_path)]
    for r, sz in zip(results, sizes):
        p99 = f"{r['p99_ms']:.3f}" if r["p99_ms"] is not None else "N/A"
        size_str = f"{sz:.2f}" if sz is not None else "N/A"
        print(f"{r['variant']:<30} {r['avg_ms']:>10.3f} {p99:>10} {size_str:>10}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    artifact_dir = os.environ.get(
        "ARTIFACT_DIR",
        os.path.join(os.path.dirname(__file__), "..", "artifacts"),
    )
    benchmark(artifact_dir)
