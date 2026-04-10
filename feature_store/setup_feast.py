"""Seed product catalog and features into Redis.

Generates NUM_PRODUCTS synthetic products with deterministic features
and stores them so the Go serving layer can load them at startup.
Also applies the Feast feature store definitions.
"""

from __future__ import annotations

import json
import os
import random

import redis

NUM_PRODUCTS = 100
NUM_CATEGORIES = 20
NUM_BRANDS = 10

CATEGORIES = [
    "sneakers", "boots", "sandals", "loafers", "heels",
    "flats", "running", "basketball", "tennis", "hiking",
    "casual", "formal", "slippers", "clogs", "mules",
    "espadrilles", "wedges", "platforms", "oxfords", "derby",
]

BRANDS = [
    "Nike", "Adidas", "Puma", "Reebok", "NewBalance",
    "Converse", "Vans", "Asics", "Saucony", "Fila",
]


def generate_product(pid: int) -> dict:
    random.seed(pid)  # deterministic per product
    cat_idx = pid % NUM_CATEGORIES
    brand_idx = pid % NUM_BRANDS
    price = round(random.uniform(20.0, 250.0), 2)

    # Build feature vector: category one-hot (20) + brand one-hot (10) + price (1)
    features: list[float] = [0.0] * NUM_CATEGORIES
    features[cat_idx] = 1.0
    brand_vec = [0.0] * NUM_BRANDS
    brand_vec[brand_idx] = 1.0
    features.extend(brand_vec)
    features.append(price / 250.0)  # normalise to [0, 1]

    return {
        "product_id": f"p{pid:04d}",
        "name": f"{BRANDS[brand_idx]} {CATEGORIES[cat_idx].title()} #{pid}",
        "category": CATEGORIES[cat_idx],
        "brand": BRANDS[brand_idx],
        "price": price,
        "features": features,
    }


def seed(redis_host: str, redis_port: int) -> None:
    r = redis.Redis(host=redis_host, port=redis_port, decode_responses=True)

    products = [generate_product(i) for i in range(NUM_PRODUCTS)]

    pipe = r.pipeline()
    for p in products:
        pipe.set(f"product:{p['product_id']}", json.dumps(p))
        pipe.sadd("product_catalog", p["product_id"])
    pipe.execute()

    print(f"Seeded {NUM_PRODUCTS} products into Redis at {redis_host}:{redis_port}")


if __name__ == "__main__":
    host = os.environ.get("REDIS_HOST", "localhost")
    port = int(os.environ.get("REDIS_PORT", "6379"))
    seed(host, port)
