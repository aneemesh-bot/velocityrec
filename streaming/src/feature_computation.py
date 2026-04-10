"""VelocityRec Streaming – Pure feature-computation helpers.

These functions are stateless and fully testable without Spark or Redis.
"""

from __future__ import annotations

import json
from typing import Any

# Canonical ordered list shared across streaming, training, and serving.
CATEGORIES: list[str] = [
    "sneakers", "boots", "sandals", "loafers", "heels",
    "flats", "running", "basketball", "tennis", "hiking",
    "casual", "formal", "slippers", "clogs", "mules",
    "espadrilles", "wedges", "platforms", "oxfords", "derby",
]

NUM_CATEGORIES: int = len(CATEGORIES)
USER_FEATURE_DIM: int = NUM_CATEGORIES + 1  # category affinities + total_clicks


def compute_user_features(click_events: list[dict[str, Any]]) -> dict[str, dict]:
    """Aggregate click events into per-user feature dicts.

    Parameters
    ----------
    click_events : list of dicts
        Each dict must have ``user_id`` and ``category`` keys.

    Returns
    -------
    dict  mapping ``user_id`` → ``{"categories": {cat: count}, "total_clicks": N}``
    """
    user_features: dict[str, dict] = {}
    for event in click_events:
        uid = event["user_id"]
        category = event["category"]
        if uid not in user_features:
            user_features[uid] = {"categories": {}, "total_clicks": 0}
        cats = user_features[uid]["categories"]
        cats[category] = cats.get(category, 0) + 1
        user_features[uid]["total_clicks"] += 1
    return user_features


def user_features_to_vector(features: dict, category_list: list[str] | None = None) -> list[float]:
    """Convert a user-features dict into a fixed-length float vector.

    Vector layout: ``[affinity_cat_0, ..., affinity_cat_N-1, total_clicks]``
    """
    if category_list is None:
        category_list = CATEGORIES
    vec: list[float] = []
    cats = features.get("categories", {})
    for cat in category_list:
        vec.append(float(cats.get(cat, 0)))
    vec.append(float(features.get("total_clicks", 0)))
    return vec


def serialize_features(features: dict) -> str:
    """JSON-encode a features dict for Redis storage."""
    return json.dumps(features, separators=(",", ":"))


def deserialize_features(raw: str) -> dict:
    """Decode a JSON features string from Redis."""
    return json.loads(raw)
