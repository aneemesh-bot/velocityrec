"""Feast feature definitions for VelocityRec.

Defines the online feature views consumed by the serving layer.
"""

from datetime import timedelta

from feast import Entity, FeatureView, Field, PushSource
from feast.types import Float32, Int64, String

# ── Entities ──────────────────────────────────────────────────────
user = Entity(
    name="user_id",
    join_keys=["user_id"],
    description="Unique user identifier",
)

product = Entity(
    name="product_id",
    join_keys=["product_id"],
    description="Unique product identifier",
)

# ── Push sources (streaming writes into these) ───────────────────
user_clicks_push = PushSource(
    name="user_click_features_push",
    batch_source=None,  # online-only; no offline materialisation
)

# ── Feature Views ────────────────────────────────────────────────
user_click_features = FeatureView(
    name="user_click_features",
    entities=[user],
    ttl=timedelta(minutes=5),
    schema=[
        Field(name="total_clicks", dtype=Int64),
        # Category affinities stored as a JSON string for flexibility
        Field(name="category_affinities", dtype=String),
    ],
    source=user_clicks_push,
    online=True,
)
