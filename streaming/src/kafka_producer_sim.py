"""Kafka click-event simulator for local development.

Produces synthetic click events to the ``click_events`` topic so that the
streaming layer has data to process.
"""

from __future__ import annotations

import json
import random
import time
import os

from kafka import KafkaProducer  # type: ignore[import-unresolved]

from feature_computation import CATEGORIES

USERS = [f"u{i:04d}" for i in range(50)]
PRODUCTS = [f"p{i:04d}" for i in range(100)]


def make_event() -> dict:
    product_id = random.choice(PRODUCTS)
    # product category is deterministic from product id for consistency
    cat_idx = int(product_id[1:]) % len(CATEGORIES)
    return {
        "user_id": random.choice(USERS),
        "product_id": product_id,
        "category": CATEGORIES[cat_idx],
        "timestamp": int(time.time() * 1000),
    }


def run(
    bootstrap_servers: str = "localhost:9092",
    topic: str = "click_events",
    events_per_second: float = 10.0,
) -> None:
    producer = KafkaProducer(
        bootstrap_servers=bootstrap_servers,
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
    )
    print(f"Producing events to {topic} @ ~{events_per_second} eps")
    try:
        while True:
            event = make_event()
            producer.send(topic, value=event)
            time.sleep(1.0 / events_per_second)
    except KeyboardInterrupt:
        pass
    finally:
        producer.flush()
        producer.close()


if __name__ == "__main__":
    servers = os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
    run(bootstrap_servers=servers)
