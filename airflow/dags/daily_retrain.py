"""Airflow DAG: Daily Retrain Pipeline for VelocityRec.

Orchestrates:
1. Pull historical click data (simulated from a "Gold" table)
2. Train the Two-Tower model
3. Export to ONNX + quantise
4. Register artefacts for serving (copy to shared volume)
"""

from datetime import datetime, timedelta

from airflow import DAG  # type: ignore[import-unresolved]
from airflow.operators.python import PythonOperator  # type: ignore[import-unresolved]
from airflow.operators.bash import BashOperator  # type: ignore[import-unresolved]

default_args = {
    "owner": "velocityrec",
    "depends_on_past": False,
    "email_on_failure": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}

ARTIFACT_DIR = "/tmp/velocityrec_artifacts"


def pull_historical_data(**kwargs):
    """Simulate pulling historical data from a Gold table."""
    import json
    import os
    import random

    os.makedirs(ARTIFACT_DIR, exist_ok=True)

    # Generate synthetic historical data
    categories = [
        "sneakers", "boots", "sandals", "loafers", "heels",
        "flats", "running", "basketball", "tennis", "hiking",
        "casual", "formal", "slippers", "clogs", "mules",
        "espadrilles", "wedges", "platforms", "oxfords", "derby",
    ]
    data = []
    for _ in range(50_000):
        data.append({
            "user_id": f"u{random.randint(0, 999):04d}",
            "product_id": f"p{random.randint(0, 99):04d}",
            "category": random.choice(categories),
            "timestamp": int(datetime.now().timestamp() * 1000),
        })

    path = os.path.join(ARTIFACT_DIR, "historical_clicks.json")
    with open(path, "w") as f:
        json.dump(data, f)

    print(f"Wrote {len(data)} historical events → {path}")
    return path


def train_model(**kwargs):
    """Train the Two-Tower model on historical data."""
    import os
    import sys

    # In production this would import from the model package;
    # here we simulate the training step.
    print("Training Two-Tower model...")
    print(f"Artefacts will be stored in {ARTIFACT_DIR}")

    # Simulate training time
    import time
    time.sleep(2)

    # Create dummy artefact markers
    for name in ["two_tower.pt", "two_tower.onnx", "two_tower_quantized.onnx"]:
        path = os.path.join(ARTIFACT_DIR, name)
        with open(path, "w") as f:
            f.write("placeholder")
        print(f"  → {path}")


def register_model(**kwargs):
    """Register the trained model for serving (copy to shared volume)."""
    print(f"Model artefacts registered from {ARTIFACT_DIR}")
    print("Serving instances will pick up the new model on next warm-up cycle.")


with DAG(
    dag_id="velocityrec_daily_retrain",
    default_args=default_args,
    description="Daily retrain pipeline for VelocityRec recommendation model",
    schedule_interval="@daily",
    start_date=datetime(2025, 1, 1),
    catchup=False,
    tags=["velocityrec", "ml"],
) as dag:

    pull_data = PythonOperator(
        task_id="pull_historical_data",
        python_callable=pull_historical_data,
    )

    train = PythonOperator(
        task_id="train_model",
        python_callable=train_model,
    )

    export = BashOperator(
        task_id="export_onnx",
        bash_command=f"echo 'Exporting model to ONNX from {ARTIFACT_DIR}'",
    )

    register = PythonOperator(
        task_id="register_model",
        python_callable=register_model,
    )

    pull_data >> train >> export >> register  # type: ignore[expression-not-assigned]
