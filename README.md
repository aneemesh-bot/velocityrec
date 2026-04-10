# VelocityRec

A low-latency, stream-enriched product recommendation engine with sub-50 ms inference SLA.

## Architecture

```
Click events ──► Kafka ──► PySpark Streaming ──► Redis (user features)
                                                       │
HTTP request ──► Nginx LB ──► Go Serving ──────────────┘
                                │                      │
                                ├─ Read user features ◄┘
                                ├─ Load product features (JSON)
                                ├─ ONNX Runtime inference
                                └─► Top-10 recommendations (JSON)

Airflow (daily retrain)          Prometheus + Grafana (observability)
```

## Tech Stack

| Component           | Technology                              |
|--------------------|-----------------------------------------|
| Stream Processing  | PySpark Structured Streaming + Kafka    |
| Feature Store      | Feast (definitions) + Redis (online)    |
| Model Framework    | PyTorch (train) → ONNX (serve)          |
| Model Optimisation | ONNX int8 dynamic quantisation          |
| Inference Wrapper  | Go + ONNX Runtime                       |
| Load Balancer      | Nginx (least-conn)                      |
| Orchestration      | Apache Airflow                          |
| Observability      | Prometheus + Grafana                    |
| Containerisation   | Docker Compose                          |

## Prerequisites

- Docker & Docker Compose v2
- Go 1.22+ (for local Go tests)
- Python 3.11+ (for local Python tests)

## Quick Start

```bash
# 1. Build all images
make build

# 2. Train the model (produces ONNX artefacts)
make train

# 3. Seed product catalog into Redis
make seed-products

# 4. Start everything
make up

# 5. Simulate click traffic
make simulate
```

## Endpoints

| Endpoint                            | Description                         |
|-------------------------------------|-------------------------------------|
| `GET localhost:8080/recommend?user_id=u0001` | Top-10 recommendations    |
| `GET localhost:8080/health`          | Health check                       |
| `GET localhost:8081/metrics`         | Prometheus metrics (serving-1)     |
| `localhost:9090`                     | Prometheus UI                      |
| `localhost:3000`                     | Grafana (admin / admin)            |
| `localhost:8083`                     | Airflow UI (admin / admin)         |

## Running Tests

```bash
# Python tests (model + streaming)
cd model && pip install -r requirements.txt && python -m pytest tests/ -v
cd streaming && pip install -r test-requirements.txt && python -m pytest tests/ -v

# Go tests (serving)
cd serving && go test ./... -v
```

## Project Structure

```
velocityrec/
├── streaming/          # Phase 1: PySpark click-event processor
│   ├── src/
│   │   ├── click_stream_processor.py
│   │   ├── feature_computation.py     # Pure, testable feature logic
│   │   └── kafka_producer_sim.py      # Traffic simulator
│   └── tests/
├── feature_store/      # Feast definitions + Redis seed script
│   └── feature_repo/
├── model/              # Phase 2: Two-Tower PyTorch model
│   ├── src/
│   │   ├── two_tower_model.py
│   │   ├── dataset.py
│   │   ├── train.py
│   │   ├── export_onnx.py            # ONNX export + int8 quantisation
│   │   └── benchmark.py              # Latency & memory comparison
│   └── tests/
├── serving/            # Phase 3: Go high-concurrency service
│   ├── main.go
│   └── internal/
│       ├── config/
│       ├── handler/                   # /recommend endpoint
│       ├── features/                  # Redis feature store client
│       ├── inference/                 # ONNX Runtime wrapper
│       └── middleware/                # Prometheus metrics + warm-up
├── airflow/            # Phase 4: Daily retrain DAG
│   └── dags/
├── monitoring/         # Prometheus alerts + Grafana dashboards
├── nginx/              # Load balancer config
├── docker-compose.yml
└── Makefile
```

## Design Decisions

### Multi-Language Connectors
- **Python** (streaming + ML): PySpark processes click events → writes user features to Redis as JSON.
- **Go** (serving): Reads the same Redis keys, deserialises JSON, and feeds float32 vectors to ONNX Runtime via CGo bindings (`yalue/onnxruntime_go`).
- **Contract**: Both sides share the same canonical category list and vector layout `[cat_0 … cat_19, total_clicks]` with length 21.

### Model ↔ Serving Interface
The trained PyTorch model is exported to ONNX with named inputs:
- `user_features`: `float32 [1, 21]`
- `product_features`: `float32 [N, 31]` (dynamic axis)
- Output `scores`: `float32 [N]`

Product features are loaded from `products.json` at Go service startup. User features are fetched from Redis in real time.

### High Availability
Two Go serving instances run behind an Nginx least-connection load balancer. Each instance performs ONNX warm-up on startup to avoid cold-start latency spikes.

### Observability
- `inference_latency_seconds` histogram tracks P50/P99 latency per endpoint.
- Prometheus alert fires when P99 > 50 ms for 30 seconds.
- Grafana dashboard auto-provisions via file-based provisioning.
