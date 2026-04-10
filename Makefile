.PHONY: build up down test test-python test-go train seed-products logs clean

# Build all Docker images
build:
	docker compose build

# Start all services
up: build
	docker compose up -d

# Stop all services
down:
	docker compose down

# Run model training (produces ONNX artifacts)
train:
	docker compose run --rm model-trainer

# Seed product features into Redis
seed-products:
	docker compose run --rm feature-store

# Simulate click traffic
simulate:
	docker compose exec streaming python src/kafka_producer_sim.py

# Run Python tests (model + streaming)
test-python:
	cd model && pip install -q -r requirements.txt && python -m pytest tests/ -v
	cd streaming && pip install -q -r requirements.txt && python -m pytest tests/ -v

# Run Go tests
test-go:
	cd serving && go test ./... -v -count=1

# Run all tests
test: test-python test-go

# View logs
logs:
	docker compose logs -f

# Clean up volumes and artifacts
clean:
	docker compose down -v --remove-orphans
	rm -rf model/artifacts/*
