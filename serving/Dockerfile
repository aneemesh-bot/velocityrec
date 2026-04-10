FROM golang:1.22-bookworm AS builder

WORKDIR /app
COPY go.mod ./
# go.sum may not exist yet; copy if present
COPY go.su[m] ./
RUN go mod download || true
COPY . .
RUN go mod tidy && CGO_ENABLED=1 go build -o /velocityrec-serving .

FROM debian:bookworm-slim

# Install ONNX Runtime shared library
RUN apt-get update && \
    apt-get install -y --no-install-recommends ca-certificates wget && \
    wget -q https://github.com/microsoft/onnxruntime/releases/download/v1.17.0/onnxruntime-linux-x64-1.17.0.tgz && \
    tar xzf onnxruntime-linux-x64-1.17.0.tgz && \
    cp onnxruntime-linux-x64-1.17.0/lib/* /usr/lib/ && \
    ldconfig && \
    rm -rf onnxruntime-linux-x64-1.17.0* && \
    apt-get purge -y wget && apt-get autoremove -y && \
    rm -rf /var/lib/apt/lists/*

COPY --from=builder /velocityrec-serving /usr/local/bin/velocityrec-serving

EXPOSE 8080
CMD ["velocityrec-serving"]
