package main

import (
	"context"
	"encoding/json"
	"log"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"

	"velocityrec/serving/internal/config"
	"velocityrec/serving/internal/features"
	"velocityrec/serving/internal/handler"
	"velocityrec/serving/internal/inference"
	"velocityrec/serving/internal/middleware"
)

func main() {
	cfg := config.Load()

	// ── Initialise ONNX Runtime ─────────────────────────────
	if err := inference.InitONNXRuntime(cfg.ONNXLibPath); err != nil {
		log.Fatalf("ONNX Runtime init: %v", err)
	}
	defer inference.DestroyONNXRuntime()

	engine, err := inference.NewONNXEngine(cfg.ONNXModelPath)
	if err != nil {
		log.Fatalf("create ONNX engine: %v", err)
	}
	defer engine.Close()

	// ── Warm-up ─────────────────────────────────────────────
	middleware.WarmupEngine(engine, 5)

	// ── Load product catalog ────────────────────────────────
	products, err := loadProducts(cfg.ProductsPath)
	if err != nil {
		log.Fatalf("load products: %v", err)
	}
	log.Printf("Loaded %d products from %s", len(products), cfg.ProductsPath)

	// ── Feature store (Redis) ───────────────────────────────
	store := features.NewRedisStore(cfg.RedisAddr)
	defer store.Close()

	// ── HTTP mux ────────────────────────────────────────────
	recHandler := handler.NewRecommendHandler(store, engine, products)

	mux := http.NewServeMux()
	mux.Handle("/recommend", middleware.Metrics(recHandler))
	mux.HandleFunc("/health", func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusOK)
		w.Write([]byte(`{"status":"ok"}`))
	})
	mux.Handle("/metrics", middleware.PrometheusHandler())

	server := &http.Server{
		Addr:         ":" + cfg.Port,
		Handler:      mux,
		ReadTimeout:  5 * time.Second,
		WriteTimeout: 10 * time.Second,
		IdleTimeout:  60 * time.Second,
	}

	// ── Graceful shutdown ───────────────────────────────────
	go func() {
		sigCh := make(chan os.Signal, 1)
		signal.Notify(sigCh, syscall.SIGINT, syscall.SIGTERM)
		<-sigCh
		log.Println("Shutting down...")
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		server.Shutdown(ctx)
	}()

	log.Printf("Serving on :%s", cfg.Port)
	if err := server.ListenAndServe(); err != http.ErrServerClosed {
		log.Fatalf("server: %v", err)
	}
}

func loadProducts(path string) ([]features.Product, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var products []features.Product
	if err := json.Unmarshal(data, &products); err != nil {
		return nil, err
	}
	return products, nil
}
