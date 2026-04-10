// Package handler implements the recommendation HTTP endpoint.
package handler

import (
	"context"
	"encoding/json"
	"log"
	"net/http"
	"time"

	"velocityrec/serving/internal/features"
	"velocityrec/serving/internal/inference"
)

const topK = 10

// RecommendHandler serves GET /recommend?user_id=<id>.
type RecommendHandler struct {
	store    features.Store
	engine   inference.Engine
	products []features.Product
}

type RecommendResponse struct {
	UserID          string         `json:"user_id"`
	Recommendations []ProductScore `json:"recommendations"`
	LatencyMs       float64        `json:"latency_ms"`
}

type ProductScore struct {
	ProductID string  `json:"product_id"`
	Name      string  `json:"name"`
	Score     float32 `json:"score"`
}

func NewRecommendHandler(
	store features.Store,
	engine inference.Engine,
	products []features.Product,
) *RecommendHandler {
	return &RecommendHandler{
		store:    store,
		engine:   engine,
		products: products,
	}
}

func (h *RecommendHandler) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}

	userID := r.URL.Query().Get("user_id")
	if userID == "" {
		http.Error(w, `missing required query parameter "user_id"`, http.StatusBadRequest)
		return
	}

	start := time.Now()

	ctx, cancel := context.WithTimeout(r.Context(), 2*time.Second)
	defer cancel()

	// 1. Fetch real-time user features from Redis
	uf, err := h.store.GetUserFeatures(ctx, userID)
	if err != nil {
		// Fall back to a zero-vector for cold-start users
		log.Printf("user %s features not found, using cold-start defaults: %v", userID, err)
		uf = &features.UserFeatures{Categories: map[string]float64{}, TotalClicks: 0}
	}
	userVec := features.UserFeaturesToVector(uf)

	// 2. Flatten product features into a contiguous slice
	numProducts := len(h.products)
	prodFlat := make([]float32, 0, numProducts*inference.ProductDim)
	for _, p := range h.products {
		prodFlat = append(prodFlat, p.Features...)
	}

	// 3. Run ONNX inference
	scores, err := h.engine.Score(userVec, prodFlat, numProducts)
	if err != nil {
		log.Printf("inference error: %v", err)
		http.Error(w, "inference failed", http.StatusInternalServerError)
		return
	}

	// 4. Pick top-K
	recs := inference.TopK(scores, topK)
	resp := RecommendResponse{
		UserID:    userID,
		LatencyMs: float64(time.Since(start).Microseconds()) / 1000.0,
	}
	for _, rec := range recs {
		if rec.Index < numProducts {
			p := h.products[rec.Index]
			resp.Recommendations = append(resp.Recommendations, ProductScore{
				ProductID: p.ProductID,
				Name:      p.Name,
				Score:     rec.Score,
			})
		}
	}

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(resp)
}
