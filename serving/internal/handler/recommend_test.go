package handler_test

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"velocityrec/serving/internal/features"
	"velocityrec/serving/internal/handler"
)

// ── Mock feature store ──────────────────────────────────────────

type mockStore struct {
	features map[string]*features.UserFeatures
}

func (m *mockStore) GetUserFeatures(_ context.Context, userID string) (*features.UserFeatures, error) {
	if uf, ok := m.features[userID]; ok {
		return uf, nil
	}
	return nil, context.DeadlineExceeded
}

// ── Mock inference engine ───────────────────────────────────────

type mockEngine struct {
	scores []float32
}

func (m *mockEngine) Score(_ []float32, _ []float32, numProducts int) ([]float32, error) {
	if m.scores != nil {
		return m.scores, nil
	}
	out := make([]float32, numProducts)
	for i := range out {
		out[i] = float32(numProducts - i)
	}
	return out, nil
}

func (m *mockEngine) Warmup() error { return nil }
func (m *mockEngine) Close() error  { return nil }

// ── Helpers ─────────────────────────────────────────────────────

func sampleProducts(n int) []features.Product {
	products := make([]features.Product, n)
	for i := range products {
		feats := make([]float32, 31)
		feats[i%20] = 1.0
		products[i] = features.Product{
			ProductID: "p" + string(rune('0'+i%10)),
			Name:      "Test Product",
			Features:  feats,
		}
	}
	return products
}

// ── Tests ───────────────────────────────────────────────────────

func TestRecommendHandler_Success(t *testing.T) {
	store := &mockStore{
		features: map[string]*features.UserFeatures{
			"u0001": {
				Categories:  map[string]float64{"sneakers": 5, "boots": 2},
				TotalClicks: 7,
			},
		},
	}
	engine := &mockEngine{}
	products := sampleProducts(20)

	h := handler.NewRecommendHandler(store, engine, products)

	req := httptest.NewRequest(http.MethodGet, "/recommend?user_id=u0001", nil)
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d: %s", rec.Code, rec.Body.String())
	}

	var resp handler.RecommendResponse
	if err := json.NewDecoder(rec.Body).Decode(&resp); err != nil {
		t.Fatalf("decode response: %v", err)
	}
	if resp.UserID != "u0001" {
		t.Errorf("expected user_id u0001, got %s", resp.UserID)
	}
	if len(resp.Recommendations) != 10 {
		t.Errorf("expected 10 recommendations, got %d", len(resp.Recommendations))
	}
	if resp.LatencyMs <= 0 {
		t.Error("latency should be positive")
	}
}

func TestRecommendHandler_MissingUserID(t *testing.T) {
	h := handler.NewRecommendHandler(&mockStore{}, &mockEngine{}, nil)

	req := httptest.NewRequest(http.MethodGet, "/recommend", nil)
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)

	if rec.Code != http.StatusBadRequest {
		t.Errorf("expected 400, got %d", rec.Code)
	}
}

func TestRecommendHandler_MethodNotAllowed(t *testing.T) {
	h := handler.NewRecommendHandler(&mockStore{}, &mockEngine{}, nil)

	req := httptest.NewRequest(http.MethodPost, "/recommend?user_id=u0001", nil)
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)

	if rec.Code != http.StatusMethodNotAllowed {
		t.Errorf("expected 405, got %d", rec.Code)
	}
}

func TestRecommendHandler_ColdStartUser(t *testing.T) {
	store := &mockStore{features: map[string]*features.UserFeatures{}}
	engine := &mockEngine{}
	products := sampleProducts(5)

	h := handler.NewRecommendHandler(store, engine, products)

	req := httptest.NewRequest(http.MethodGet, "/recommend?user_id=unknown", nil)
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200 for cold-start user, got %d", rec.Code)
	}

	var resp handler.RecommendResponse
	json.NewDecoder(rec.Body).Decode(&resp)
	if len(resp.Recommendations) != 5 {
		t.Errorf("expected 5 recommendations (all products), got %d", len(resp.Recommendations))
	}
}
