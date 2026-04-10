package features_test

import (
	"testing"

	"velocityrec/serving/internal/features"
)

func TestUserFeaturesToVector_BasicAffinities(t *testing.T) {
	uf := &features.UserFeatures{
		Categories:  map[string]float64{"sneakers": 3, "hiking": 1},
		TotalClicks: 4,
	}

	vec := features.UserFeaturesToVector(uf)

	if len(vec) != 21 {
		t.Fatalf("expected vector length 21, got %d", len(vec))
	}

	// sneakers is index 0
	if vec[0] != 3.0 {
		t.Errorf("sneakers affinity: expected 3.0, got %f", vec[0])
	}

	// hiking is index 9
	if vec[9] != 1.0 {
		t.Errorf("hiking affinity: expected 1.0, got %f", vec[9])
	}

	// total_clicks is last
	if vec[20] != 4.0 {
		t.Errorf("total_clicks: expected 4.0, got %f", vec[20])
	}

	// All other categories should be 0
	for i, v := range vec[:20] {
		if i == 0 || i == 9 {
			continue
		}
		if v != 0 {
			t.Errorf("category %d should be 0, got %f", i, v)
		}
	}
}

func TestUserFeaturesToVector_Empty(t *testing.T) {
	uf := &features.UserFeatures{
		Categories:  map[string]float64{},
		TotalClicks: 0,
	}

	vec := features.UserFeaturesToVector(uf)
	if len(vec) != 21 {
		t.Fatalf("expected 21, got %d", len(vec))
	}

	for i, v := range vec {
		if v != 0 {
			t.Errorf("index %d: expected 0, got %f", i, v)
		}
	}
}

func TestUserFeaturesToVector_UnknownCategory(t *testing.T) {
	uf := &features.UserFeatures{
		Categories:  map[string]float64{"nonexistent": 99},
		TotalClicks: 99,
	}

	vec := features.UserFeaturesToVector(uf)

	for i := 0; i < 20; i++ {
		if vec[i] != 0 {
			t.Errorf("index %d: expected 0 for unknown category, got %f", i, vec[i])
		}
	}
	if vec[20] != 99.0 {
		t.Errorf("total_clicks: expected 99, got %f", vec[20])
	}
}
