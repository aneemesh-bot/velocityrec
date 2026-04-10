package inference_test

import (
	"testing"

	"velocityrec/serving/internal/inference"
)

func TestTopK_BasicOrdering(t *testing.T) {
	scores := []float32{0.1, 0.9, 0.5, 0.3, 0.8}
	recs := inference.TopK(scores, 3)

	if len(recs) != 3 {
		t.Fatalf("expected 3 results, got %d", len(recs))
	}

	// Should be sorted descending by score
	if recs[0].Index != 1 || recs[0].Score != 0.9 {
		t.Errorf("rank 0: expected index=1 score=0.9, got index=%d score=%f", recs[0].Index, recs[0].Score)
	}
	if recs[1].Index != 4 || recs[1].Score != 0.8 {
		t.Errorf("rank 1: expected index=4 score=0.8, got index=%d score=%f", recs[1].Index, recs[1].Score)
	}
	if recs[2].Index != 2 || recs[2].Score != 0.5 {
		t.Errorf("rank 2: expected index=2 score=0.5, got index=%d score=%f", recs[2].Index, recs[2].Score)
	}
}

func TestTopK_KLargerThanInput(t *testing.T) {
	scores := []float32{0.2, 0.8}
	recs := inference.TopK(scores, 10)

	if len(recs) != 2 {
		t.Errorf("expected 2 results when k > len(scores), got %d", len(recs))
	}
}

func TestTopK_Empty(t *testing.T) {
	recs := inference.TopK(nil, 5)
	if len(recs) != 0 {
		t.Errorf("expected 0 results for nil scores, got %d", len(recs))
	}
}

func TestTopK_SingleElement(t *testing.T) {
	scores := []float32{42.0}
	recs := inference.TopK(scores, 1)

	if len(recs) != 1 {
		t.Fatalf("expected 1, got %d", len(recs))
	}
	if recs[0].Index != 0 || recs[0].Score != 42.0 {
		t.Errorf("expected index=0 score=42, got index=%d score=%f", recs[0].Index, recs[0].Score)
	}
}

func TestTopK_NegativeScores(t *testing.T) {
	scores := []float32{-1.0, -5.0, -0.5, -3.0}
	recs := inference.TopK(scores, 2)

	if recs[0].Index != 2 {
		t.Errorf("expected highest score at index 2, got %d", recs[0].Index)
	}
	if recs[1].Index != 0 {
		t.Errorf("expected second highest at index 0, got %d", recs[1].Index)
	}
}
