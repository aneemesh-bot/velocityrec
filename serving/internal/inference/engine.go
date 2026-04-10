// Package inference wraps ONNX Runtime for the Two-Tower model.
package inference

import (
	"fmt"
	"sort"
	"sync"

	ort "github.com/yalue/onnxruntime_go"
)

const (
	// UserDim is the length of the user feature vector.
	UserDim = 21
	// ProductDim is the length of the product feature vector.
	ProductDim = 31
)

// Engine is the interface for scoring users against products.
type Engine interface {
	Score(userFeatures []float32, productFeatures []float32, numProducts int) ([]float32, error)
	Warmup() error
	Close() error
}

// Recommendation is a scored (productIndex, score) pair.
type Recommendation struct {
	Index int
	Score float32
}

// TopK returns the top-k recommendations sorted by descending score.
func TopK(scores []float32, k int) []Recommendation {
	recs := make([]Recommendation, len(scores))
	for i, s := range scores {
		recs[i] = Recommendation{Index: i, Score: s}
	}
	sort.Slice(recs, func(i, j int) bool { return recs[i].Score > recs[j].Score })
	if k > len(recs) {
		k = len(recs)
	}
	return recs[:k]
}

// ONNXEngine uses ONNX Runtime to run the Two-Tower model.
type ONNXEngine struct {
	modelPath string
	mu        sync.Mutex
}

// InitONNXRuntime must be called once before creating any ONNXEngine.
func InitONNXRuntime(libraryPath string) error {
	ort.SetSharedLibraryPath(libraryPath)
	return ort.InitializeEnvironment()
}

// DestroyONNXRuntime cleans up the ONNX Runtime environment.
func DestroyONNXRuntime() error {
	return ort.DestroyEnvironment()
}

// NewONNXEngine creates a new ONNX inference engine for the given model.
func NewONNXEngine(modelPath string) (*ONNXEngine, error) {
	return &ONNXEngine{modelPath: modelPath}, nil
}

// Score runs inference on the Two-Tower model.
func (e *ONNXEngine) Score(userFeatures []float32, productFeatures []float32, numProducts int) ([]float32, error) {
	e.mu.Lock()
	defer e.mu.Unlock()

	userShape := ort.NewShape(1, int64(UserDim))
	userTensor, err := ort.NewTensor(userShape, userFeatures)
	if err != nil {
		return nil, fmt.Errorf("create user tensor: %w", err)
	}
	defer userTensor.Destroy()

	prodShape := ort.NewShape(int64(numProducts), int64(ProductDim))
	prodTensor, err := ort.NewTensor(prodShape, productFeatures)
	if err != nil {
		return nil, fmt.Errorf("create product tensor: %w", err)
	}
	defer prodTensor.Destroy()

	outputShape := ort.NewShape(int64(numProducts))
	outputTensor, err := ort.NewEmptyTensor[float32](outputShape)
	if err != nil {
		return nil, fmt.Errorf("create output tensor: %w", err)
	}
	defer outputTensor.Destroy()

	session, err := ort.NewAdvancedSession(
		e.modelPath,
		[]string{"user_features", "product_features"},
		[]string{"scores"},
		[]ort.ArbitraryTensor{userTensor, prodTensor},
		[]ort.ArbitraryTensor{outputTensor},
		nil,
	)
	if err != nil {
		return nil, fmt.Errorf("create session: %w", err)
	}
	defer session.Destroy()

	if err := session.Run(); err != nil {
		return nil, fmt.Errorf("session run: %w", err)
	}

	data := outputTensor.GetData()
	result := make([]float32, len(data))
	copy(result, data)
	return result, nil
}

// Warmup runs dummy inference to avoid cold-start latency.
func (e *ONNXEngine) Warmup() error {
	dummyUser := make([]float32, UserDim)
	dummyProducts := make([]float32, ProductDim*10)
	_, err := e.Score(dummyUser, dummyProducts, 10)
	return err
}

// Close is a no-op for ONNXEngine (sessions are created per-call).
func (e *ONNXEngine) Close() error {
	return nil
}
