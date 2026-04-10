// Package features provides an abstraction over the Redis feature store.
package features

import (
	"context"
	"encoding/json"
	"fmt"

	"github.com/redis/go-redis/v9"
)

// UserFeatures mirrors the JSON written by the PySpark streaming job.
type UserFeatures struct {
	Categories  map[string]float64 `json:"categories"`
	TotalClicks float64            `json:"total_clicks"`
}

// Product mirrors the JSON written by the feature-store seed script.
type Product struct {
	ProductID string    `json:"product_id"`
	Name      string    `json:"name"`
	Category  string    `json:"category"`
	Brand     string    `json:"brand"`
	Price     float64   `json:"price"`
	Features  []float32 `json:"features"`
}

// Store is the interface for retrieving features at serving time.
type Store interface {
	GetUserFeatures(ctx context.Context, userID string) (*UserFeatures, error)
}

// RedisStore implements Store backed by Redis.
type RedisStore struct {
	client *redis.Client
}

// NewRedisStore creates a new Redis-backed feature store.
func NewRedisStore(addr string) *RedisStore {
	return &RedisStore{
		client: redis.NewClient(&redis.Options{Addr: addr}),
	}
}

// GetUserFeatures retrieves real-time user features from Redis.
func (s *RedisStore) GetUserFeatures(ctx context.Context, userID string) (*UserFeatures, error) {
	key := fmt.Sprintf("user_features:%s", userID)
	raw, err := s.client.Get(ctx, key).Result()
	if err != nil {
		return nil, fmt.Errorf("redis GET %s: %w", key, err)
	}
	var uf UserFeatures
	if err := json.Unmarshal([]byte(raw), &uf); err != nil {
		return nil, fmt.Errorf("unmarshal user features: %w", err)
	}
	return &uf, nil
}

// Close shuts down the Redis connection.
func (s *RedisStore) Close() error {
	return s.client.Close()
}

// UserFeaturesToVector converts UserFeatures into the float32 vector
// expected by the ONNX model. Layout matches the Python streaming code:
// [cat_0_affinity, ..., cat_19_affinity, total_clicks]
func UserFeaturesToVector(uf *UserFeatures) []float32 {
	categories := []string{
		"sneakers", "boots", "sandals", "loafers", "heels",
		"flats", "running", "basketball", "tennis", "hiking",
		"casual", "formal", "slippers", "clogs", "mules",
		"espadrilles", "wedges", "platforms", "oxfords", "derby",
	}
	vec := make([]float32, 0, len(categories)+1)
	for _, cat := range categories {
		vec = append(vec, float32(uf.Categories[cat]))
	}
	vec = append(vec, float32(uf.TotalClicks))
	return vec
}
