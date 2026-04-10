// Package config provides environment-based configuration for the serving layer.
package config

import "os"

// Config holds all serving-layer configuration.
type Config struct {
	Port          string
	RedisAddr     string
	ONNXModelPath string
	ProductsPath  string
	ONNXLibPath   string
}

// Load reads configuration from environment variables with sensible defaults.
func Load() Config {
	return Config{
		Port:          getenv("PORT", "8080"),
		RedisAddr:     getenv("REDIS_ADDR", "localhost:6379"),
		ONNXModelPath: getenv("ONNX_MODEL_PATH", "model/two_tower_quantized.onnx"),
		ProductsPath:  getenv("PRODUCTS_PATH", "model/products.json"),
		ONNXLibPath:   getenv("ONNX_LIB_PATH", "/usr/lib/libonnxruntime.so"),
	}
}

func getenv(key, fallback string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return fallback
}
