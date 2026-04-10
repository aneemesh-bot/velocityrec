package middleware

import (
	"log"
	"time"

	"velocityrec/serving/internal/inference"
)

// WarmupEngine runs a few dummy inference passes to avoid cold-start
// latency spikes during the first real requests after deployment.
func WarmupEngine(engine inference.Engine, rounds int) {
	log.Printf("Running %d warm-up inference rounds...", rounds)
	start := time.Now()
	for i := 0; i < rounds; i++ {
		if err := engine.Warmup(); err != nil {
			log.Printf("Warm-up round %d failed: %v", i+1, err)
			return
		}
	}
	log.Printf("Warm-up complete in %s", time.Since(start))
}
