package middleware

import (
	"net/http"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/promhttp"
)

var (
	InferenceLatency = prometheus.NewHistogramVec(
		prometheus.HistogramOpts{
			Name:    "velocityrec_inference_latency_seconds",
			Help:    "Histogram of inference latency in seconds.",
			Buckets: []float64{0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0},
		},
		[]string{"status"},
	)

	RequestsTotal = prometheus.NewCounterVec(
		prometheus.CounterOpts{
			Name: "velocityrec_requests_total",
			Help: "Total number of recommendation requests.",
		},
		[]string{"status"},
	)
)

func init() {
	prometheus.MustRegister(InferenceLatency)
	prometheus.MustRegister(RequestsTotal)
}

// Metrics wraps an http.Handler and records request count and latency.
func Metrics(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		timer := prometheus.NewTimer(prometheus.ObserverFunc(func(v float64) {
			InferenceLatency.WithLabelValues("ok").Observe(v)
		}))
		defer timer.ObserveDuration()

		rec := &statusRecorder{ResponseWriter: w, statusCode: http.StatusOK}
		next.ServeHTTP(rec, r)

		status := "ok"
		if rec.statusCode >= 400 {
			status = "error"
		}
		RequestsTotal.WithLabelValues(status).Inc()
	})
}

// PrometheusHandler returns the standard Prometheus metrics HTTP handler.
func PrometheusHandler() http.Handler {
	return promhttp.Handler()
}

// statusRecorder captures the HTTP status code written by the handler.
type statusRecorder struct {
	http.ResponseWriter
	statusCode int
}

func (r *statusRecorder) WriteHeader(code int) {
	r.statusCode = code
	r.ResponseWriter.WriteHeader(code)
}
