from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram, generate_latest

REQUESTS_TOTAL = Counter(
    "stylograph_requests_total",
    "Total inference requests",
    labelnames=("status",),
)

QUEUE_DEPTH = Gauge(
    "stylograph_queue_depth",
    "Number of jobs waiting in the inference queue",
)

INFERENCE_DURATION = Histogram(
    "stylograph_inference_duration_seconds",
    "GPU inference duration per request",
    buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0),
)

QUEUE_WAIT_DURATION = Histogram(
    "stylograph_queue_wait_seconds",
    "Time spent waiting in queue before inference starts",
    buckets=(0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 30.0),
)

REQUEST_DURATION = Histogram(
    "stylograph_request_duration_seconds",
    "End-to-end request duration including queue wait",
    buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0),
)

ACTIVE_REQUESTS = Gauge(
    "stylograph_active_requests",
    "Requests currently being processed (inference running)",
)


def metrics_payload() -> bytes:
    return generate_latest()
