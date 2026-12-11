"""Structured logging, rate limiting, and runtime monitoring metrics."""

from collections import defaultdict, deque
import json
import logging
import time
from typing import Any

from fastapi import HTTPException, Request

logger = logging.getLogger("churn_api")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


def log_event(event: str, **fields: Any) -> None:
    """Emit structured JSON log line."""
    payload = {"event": event, **fields}
    logger.info(json.dumps(payload, default=str))


class MonitoringState:
    """Tracks live API health, error counts, and sliding-window per-IP request limits."""

    def __init__(self, rate_limit_per_minute: int = 120) -> None:
        self.started_at = time.time()
        self.rate_limit_per_minute = rate_limit_per_minute
        self.total_requests = 0
        self.validation_errors = 0
        self.server_errors = 0
        self.rate_limited_requests = 0
        self.latencies_ms: deque[float] = deque(maxlen=500)
        self.ip_windows: dict[str, deque[float]] = defaultdict(deque)

    def check_rate_limit(self, client_ip: str) -> None:
        if self.rate_limit_per_minute <= 0:
            return
        now = time.time()
        window = self.ip_windows[client_ip]
        while window and now - window[0] > 60.0:
            window.popleft()
        if len(window) >= self.rate_limit_per_minute:
            self.rate_limited_requests += 1
            raise HTTPException(
                status_code=429,
                detail=f"Rate limit exceeded ({self.rate_limit_per_minute} requests/minute).",
            )
        window.append(now)

    def record_request(self, status_code: int, latency_ms: float) -> None:
        self.total_requests += 1
        self.latencies_ms.append(latency_ms)
        if status_code in (400, 413, 422):
            self.validation_errors += 1
        elif status_code >= 500:
            self.server_errors += 1

    def snapshot(self) -> dict[str, Any]:
        avg_latency = (
            round(sum(self.latencies_ms) / len(self.latencies_ms), 2)
            if self.latencies_ms
            else 0.0
        )
        return {
            "uptime_seconds": round(time.time() - self.started_at, 1),
            "total_requests": self.total_requests,
            "validation_errors": self.validation_errors,
            "server_errors": self.server_errors,
            "rate_limited_requests": self.rate_limited_requests,
            "avg_latency_ms": avg_latency,
        }


def get_client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"
