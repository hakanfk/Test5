"""
Lightweight operational metrics recorder.

Used by the broker to time order placement, by the live engine to time
loop iterations, and by the broker to record expected-vs-realized prices
for slippage. No external dependencies.

Each MetricsRecorder is a named bounded deque of float samples, plus a
summarize() method that returns count / mean / p50 / p95 / p99 / min / max.
The MetricsRegistry aggregates all recorders for snapshotting into the
dashboard state file.

Typical use:

    from utils.metrics import metrics
    with metrics.timer("order.place_market"):
        result = await broker.place_order(...)
    metrics.observe("slippage_bps", computed_bps)
    metrics.observe("loop_iter_seconds", iter_seconds)

The summary lives in metrics.snapshot() — call this when you write the
state file:

    state["metrics"] = metrics.snapshot()
"""

from __future__ import annotations

import time
from collections import deque
from contextlib import contextmanager
from typing import Deque, Dict, Iterator


class MetricsRecorder:
    """A bounded, thread-friendly numeric sampler with percentile summary."""

    __slots__ = ("name", "_samples", "_total", "_count")

    def __init__(self, name: str, maxlen: int = 1000) -> None:
        self.name = name
        self._samples: Deque[float] = deque(maxlen=maxlen)
        # Running totals for cheap mean over the full lifetime, not just window.
        self._total: float = 0.0
        self._count: int = 0

    def observe(self, value: float) -> None:
        self._samples.append(float(value))
        self._total += float(value)
        self._count += 1

    def summarize(self) -> dict:
        n = len(self._samples)
        if n == 0:
            return {"count": 0}
        sorted_s = sorted(self._samples)

        def pct(p: float) -> float:
            # Nearest-rank percentile — adequate for ops dashboards.
            idx = max(0, min(n - 1, int(round(p / 100 * (n - 1)))))
            return sorted_s[idx]

        return {
            "count":        self._count,           # lifetime count
            "window":       n,                     # samples in window
            "mean":         sum(self._samples) / n,
            "lifetime_mean": self._total / self._count if self._count else 0.0,
            "p50":          pct(50),
            "p95":          pct(95),
            "p99":          pct(99),
            "min":          sorted_s[0],
            "max":          sorted_s[-1],
        }


class MetricsRegistry:
    """A bag of named MetricsRecorders plus a contextmanager timer."""

    def __init__(self, default_maxlen: int = 1000) -> None:
        self._recorders: Dict[str, MetricsRecorder] = {}
        self._default_maxlen = default_maxlen

    def recorder(self, name: str) -> MetricsRecorder:
        if name not in self._recorders:
            self._recorders[name] = MetricsRecorder(name, self._default_maxlen)
        return self._recorders[name]

    def observe(self, name: str, value: float) -> None:
        self.recorder(name).observe(value)

    @contextmanager
    def timer(self, name: str) -> Iterator[None]:
        """Context manager that records elapsed wall-clock seconds."""
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.observe(name, time.perf_counter() - t0)

    def snapshot(self) -> dict:
        """Return a JSON-serializable dict of every recorder's summary."""
        return {name: rec.summarize() for name, rec in self._recorders.items()}


# Singleton used everywhere.
metrics = MetricsRegistry()
