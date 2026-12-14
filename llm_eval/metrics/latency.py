"""Latency guardrail metric."""

from __future__ import annotations

from ..models import Prediction, TestCase
from .base import BaseMetric


class LatencyMetric(BaseMetric):
    """Score = 1 when latency <= budget, decaying linearly up to 2x budget."""

    name = "latency"

    def __init__(self, threshold: float = 1.0, max_ms: float = 2000.0) -> None:
        super().__init__(threshold)
        if max_ms <= 0:
            raise ValueError("max_ms must be > 0")
        self.max_ms = max_ms

    def score(self, case: TestCase, prediction: Prediction) -> float:
        latency = max(0.0, prediction.latency_ms)
        if latency <= self.max_ms:
            return 1.0
        return max(0.0, 1.0 - (latency - self.max_ms) / self.max_ms)

    def reason(self, score: float) -> str:
        return f"latency score={score:.3f} (budget={self.max_ms:.0f}ms)"
