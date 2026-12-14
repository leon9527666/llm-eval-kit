"""Core data models.

All models are plain dataclasses so results serialize cleanly to JSON without
pulling in pydantic or any other runtime dependency.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class TestCase:
    """A single evaluation sample."""

    __test__ = False  # prevent pytest from collecting this dataclass as a test

    id: str
    question: str
    reference: str = ""
    contexts: List[str] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.id:
            raise ValueError("TestCase.id must not be empty")
        if not self.question:
            raise ValueError(f"TestCase {self.id}: question must not be empty")
        if not isinstance(self.contexts, list):
            raise ValueError(f"TestCase {self.id}: contexts must be a list")


@dataclass
class Prediction:
    """Model output plus optional retrieved contexts for a test case."""

    case_id: str
    answer: str = ""
    contexts: List[str] = field(default_factory=list)
    latency_ms: float = 0.0
    error: Optional[str] = None


@dataclass
class MetricScore:
    """Result of one metric on one sample."""

    name: str
    score: float
    passed: bool
    threshold: float = 0.0
    reason: str = ""

    def __post_init__(self) -> None:
        if not 0.0 <= self.score <= 1.0:
            raise ValueError(f"Metric {self.name}: score must be in [0,1], got {self.score}")


@dataclass
class EvalResult:
    """Evaluation outcome for one sample."""

    case: TestCase
    prediction: Prediction
    scores: List[MetricScore] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return bool(self.scores) and all(s.passed for s in self.scores)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "case_id": self.case.id,
            "question": self.case.question,
            "reference": self.case.reference,
            "answer": self.prediction.answer,
            "latency_ms": round(self.prediction.latency_ms, 2),
            "error": self.prediction.error,
            "passed": self.passed,
            "scores": [asdict(s) for s in self.scores],
        }


@dataclass
class EvalReport:
    """Aggregated result of an evaluation run."""

    results: List[EvalResult]
    created_at: float = field(default_factory=time.time)
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def passed(self) -> int:
        return sum(1 for r in self.results if r.passed)

    @property
    def pass_rate(self) -> float:
        return self.passed / self.total if self.total else 0.0

    def metric_average(self, name: str) -> Optional[float]:
        values = [
            s.score
            for r in self.results
            for s in r.scores
            if s.name == name
        ]
        return sum(values) / len(values) if values else None

    def to_dict(self) -> Dict[str, Any]:
        scores: Dict[str, List[float]] = {}
        for r in self.results:
            for s in r.scores:
                scores.setdefault(s.name, []).append(s.score)
        return {
            "meta": self.meta,
            "created_at": self.created_at,
            "summary": {
                "total": self.total,
                "passed": self.passed,
                "pass_rate": round(self.pass_rate, 4),
                "metric_averages": {
                    k: round(sum(v) / len(v), 4) for k, v in scores.items()
                },
                "avg_latency_ms": round(
                    sum(r.prediction.latency_ms for r in self.results) / self.total, 2
                )
                if self.total
                else 0.0,
            },
            "results": [r.to_dict() for r in self.results],
        }
