"""Metric base class with shared normalization helpers."""

from __future__ import annotations

import re
import unicodedata
from abc import ABC, abstractmethod
from typing import List

from ..models import MetricScore, Prediction, TestCase

_UNICODE_PUNCT = re.compile(r"[^\w\s\u4e00-\u9fff]", re.UNICODE)


def normalize(text: str) -> str:
    """Lowercase, NFKC-normalize and strip punctuation (keeps CJK)."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = _UNICODE_PUNCT.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str) -> List[str]:
    """Simple tokenizer that handles both English words and CJK characters."""
    normalized = normalize(text)
    tokens: List[str] = []
    for chunk in normalized.split():
        if re.match(r"^[\u4e00-\u9fff]+$", chunk):
            tokens.extend(chunk)
            # bigrams for CJK improve partial-match sensitivity
            tokens.extend(chunk[i : i + 2] for i in range(len(chunk) - 1))
        else:
            tokens.append(chunk)
    return tokens


class BaseMetric(ABC):
    """A metric scores one sample in [0, 1] and decides pass/fail by threshold."""

    name = "base"

    def __init__(self, threshold: float = 0.0) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"{self.name}: threshold must be in [0,1]")
        self.threshold = threshold

    @abstractmethod
    def score(self, case: TestCase, prediction: Prediction) -> float:
        """Compute the raw score in [0, 1]."""

    def reason(self, score: float) -> str:
        return f"{self.name}={score:.3f} (threshold={self.threshold:.3f})"

    def evaluate(self, case: TestCase, prediction: Prediction) -> MetricScore:
        if prediction.error:
            return MetricScore(
                name=self.name,
                score=0.0,
                passed=False,
                threshold=self.threshold,
                reason=f"prediction error: {prediction.error}",
            )
        raw = self.score(case, prediction)
        score = min(1.0, max(0.0, float(raw)))
        return MetricScore(
            name=self.name,
            score=score,
            passed=score >= self.threshold,
            threshold=self.threshold,
            reason=self.reason(score),
        )
