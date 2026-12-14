"""Exact / containment / regex metrics."""

from __future__ import annotations

import re

from ..models import Prediction, TestCase
from .base import BaseMetric, normalize


class ExactMatch(BaseMetric):
    name = "exact_match"

    def __init__(self, threshold: float = 1.0, ignore_case: bool = True) -> None:
        super().__init__(threshold)
        self.ignore_case = ignore_case

    def score(self, case: TestCase, prediction: Prediction) -> float:
        expected = normalize(case.reference) if self.ignore_case else case.reference.strip()
        actual = normalize(prediction.answer) if self.ignore_case else prediction.answer.strip()
        return 1.0 if expected and expected == actual else 0.0


class ContainsAll(BaseMetric):
    name = "contains_all"

    def __init__(self, threshold: float = 1.0) -> None:
        super().__init__(threshold)

    def score(self, case: TestCase, prediction: Prediction) -> float:
        keys = [normalize(k) for k in case.metadata.get("must_contain", [])]
        if not keys and case.reference:
            keys = [normalize(case.reference)]
        if not keys:
            return 0.0
        answer = normalize(prediction.answer)
        hits = sum(1 for k in keys if k and k in answer)
        return hits / len(keys)


class RegexMatch(BaseMetric):
    name = "regex"

    def __init__(self, threshold: float = 1.0, flags: int = re.IGNORECASE) -> None:
        super().__init__(threshold)
        self.flags = flags

    def score(self, case: TestCase, prediction: Prediction) -> float:
        pattern = case.metadata.get("regex")
        if not pattern:
            return 0.0
        try:
            return 1.0 if re.search(str(pattern), prediction.answer, self.flags) else 0.0
        except re.error:
            return 0.0
