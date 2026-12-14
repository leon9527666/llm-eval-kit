"""Similarity metrics that do not require embedding models."""

from __future__ import annotations

from collections import Counter

from ..models import Prediction, TestCase
from .base import BaseMetric, normalize, tokenize


class TokenF1(BaseMetric):
    """Token-level precision/recall F1 (bag of words, CJK aware)."""

    name = "token_f1"

    def score(self, case: TestCase, prediction: Prediction) -> float:
        ref_tokens = tokenize(case.reference)
        pred_tokens = tokenize(prediction.answer)
        if not ref_tokens or not pred_tokens:
            return 0.0
        common = Counter(ref_tokens) & Counter(pred_tokens)
        overlap = sum(common.values())
        if overlap == 0:
            return 0.0
        precision = overlap / len(pred_tokens)
        recall = overlap / len(ref_tokens)
        return 2 * precision * recall / (precision + recall)


class CharNGramJaccard(BaseMetric):
    """Character n-gram Jaccard similarity - robust to minor paraphrasing."""

    name = "char_ngram_jaccard"

    def __init__(self, threshold: float = 0.0, n: int = 2) -> None:
        super().__init__(threshold)
        if n < 1:
            raise ValueError("n must be >= 1")
        self.n = n

    def _ngrams(self, text: str) -> set[str]:
        s = normalize(text).replace(" ", "")
        if len(s) < self.n:
            return {s} if s else set()
        return {s[i : i + self.n] for i in range(len(s) - self.n + 1)}

    def score(self, case: TestCase, prediction: Prediction) -> float:
        ref = self._ngrams(case.reference)
        pred = self._ngrams(prediction.answer)
        if not ref or not pred:
            return 0.0
        return len(ref & pred) / len(ref | pred)
