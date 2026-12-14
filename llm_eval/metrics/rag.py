"""RAG-specific metrics.

Faithfulness and answer relevancy are implemented with lexical heuristics on
purpose: they are deterministic, offline, and reproducible in CI. In production
you can swap them for model-based judges by implementing the same base class.
"""

from __future__ import annotations

from .base import BaseMetric, normalize, tokenize

_STOPWORDS = {
    "的", "了", "和", "是", "在", "有", "也", "就", "都", "而", "及", "与",
    "the", "a", "an", "is", "are", "of", "to", "in", "and", "for", "that",
}


def _content_tokens(text: str) -> set[str]:
    return {t for t in tokenize(text) if t not in _STOPWORDS}


class Faithfulness(BaseMetric):
    """Fraction of answer content tokens supported by the retrieved contexts.

    Higher means the answer is more grounded in the provided evidence - a proxy
    for hallucination detection without calling an LLM judge.
    """

    name = "faithfulness"

    def score(self, case: TestCase, prediction: Prediction) -> float:
        answer_tokens = _content_tokens(prediction.answer)
        if not answer_tokens:
            return 0.0

        contexts = prediction.contexts or case.contexts
        evidence = _content_tokens(" ".join(contexts))
        if not evidence:
            return 0.0

        supported = sum(1 for t in answer_tokens if t in evidence)
        return supported / len(answer_tokens)


class AnswerRelevancy(BaseMetric):
    """Token overlap between question and answer, ignoring stopwords."""

    name = "answer_relevancy"

    def score(self, case: TestCase, prediction: Prediction) -> float:
        question_tokens = _content_tokens(case.question)
        answer_tokens = _content_tokens(prediction.answer)
        if not question_tokens or not answer_tokens:
            return 0.0
        overlap = question_tokens & answer_tokens
        return len(overlap) / len(question_tokens)
