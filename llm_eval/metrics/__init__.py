"""Metric registry and built-in metrics."""

from .base import BaseMetric
from .exact import ExactMatch, ContainsAll, RegexMatch
from .similarity import TokenF1, CharNGramJaccard
from .rag import Faithfulness, AnswerRelevancy
from .latency import LatencyMetric

REGISTRY = {
    "exact_match": ExactMatch,
    "contains_all": ContainsAll,
    "regex": RegexMatch,
    "token_f1": TokenF1,
    "char_ngram_jaccard": CharNGramJaccard,
    "faithfulness": Faithfulness,
    "answer_relevancy": AnswerRelevancy,
    "latency": LatencyMetric,
}

__all__ = [
    "BaseMetric",
    "REGISTRY",
    "ExactMatch",
    "ContainsAll",
    "RegexMatch",
    "TokenF1",
    "CharNGramJaccard",
    "Faithfulness",
    "AnswerRelevancy",
    "LatencyMetric",
]
