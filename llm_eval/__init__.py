"""llm-eval-kit: a lightweight, dependency-free evaluation toolkit for LLM and RAG applications."""

from .models import EvalReport, EvalResult, MetricScore, Prediction, TestCase
from .runner import EvalRunner
from .dataset import load_dataset, load_predictions

__version__ = "0.1.0"
__all__ = [
    "TestCase",
    "Prediction",
    "MetricScore",
    "EvalResult",
    "EvalReport",
    "EvalRunner",
    "load_dataset",
    "load_predictions",
]
