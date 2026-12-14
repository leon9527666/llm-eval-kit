"""Concurrent evaluation runner with bounded parallelism and retries."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Sequence

from .metrics.base import BaseMetric
from .models import EvalReport, EvalResult, MetricScore, Prediction, TestCase
from .providers import BaseProvider


class EvalRunner:
    """Run a set of metrics over a dataset using a provider or precomputed predictions.

    Args:
        metrics: metric instances to apply to every sample.
        provider: model adapter; used when ``predictions`` is not supplied.
        workers: max parallel prediction calls (I/O bound, threads are fine).
        retries: number of retries when a provider returns an error.
    """

    def __init__(
        self,
        metrics: Sequence[BaseMetric],
        provider: BaseProvider | None = None,
        workers: int = 4,
        retries: int = 0,
    ) -> None:
        if not metrics:
            raise ValueError("At least one metric is required")
        if workers < 1:
            raise ValueError("workers must be >= 1")
        if retries < 0:
            raise ValueError("retries must be >= 0")
        self.metrics = list(metrics)
        self.provider = provider
        self.workers = workers
        self.retries = retries

    def _get_prediction(
        self, case: TestCase, predictions: Dict[str, Prediction] | None
    ) -> Prediction:
        if predictions is not None:
            pred = predictions.get(case.id)
            if pred is None:
                return Prediction(case_id=case.id, answer="", error="missing prediction")
            return pred

        if self.provider is None:
            raise ValueError("Provide either a provider or precomputed predictions")

        last: Prediction | None = None
        for attempt in range(self.retries + 1):
            last = self.provider.predict(case)
            if not last.error:
                return last
            if attempt < self.retries:
                time.sleep(0.05 * (attempt + 1))
        return last or Prediction(case_id=case.id, error="unknown provider failure")

    def _evaluate_one(
        self, case: TestCase, predictions: Dict[str, Prediction] | None
    ) -> EvalResult:
        try:
            prediction = self._get_prediction(case, predictions)
        except Exception as exc:  # provider bugs must not abort the whole run
            prediction = Prediction(
                case_id=case.id, error=f"{type(exc).__name__}: {exc}"
            )
        scores: List[MetricScore] = []
        for metric in self.metrics:
            try:
                scores.append(metric.evaluate(case, prediction))
            except Exception as exc:
                scores.append(
                    MetricScore(
                        name=metric.name,
                        score=0.0,
                        passed=False,
                        threshold=metric.threshold,
                        reason=f"metric error: {type(exc).__name__}: {exc}",
                    )
                )
        return EvalResult(case=case, prediction=prediction, scores=scores)

    def run(
        self,
        cases: Sequence[TestCase],
        predictions: Dict[str, Prediction] | None = None,
        meta: Dict | None = None,
    ) -> EvalReport:
        """Evaluate all cases and return an aggregated report."""
        if not cases:
            raise ValueError("No test cases to evaluate")

        results: List[EvalResult] = []
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            futures = {
                pool.submit(self._evaluate_one, case, predictions): case for case in cases
            }
            for future in as_completed(futures):
                results.append(future.result())

        results.sort(key=lambda r: r.case.id)
        return EvalReport(
            results=results,
            meta={
                "metrics": [m.name for m in self.metrics],
                "workers": self.workers,
                "retries": self.retries,
                "mode": "replay" if predictions is not None else "live",
                **(meta or {}),
            },
        )
