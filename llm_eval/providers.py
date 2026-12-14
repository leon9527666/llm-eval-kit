"""Model provider adapters.

The default EchoProvider needs no network and makes the demo runnable offline.
HttpProvider targets any OpenAI-compatible /chat/completions endpoint and uses
only the standard library, so the toolkit stays dependency-free.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from typing import Any, Dict, List

from .models import Prediction, TestCase


class BaseProvider(ABC):
    """Interface for anything that can answer a question."""

    @abstractmethod
    def predict(self, case: TestCase) -> Prediction:
        """Return a prediction for the given case."""


class EchoProvider(BaseProvider):
    """Deterministic offline provider for demos and tests."""

    def __init__(self, offset_ms: float = 12.0) -> None:
        self.offset_ms = offset_ms

    def predict(self, case: TestCase) -> Prediction:
        start = time.perf_counter()
        answer = case.reference or f"echo: {case.question}"
        latency = (time.perf_counter() - start) * 1000 + self.offset_ms
        return Prediction(
            case_id=case.id,
            answer=answer,
            contexts=list(case.contexts),
            latency_ms=latency,
        )


class StaticProvider(BaseProvider):
    """Returns answers from a precomputed mapping (offline replay)."""

    def __init__(self, answers: Dict[str, str], offset_ms: float = 8.0) -> None:
        self.answers = answers
        self.offset_ms = offset_ms

    def predict(self, case: TestCase) -> Prediction:
        return Prediction(
            case_id=case.id,
            answer=self.answers.get(case.id, ""),
            contexts=list(case.contexts),
            latency_ms=self.offset_ms,
        )


class HttpProvider(BaseProvider):
    """OpenAI-compatible chat completions client using urllib only."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout: float = 30.0,
        system_prompt: str = "You are a helpful assistant. Answer concisely.",
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.system_prompt = system_prompt

    def _build_url(self) -> str:
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        return f"{self.base_url}/chat/completions"

    def predict(self, case: TestCase) -> Prediction:
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": case.question},
            ],
            "temperature": 0,
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(
            self._build_url(),
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        start = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            answer = body["choices"][0]["message"]["content"]
            return Prediction(
                case_id=case.id,
                answer=str(answer),
                contexts=list(case.contexts),
                latency_ms=(time.perf_counter() - start) * 1000,
            )
        except (urllib.error.URLError, KeyError, IndexError, json.JSONDecodeError) as exc:
            return Prediction(
                case_id=case.id,
                answer="",
                contexts=list(case.contexts),
                latency_ms=(time.perf_counter() - start) * 1000,
                error=f"{type(exc).__name__}: {exc}",
            )
