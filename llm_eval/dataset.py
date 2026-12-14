"""JSONL dataset and prediction loaders with strict validation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List

from .models import Prediction, TestCase


def _read_jsonl(path: str | Path) -> Iterable[Dict]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Dataset not found: {p}")
    with p.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{p}:{lineno}: invalid JSON: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"{p}:{lineno}: expected a JSON object")
            yield obj


def load_dataset(path: str | Path) -> List[TestCase]:
    """Load test cases from a JSONL file.

    Required field: id, question. Optional: reference, contexts, tags, metadata.
    """
    cases: List[TestCase] = []
    seen = set()
    for idx, obj in enumerate(_read_jsonl(path), 1):
        case = TestCase(
            id=str(obj.get("id", f"case-{idx}")),
            question=str(obj.get("question", "")),
            reference=str(obj.get("reference", "") or ""),
            contexts=list(obj.get("contexts") or []),
            tags=list(obj.get("tags") or []),
            metadata=dict(obj.get("metadata") or {}),
        )
        if case.id in seen:
            raise ValueError(f"Duplicate case id: {case.id}")
        seen.add(case.id)
        cases.append(case)
    if not cases:
        raise ValueError(f"No test cases found in {path}")
    return cases


def load_predictions(path: str | Path) -> Dict[str, Prediction]:
    """Load predictions from JSONL, keyed by case_id."""
    preds: Dict[str, Prediction] = {}
    for obj in _read_jsonl(path):
        case_id = str(obj.get("case_id", ""))
        if not case_id:
            raise ValueError("Prediction missing required field: case_id")
        if case_id in preds:
            raise ValueError(f"Duplicate prediction for case_id: {case_id}")
        preds[case_id] = Prediction(
            case_id=case_id,
            answer=str(obj.get("answer", "") or ""),
            contexts=list(obj.get("contexts") or []),
            latency_ms=float(obj.get("latency_ms", 0.0) or 0.0),
            error=obj.get("error"),
        )
    return preds
