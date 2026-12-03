"""Dataset loading, validation, and export helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import ValidationError

from src.evaluator import validate_cases
from src.models import EvaluationCase


def parse_dataset(payload: str | bytes | list[Any] | dict[str, Any]) -> list[EvaluationCase]:
    """Parse either a JSON array or a {"cases": [...]} JSON object."""
    try:
        decoded = json.loads(payload) if isinstance(payload, (str, bytes)) else payload
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(f"Dataset is not valid JSON: {exc}") from exc

    if isinstance(decoded, dict):
        decoded = decoded.get("cases")
    if not isinstance(decoded, list):
        raise ValueError("Dataset must be a JSON array or an object containing a 'cases' array.")
    if not decoded:
        raise ValueError("Dataset must contain at least one test case.")
    if any(not isinstance(case, dict) for case in decoded):
        raise ValueError("Each item in the dataset must be a JSON object.")

    try:
        return validate_cases(decoded)
    except (ValueError, ValidationError) as exc:
        raise ValueError(f"Dataset validation failed: {exc}") from exc


def load_dataset(path: Path) -> list[EvaluationCase]:
    try:
        return parse_dataset(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError(f"Could not read dataset at {path}: {exc}") from exc


def export_results(cases: list[EvaluationCase]) -> pd.DataFrame:
    """Create one row per case for CSV or JSON download."""
    return pd.DataFrame(
        [
            {
                "test_id": case.test_id,
                "title": case.title,
                "scenario": case.scenario,
                "category": case.category,
                "learner_proficiency": case.learner_proficiency,
                "learner_input": case.learner_input,
                "conversation_context": case.conversation_context,
                "tutor_response": case.tutor_response,
                "expected_tutor_behavior": case.expected_tutor_behavior,
                "score": case.score,
                "score_label": (
                    "Not demonstrated"
                    if case.score == 0
                    else "Partially demonstrated"
                    if case.score == 1
                    else "Demonstrated"
                ),
                "evidence": case.evidence,
                "confidence": case.confidence,
                "limitation": case.limitation,
                "source": case.source,
                "scoring_rubric": case.scoring_rubric.model_dump(mode="json"),
                "metric_annotations": case.metric_annotations.model_dump(mode="json"),
            }
            for case in cases
        ]
    )
