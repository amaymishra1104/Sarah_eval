"""Manual rubric scoring and transparent case-level aggregation."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Any

from pydantic import ValidationError

from src.metrics import calculate_metrics
from src.models import EvaluationCase


def score_label(score: int) -> str:
    return {0: "Not demonstrated", 1: "Partially demonstrated", 2: "Demonstrated"}.get(
        score, "Unknown"
    )


def validate_cases(
    cases: Sequence[dict[str, Any] | EvaluationCase],
) -> list[EvaluationCase]:
    """Validate uploaded or built-in cases, preserving useful Pydantic errors."""
    validated: list[EvaluationCase] = []
    errors: list[str] = []
    for index, case in enumerate(cases):
        try:
            validated.append(
                case if isinstance(case, EvaluationCase) else EvaluationCase.model_validate(case)
            )
        except ValidationError as exc:
            errors.append(f"Case {index + 1}: {exc}")
    if errors:
        raise ValueError("Invalid evaluation dataset:\n" + "\n".join(errors))
    if not validated:
        raise ValueError("Evaluation dataset must contain at least one test case.")
    seen: set[str] = set()
    duplicates: set[str] = set()
    for case in validated:
        if case.test_id in seen:
            duplicates.add(case.test_id)
        seen.add(case.test_id)
    if duplicates:
        duplicate_ids = ", ".join(sorted(duplicates))
        raise ValueError(f"Duplicate test ID(s): {duplicate_ids}")
    return validated


def evaluate_cases(cases: Sequence[dict[str, Any] | EvaluationCase]) -> dict[str, Any]:
    """Aggregate validated 0–2 rubric scores and reference-grounded metrics."""
    validated = validate_cases(cases)
    by_category: dict[str, list[int]] = defaultdict(list)
    for case in validated:
        by_category[case.category].append(case.score)

    dimensions: dict[str, dict[str, float | int]] = {}
    for category, scores in sorted(by_category.items()):
        dimensions[category] = {
            "cases": len(scores),
            "mean_score": round(sum(scores) / len(scores), 2),
            "met_rate": round(sum(score == 2 for score in scores) / len(scores), 2),
            "missed_rate": round(sum(score == 0 for score in scores) / len(scores), 2),
        }

    scores = [case.score for case in validated]
    return {
        "overall_percent": round(sum(scores) / (2 * len(scores)) * 100, 1),
        "average_score": round(sum(scores) / len(scores), 2),
        "dimensions": dimensions,
        "dimension_count": len(dimensions),
        "case_count": len(validated),
        "metrics": {
            name: result.to_dict() for name, result in calculate_metrics(validated).items()
        },
    }
