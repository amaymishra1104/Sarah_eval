"""Ground-truth-aware behavioural metrics."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from src.models import EvaluationCase


@dataclass(frozen=True)
class MetricResult:
    name: str
    value: float | None
    unit: str
    numerator: int | None
    denominator: int
    annotations_used: int
    ground_truth_required: str

    @property
    def available(self) -> bool:
        return self.value is not None

    def to_dict(self) -> dict[str, object]:
        result = asdict(self)
        result["available"] = self.available
        return result


def _rate(
    name: str,
    numerator: int,
    denominator: int,
    ground_truth_required: str,
) -> MetricResult:
    return MetricResult(
        name=name,
        value=round(numerator / denominator, 4) if denominator else None,
        unit="rate",
        numerator=numerator if denominator else None,
        denominator=denominator,
        annotations_used=denominator,
        ground_truth_required=ground_truth_required,
    )


def _eligible_outcome_rate(
    cases: list[EvaluationCase],
    *,
    name: str,
    expected_field: str,
    observed_field: str,
    ground_truth_required: str,
) -> MetricResult:
    annotations = [case.metric_annotations for case in cases]
    observations = [
        annotation
        for annotation in annotations
        if getattr(annotation, expected_field) is True
        and getattr(annotation, observed_field) is not None
    ]
    successes = sum(getattr(item, observed_field) is True for item in observations)
    return _rate(name, successes, len(observations), ground_truth_required)


def calculate_metrics(cases: list[EvaluationCase]) -> dict[str, MetricResult]:
    """Calculate only metrics whose human-reference annotations are available."""
    annotated_errors = [
        case.metric_annotations
        for case in cases
        if case.metric_annotations.grammar_errors is not None
        and case.metric_annotations.detected_grammar_errors is not None
    ]
    error_total = sum(len(item.grammar_errors or []) for item in annotated_errors)
    correctly_detected = sum(
        len(
            {error.casefold().strip() for error in item.grammar_errors or []}
            & {
                error.casefold().strip()
                for error in item.detected_grammar_errors or []
            }
        )
        for item in annotated_errors
    )
    grammar_recall = _rate(
        "Grammar Error Detection Recall",
        correctly_detected,
        error_total,
        "Human reference error spans and manually verified tutor-detected spans.",
    )
    if not annotated_errors or error_total == 0:
        grammar_recall = MetricResult(
            name=grammar_recall.name,
            value=None,
            unit="rate",
            numerator=None,
            denominator=0,
            annotations_used=len(annotated_errors),
            ground_truth_required=grammar_recall.ground_truth_required,
        )

    pedagogy_cases = [
        case
        for case in cases
        if case.category == "pedagogical_explanation_quality"
        and case.metric_annotations.pedagogy_eligible is True
    ]
    pedagogy = MetricResult(
        name="Pedagogical Explanation Quality",
        value=(
            round(sum(case.score for case in pedagogy_cases) / len(pedagogy_cases), 2)
            if pedagogy_cases
            else None
        ),
        unit="mean_score_0_to_2",
        numerator=None,
        denominator=len(pedagogy_cases),
        annotations_used=len(pedagogy_cases),
        ground_truth_required=(
            "Human-labelled pedagogical eligibility and a manually assigned 0–2 rubric score."
        ),
    )

    context_cases = [
        case.metric_annotations
        for case in cases
        if case.metric_annotations.context_retention_eligible is True
        and case.metric_annotations.context_retained is not None
    ]
    context_rate = _rate(
        "Conversational Context Retention",
        sum(item.context_retained is True for item in context_cases),
        len(context_cases),
        "Human labels for context-retention eligibility and observed retention.",
    )

    feedback_cases = [
        case.metric_annotations.feedback_alignment
        for case in cases
        if case.metric_annotations.feedback_alignment is not None
    ]
    feedback_rate = _rate(
        "Feedback Alignment",
        sum(value is True for value in feedback_cases),
        len(feedback_cases),
        "Human reference judgement of whether feedback matches the learner evidence.",
    )

    return {
        grammar_recall.name: grammar_recall,
        "Proactive Error Intervention Rate": _eligible_outcome_rate(
            cases,
            name="Proactive Error Intervention Rate",
            expected_field="proactive_intervention_expected",
            observed_field="proactive_intervention_observed",
            ground_truth_required=(
                "Human labels identifying cases where proactive intervention is expected "
                "and whether it occurred."
            ),
        ),
        "Self-Correction Recognition Rate": _eligible_outcome_rate(
            cases,
            name="Self-Correction Recognition Rate",
            expected_field="self_correction_present",
            observed_field="self_correction_recognized",
            ground_truth_required=(
                "Human labels identifying a learner self-correction and whether the tutor "
                "recognized it."
            ),
        ),
        "Repeated Error Intervention Rate": _eligible_outcome_rate(
            cases,
            name="Repeated Error Intervention Rate",
            expected_field="repeated_error_present",
            observed_field="repeated_error_intervened",
            ground_truth_required=(
                "Human labels identifying a repeated error opportunity and whether the "
                "tutor intervened."
            ),
        ),
        pedagogy.name: pedagogy,
        context_rate.name: context_rate,
        feedback_rate.name: feedback_rate,
    }


def serialize_metrics(cases: list[EvaluationCase]) -> dict[str, dict[str, object]]:
    return {name: result.to_dict() for name, result in calculate_metrics(cases).items()}
