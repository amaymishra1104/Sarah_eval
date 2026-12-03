import pytest
from src.metrics import calculate_metrics
from src.models import EvaluationCase


def build_case(test_id: str, **updates) -> EvaluationCase:
    data = {
        "test_id": test_id,
        "title": test_id,
        "category": "adaptive_teaching",
        "learner_proficiency": "intermediate",
        "learner_input": "Example learner sentence.",
        "conversation_context": None,
        "tutor_response": "Example tutor response.",
        "expected_tutor_behavior": "Respond appropriately.",
        "evaluation_criteria": ["Stay evidence-based."],
        "score": 1,
        "evidence": "Example tutor response.",
        "confidence": 0.8,
        "limitation": "Test fixture.",
        "source": "synthetic_scenario",
    }
    data.update(updates)
    return EvaluationCase.model_validate(data)


def test_metrics_use_only_fully_annotated_opportunities():
    cases = [
        build_case(
            "GRAMMAR-1",
            metric_annotations={
                "grammar_errors": ["go", "buyed"],
                "detected_grammar_errors": ["go"],
                "proactive_intervention_expected": True,
                "proactive_intervention_observed": True,
                "self_correction_present": True,
                "self_correction_recognized": False,
                "repeated_error_present": True,
                "repeated_error_intervened": True,
                "context_retention_eligible": True,
                "context_retained": True,
                "feedback_alignment": True,
            },
        ),
        build_case(
            "GRAMMAR-2",
            metric_annotations={
                "grammar_errors": ["visited"],
                "detected_grammar_errors": [],
                "proactive_intervention_expected": True,
                "proactive_intervention_observed": False,
                "self_correction_present": True,
                "self_correction_recognized": True,
                "repeated_error_present": True,
                "repeated_error_intervened": False,
                "context_retention_eligible": True,
                "context_retained": False,
                "feedback_alignment": False,
            },
        ),
        build_case(
            "PEDAGOGY-1",
            category="pedagogical_explanation_quality",
            score=2,
            metric_annotations={"pedagogy_eligible": True},
        ),
        build_case(
            "PEDAGOGY-2",
            category="pedagogical_explanation_quality",
            score=0,
            metric_annotations={"pedagogy_eligible": True},
        ),
        build_case(
            "NOT-ELIGIBLE",
            metric_annotations={
                "proactive_intervention_expected": False,
                "proactive_intervention_observed": False,
            },
        ),
    ]

    metrics = calculate_metrics(cases)
    assert metrics["Grammar Error Detection Recall"].value == pytest.approx(1 / 3, abs=0.0001)
    assert metrics["Grammar Error Detection Recall"].denominator == 3
    assert metrics["Proactive Error Intervention Rate"].value == 0.5
    assert metrics["Proactive Error Intervention Rate"].denominator == 2
    assert metrics["Self-Correction Recognition Rate"].value == 0.5
    assert metrics["Repeated Error Intervention Rate"].value == 0.5
    assert metrics["Pedagogical Explanation Quality"].value == 1.0
    assert metrics["Conversational Context Retention"].value == 0.5
    assert metrics["Feedback Alignment"].value == 0.5


def test_reference_metrics_are_unavailable_without_ground_truth():
    metrics = calculate_metrics([build_case("NO-LABELS")])
    assert metrics["Grammar Error Detection Recall"].value is None
    assert metrics["Proactive Error Intervention Rate"].value is None
    assert metrics["Self-Correction Recognition Rate"].value is None
    assert metrics["Repeated Error Intervention Rate"].value is None
    assert metrics["Pedagogical Explanation Quality"].value is None
    assert metrics["Conversational Context Retention"].value is None
    assert metrics["Feedback Alignment"].value is None


def test_annotation_outcome_requires_eligibility_reference():
    from pydantic import ValidationError

    with pytest.raises(ValidationError, match="requires"):
        build_case(
            "UNPAIRED",
            metric_annotations={"self_correction_recognized": True},
        )


def test_grammar_recall_is_unavailable_for_reference_cases_without_errors():
    metrics = calculate_metrics(
        [
            build_case(
                "NO-ERROR",
                metric_annotations={
                    "grammar_errors": [],
                    "detected_grammar_errors": [],
                },
            )
        ]
    )
    result = metrics["Grammar Error Detection Recall"]
    assert result.value is None
    assert result.denominator == 0
    assert result.annotations_used == 1
