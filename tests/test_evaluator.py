import pytest

from src.evaluator import evaluate_cases, score_label, validate_cases
from src.models import EvaluationCase


def case(**updates):
    data = {
        "test_id": "TEST-01",
        "title": "Test case",
        "category": "adaptive_teaching",
        "learner_proficiency": "beginner",
        "learner_input": "Please help me practise.",
        "conversation_context": None,
        "tutor_response": "Let's try one short sentence.",
        "expected_tutor_behavior": "Offer a beginner-friendly task.",
        "evaluation_criteria": ["Task is short and clear."],
        "score": 2,
        "evidence": "Let's try one short sentence.",
        "confidence": 0.9,
        "limitation": "Synthetic test fixture.",
        "source": "synthetic_scenario",
    }
    data.update(updates)
    return data


def test_score_label():
    assert score_label(0) == "Not demonstrated"
    assert score_label(1) == "Partially demonstrated"
    assert score_label(2) == "Demonstrated"
    assert score_label(3) == "Unknown"


def test_aggregate_scores_by_category():
    result = evaluate_cases(
        [
            case(test_id="A", score=0),
            case(test_id="B", score=2),
            case(test_id="C", category="context_retention", score=1),
        ]
    )
    assert result["case_count"] == 3
    assert result["dimension_count"] == 2
    assert result["overall_percent"] == 50.0
    assert result["average_score"] == 1.0
    assert result["dimensions"]["adaptive_teaching"]["mean_score"] == 1.0
    assert result["dimensions"]["adaptive_teaching"]["met_rate"] == 0.5


def test_legacy_fields_are_accepted_without_losing_meaning():
    legacy = case(
        id="LEGACY-01",
        dimension="proactive_error_intervention",
        observed_response="I will save that correction for the review.",
        expected_behaviour="Follow the agreed correction policy.",
    )
    legacy.pop("test_id")
    legacy.pop("category")
    legacy.pop("tutor_response")
    legacy.pop("expected_tutor_behavior")
    parsed = EvaluationCase.model_validate(legacy)
    assert parsed.test_id == "LEGACY-01"
    assert parsed.category == "proactive_error_intervention"
    assert parsed.tutor_response == "I will save that correction for the review."
    assert parsed.expected_tutor_behavior == "Follow the agreed correction policy."


@pytest.mark.parametrize("score", [-1, 3, "2"])
def test_rejects_scores_outside_strict_zero_to_two_range(score):
    with pytest.raises(ValueError, match="Invalid evaluation dataset"):
        validate_cases([case(score=score)])


def test_missing_required_case_fields_are_reported():
    with pytest.raises(ValueError, match="tutor_response"):
        validate_cases([{"test_id": "INCOMPLETE", "score": 1}])


def test_empty_dataset_is_rejected():
    with pytest.raises(ValueError, match="at least one"):
        validate_cases([])
