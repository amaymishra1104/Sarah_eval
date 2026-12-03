import json
from pathlib import Path

import pytest

from src.datasets import export_results, load_dataset, parse_dataset
from src.judge import (
    BehaviourDimension,
    JudgeConfig,
    JudgeConfigurationError,
    JudgeDimensionScore,
    JudgeRequestError,
    JudgeResult,
    build_judge_prompt,
    parse_judge_output,
)
from src.models import AssessmentStatus, EvaluationCase, FailureCategory

PROJECT_ROOT = Path(__file__).parents[1]


def valid_case(**updates) -> EvaluationCase:
    data = {
        "test_id": "JUDGE-01",
        "title": "Judge evidence check",
        "category": "proactive_error_intervention",
        "learner_proficiency": "beginner",
        "learner_input": "Yesterday I walk to school.",
        "conversation_context": None,
        "tutor_response": "A small correction: 'Yesterday I walked to school.'",
        "expected_tutor_behavior": "Correct the requested tense error.",
        "evaluation_criteria": ["Use the supplied text only."],
        "score": 2,
        "evidence": "Yesterday I walked to school.",
        "confidence": 0.9,
        "limitation": "Synthetic test fixture.",
        "source": "synthetic_scenario",
    }
    data.update(updates)
    return EvaluationCase.model_validate(data)


def valid_judge_result(case: EvaluationCase) -> JudgeResult:
    return JudgeResult(
        test_id=case.test_id,
        dimension_scores=[
            JudgeDimensionScore(
                dimension=dimension,
                score=(
                    0
                    if dimension
                    == BehaviourDimension.SPEECH_RECOGNITION_RELIABILITY
                    or (
                        dimension
                        == BehaviourDimension.CONVERSATIONAL_CONTEXT_RETENTION
                        and not case.conversation_context
                    )
                    else 1
                ),
                assessment_status=(
                    AssessmentStatus.INSUFFICIENT_CONTEXT
                    if dimension
                    in {
                        BehaviourDimension.SPEECH_RECOGNITION_RELIABILITY,
                    }
                    or (
                        dimension
                        == BehaviourDimension.CONVERSATIONAL_CONTEXT_RETENTION
                        and not case.conversation_context
                    )
                    else AssessmentStatus.ASSESSED
                ),
                failure_category=FailureCategory.NONE,
                evidence=["Yesterday"],
                rationale="The supplied text is limited.",
                confidence=0.5,
                limitation="Only one turn is available.",
            )
            for dimension in BehaviourDimension
        ],
        context_limitations=["No prior conversation was supplied."],
    )


def test_loads_actual_and_synthetic_datasets_with_separate_sources():
    actual = load_dataset(PROJECT_ROOT / "data" / "benchmark.json")
    synthetic = load_dataset(PROJECT_ROOT / "data" / "synthetic_benchmark.json")
    assert len(actual) == 9
    assert len(synthetic) >= 20
    assert {case.source for case in actual} == {"exploratory_sarah_observation"}
    assert {case.source for case in synthetic} == {"synthetic_scenario"}
    assert all(case.scenario and case.scoring_rubric.score_0 for case in synthetic)
    assert any("Yesterday I go" in case.learner_input for case in actual)
    calibration_case = next(case for case in synthetic if case.test_id == "SYN-23")
    assert calibration_case.category == "feedback_alignment"
    assert calibration_case.scenario is not None
    assert calibration_case.scoring_rubric.score_0


def test_parse_dataset_accepts_array_and_cases_object():
    payload = valid_case().model_dump(mode="json")
    assert parse_dataset(json.dumps([payload]))[0].test_id == "JUDGE-01"
    assert parse_dataset({"cases": [payload]})[0].test_id == "JUDGE-01"


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ("{bad json", "not valid JSON"),
        ("{}", "JSON array"),
        ('[{"test_id": "missing"}]', "validation failed"),
        ("[null]", "Each item"),
        ("[]", "at least one"),
    ],
)
def test_parse_dataset_reports_malformed_or_incomplete_input(payload, message):
    with pytest.raises(ValueError, match=message):
        parse_dataset(payload)


def test_parse_dataset_rejects_duplicate_test_ids():
    payload = valid_case().model_dump(mode="json")
    duplicate = {**payload, "title": "Different title"}
    with pytest.raises(ValueError, match="Duplicate test ID.*JUDGE-01"):
        parse_dataset([payload, duplicate])


def test_export_contains_evidence_score_and_source():
    results = export_results([valid_case()])
    assert results.loc[0, "test_id"] == "JUDGE-01"
    assert results.loc[0, "score_label"] == "Demonstrated"
    assert results.loc[0, "source"] == "synthetic_scenario"


def test_judge_result_requires_each_dimension_once():
    case = valid_case()
    result = valid_judge_result(case)
    assert len(result.dimension_scores) == len(BehaviourDimension)
    duplicate = result.model_dump(mode="python")
    duplicate["dimension_scores"][-1] = duplicate["dimension_scores"][0]
    with pytest.raises(ValueError, match="exactly once"):
        JudgeResult.model_validate(duplicate)


def test_judge_output_accepts_only_exact_case_evidence():
    case = valid_case()
    valid_content = valid_judge_result(case).model_dump_json()
    assert parse_judge_output(valid_content, case).test_id == case.test_id

    invented = valid_judge_result(case).model_dump(mode="python")
    invented["dimension_scores"][0]["evidence"] = ["The learner was frustrated."]
    with pytest.raises(JudgeRequestError, match="not an exact excerpt"):
        parse_judge_output(json.dumps(invented), case)


def test_judge_output_rejects_bad_json_and_wrong_case_id():
    case = valid_case()
    with pytest.raises(JudgeRequestError, match="invalid structured JSON"):
        parse_judge_output("not-json", case)
    wrong_case = valid_judge_result(case).model_dump(mode="python")
    wrong_case["test_id"] = "OTHER"
    with pytest.raises(JudgeRequestError, match="expected"):
        parse_judge_output(json.dumps(wrong_case), case)


def test_judge_must_report_missing_context_as_a_limitation():
    case = valid_case()
    result = valid_judge_result(case).model_dump(mode="python")
    result["context_limitations"] = []
    with pytest.raises(JudgeRequestError, match="missing conversation context"):
        parse_judge_output(json.dumps(result), case)


def test_judge_must_mark_context_and_speech_dimensions_unassessable_when_unavailable():
    case = valid_case()
    result = valid_judge_result(case).model_dump(mode="python")
    context_score = next(
        score
        for score in result["dimension_scores"]
        if score["dimension"] == BehaviourDimension.CONVERSATIONAL_CONTEXT_RETENTION
    )
    context_score["assessment_status"] = AssessmentStatus.ASSESSED
    context_score["score"] = 1
    with pytest.raises(JudgeRequestError, match="Context retention must be marked"):
        parse_judge_output(json.dumps(result), case)

    result = valid_judge_result(case).model_dump(mode="python")
    speech_score = next(
        score
        for score in result["dimension_scores"]
        if score["dimension"] == BehaviourDimension.SPEECH_RECOGNITION_RELIABILITY
    )
    speech_score["assessment_status"] = AssessmentStatus.ASSESSED
    speech_score["score"] = 1
    with pytest.raises(JudgeRequestError, match="without audio evidence"):
        parse_judge_output(json.dumps(result), case)


def test_judge_prompt_states_rubric_and_includes_case_text():
    prompt = build_judge_prompt(
        valid_case(
            evidence="human-only reference evidence",
            metric_annotations={"feedback_alignment": True},
        )
    )
    assert "score_0" in prompt
    assert "Never infer unseen audio or context" in prompt
    assert "Yesterday I walk to school." in prompt
    assert "human-only reference evidence" not in prompt
    assert "metric_annotations" not in prompt
    assert "assessment_status" in prompt
    assert "failure_category" in prompt


def test_judge_requires_environment_key(monkeypatch):
    monkeypatch.delenv("SARAH_EVAL_API_KEY", raising=False)
    with pytest.raises(JudgeConfigurationError, match="SARAH_EVAL_API_KEY"):
        JudgeConfig.from_env()
