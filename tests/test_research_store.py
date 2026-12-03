from datetime import timezone

import pytest

from src.judge import BehaviourDimension, JudgeDimensionScore, JudgeResult
from src.models import AssessmentStatus, EvaluationCase, FailureCategory
from src.research_models import AnnotationDraft
from src.research_store import ResearchStore


def build_case(**updates) -> EvaluationCase:
    data = {
        "test_id": "RESEARCH-01",
        "title": "A controlled test",
        "scenario": "The learner makes a past-tense error.",
        "category": "grammar_error_detection",
        "learner_proficiency": "beginner",
        "learner_input": "Yesterday I walk to school.",
        "conversation_context": "The learner asked for brief corrections.",
        "tutor_response": "You could say: Yesterday I walked to school.",
        "expected_tutor_behavior": "Correct the past-tense error accurately.",
        "evaluation_criteria": ["Correction is accurate."],
        "score": 1,
        "evidence": "You could say: Yesterday I walked to school.",
        "confidence": 0.8,
        "limitation": "Controlled test fixture.",
        "source": "synthetic_scenario",
    }
    data.update(updates)
    return EvaluationCase.model_validate(data)


def draft(case, *, evaluator_id="rater-a", run_id=None, score=1, **updates):
    data = {
        "evaluator_id": evaluator_id,
        "test_id": case.test_id,
        "source": case.source,
        "run_id": run_id,
        "dimension": BehaviourDimension.GRAMMAR_ERROR_DETECTION,
        "score": score,
        "assessment_status": AssessmentStatus.ASSESSED,
        "failure_category": FailureCategory.NONE,
        "evidence": "You could say: Yesterday I walked to school.",
        "comments": "",
    }
    data.update(updates)
    return AnnotationDraft.model_validate(data)


def judge_result(case):
    return JudgeResult(
        test_id=case.test_id,
        dimension_scores=[
            JudgeDimensionScore(
                dimension=dimension,
                score=2,
                assessment_status=AssessmentStatus.ASSESSED,
                failure_category=FailureCategory.NONE,
                evidence=["Yesterday I walked to school."],
                rationale="The tutor supplied an accurate correction.",
                confidence=0.8,
                limitation="Synthetic fixture.",
            )
            for dimension in BehaviourDimension
        ],
        context_limitations=[],
    )


def test_annotation_history_is_append_only_versioned_and_keeps_raters_separate(tmp_path):
    case = build_case()
    store = ResearchStore(tmp_path / "research.sqlite3")

    first = store.add_annotation(draft(case), case)
    second = store.add_annotation(
        draft(case, evaluator_id="rater-b", score=2), case
    )
    revised = store.add_annotation(
        draft(case, score=0, failure_category=FailureCategory.MISSED_OPPORTUNITY), case
    )

    history = store.list_annotations(test_id=case.test_id, source=case.source)
    assert [item.annotation_version for item in history if item.evaluator_id == "rater-a"] == [
        1,
        2,
    ]
    assert second.annotation_version == 1
    assert first.annotation_id != revised.annotation_id
    assert revised.annotated_at.tzinfo == timezone.utc


def test_identical_run_conditions_increment_repeat_index(tmp_path):
    case = build_case()
    store = ResearchStore(tmp_path / "research.sqlite3")
    conditions = {
        "model_name": "demo-model",
        "model_version": "v1",
        "prompt_version": "p1",
        "temperature": 0.2,
        "seed": None,
    }

    first = store.record_run(case, tutor_response="First response.", **conditions)
    second = store.record_run(case, tutor_response="Second response.", **conditions)
    changed = store.record_run(
        case,
        tutor_response="New prompt response.",
        **{**conditions, "prompt_version": "p2"},
    )
    seeded = store.record_run(
        case,
        tutor_response="Seeded response.",
        **{**conditions, "seed": 0},
    )

    assert (
        first.repeat_index,
        second.repeat_index,
        changed.repeat_index,
        seeded.repeat_index,
    ) == (1, 2, 1, 1)
    assert first.condition_id == second.condition_id
    assert changed.condition_id != first.condition_id
    assert seeded.seed == 0
    assert seeded.condition_id != first.condition_id
    assert second.case_with_response().tutor_response == "Second response."
    assert len(store.list_runs(test_id=case.test_id, source=case.source)) == 4


def test_annotations_and_judge_evaluations_can_be_tied_to_a_run(tmp_path):
    case = build_case()
    store = ResearchStore(tmp_path / "research.sqlite3")
    run = store.record_run(
        case,
        tutor_response="A response captured in run one.",
        model_name="demo-model",
        model_version="v1",
        prompt_version="p1",
        temperature=0.0,
        seed=17,
    )

    annotation = store.add_annotation(draft(case, run_id=run.run_id), case)
    evaluation = store.save_judge_evaluation(
        run.case_with_response(),
        judge_result(case),
        provider="test-provider",
        model="test-model",
        run_id=run.run_id,
    )

    assert annotation.run_id == run.run_id
    assert store.list_annotations(test_id=case.test_id, source=case.source) == [annotation]
    assert store.list_judge_evaluations(test_id=case.test_id, source=case.source) == [
        evaluation
    ]


def test_rejects_mismatched_cases_and_invalid_unscored_annotations(tmp_path):
    case = build_case()
    store = ResearchStore(tmp_path / "research.sqlite3")
    with pytest.raises(ValueError, match="must match"):
        store.add_annotation(draft(case, test_id="OTHER"), case)
    with pytest.raises(ValueError, match="placeholder"):
        draft(
            case,
            assessment_status=AssessmentStatus.INSUFFICIENT_CONTEXT,
            score=1,
            evidence="",
        )


def test_insufficient_context_can_be_recorded_without_claiming_evidence():
    case = build_case()
    annotation = draft(
        case,
        assessment_status=AssessmentStatus.INSUFFICIENT_CONTEXT,
        score=0,
        failure_category=FailureCategory.OTHER,
        evidence="",
    )
    assert annotation.assessment_status == AssessmentStatus.INSUFFICIENT_CONTEXT
    assert annotation.score == 0
