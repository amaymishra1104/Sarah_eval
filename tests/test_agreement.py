from datetime import datetime, timezone

import pytest

from src.agreement import (
    comparison_confusion_matrix,
    compare_humans_to_judge,
    dimension_agreement,
    human_inter_rater_agreement,
    repeat_score_consistency,
    summarize_comparisons,
    weighted_cohen_kappa,
)
from src.judge import BehaviourDimension, JudgeDimensionScore, JudgeResult
from src.models import AssessmentStatus, EvaluationCase, FailureCategory
from src.research_models import (
    EvaluationRun,
    HumanAnnotation,
    JudgeEvaluationRecord,
)


def annotation(
    *,
    evaluator="rater-a",
    score=1,
    source="synthetic_scenario",
    test_id="CASE-1",
    run_id=None,
    dimension=BehaviourDimension.GRAMMAR_ERROR_DETECTION,
    version=1,
):
    return HumanAnnotation(
        evaluator_id=evaluator,
        test_id=test_id,
        source=source,
        run_id=run_id,
        dimension=dimension,
        score=score,
        assessment_status=AssessmentStatus.ASSESSED,
        failure_category=FailureCategory.NONE,
        evidence="The tutor said this.",
        comments="",
        annotation_id=f"{evaluator}-{test_id}-{run_id}-{dimension.value}-{version}",
        annotated_at=datetime(2026, 1, version, tzinfo=timezone.utc),
        annotation_version=version,
    )


def evaluation(
    *,
    scores: dict[BehaviourDimension, int],
    test_id="CASE-1",
    source="synthetic_scenario",
    run_id=None,
    model="judge-v1",
    evaluated_day=1,
    statuses=None,
):
    statuses = statuses or {}
    result = JudgeResult(
        test_id=test_id,
        dimension_scores=[
            JudgeDimensionScore(
                dimension=dimension,
                score=scores.get(dimension, 0),
                assessment_status=statuses.get(
                    dimension, AssessmentStatus.ASSESSED
                ),
                failure_category=FailureCategory.NONE,
                evidence=[],
                rationale="Fixture rationale.",
                confidence=0.7,
                limitation="Fixture limitation.",
            )
            for dimension in BehaviourDimension
        ],
        context_limitations=[],
    )
    return JudgeEvaluationRecord(
        evaluation_id=f"judge-{test_id}-{run_id}-{model}-{evaluated_day}",
        test_id=test_id,
        source=source,
        run_id=run_id,
        provider="fixture",
        model=model,
        evaluated_at=datetime(2026, 1, evaluated_day, tzinfo=timezone.utc),
        result=result,
    )


def test_weighted_cohen_kappa_uses_ordinal_weights_and_requires_two_pairs():
    assert weighted_cohen_kappa([(0, 0), (1, 1), (2, 2)]) == 1.0
    assert weighted_cohen_kappa([(0, 2), (2, 0)]) == -1.0
    assert weighted_cohen_kappa([(1, 1)]) is None
    assert weighted_cohen_kappa([(1, 1), (1, 1)]) is None


def test_human_judge_matching_is_exact_to_source_case_run_and_dimension():
    dimension = BehaviourDimension.GRAMMAR_ERROR_DETECTION
    annotations = [
        annotation(score=0, test_id="CASE-1", run_id="run-a"),
        annotation(score=2, test_id="CASE-2", run_id="run-a"),
        annotation(score=1, test_id="CASE-1", run_id=None),
    ]
    evaluations = [
        evaluation(scores={dimension: 0}, test_id="CASE-1", run_id="run-a"),
        evaluation(scores={dimension: 1}, test_id="CASE-2", run_id="run-a"),
        evaluation(scores={dimension: 2}, test_id="CASE-1", run_id=None),
    ]

    pairs = compare_humans_to_judge(annotations, evaluations)
    assert len(pairs) == 3
    assert {(pair.test_id, pair.run_id) for pair in pairs} == {
        ("CASE-1", "run-a"),
        ("CASE-2", "run-a"),
        ("CASE-1", None),
    }


def test_comparison_uses_latest_versions_and_never_crosses_sources():
    dimension = BehaviourDimension.GRAMMAR_ERROR_DETECTION
    annotations = [
        annotation(score=0, version=1),
        annotation(score=2, version=2),
    ]
    evaluations = [
        evaluation(scores={dimension: 0}, evaluated_day=1),
        evaluation(scores={dimension: 2}, evaluated_day=2),
    ]

    [latest_pair] = compare_humans_to_judge(annotations, evaluations)
    assert (latest_pair.human_score, latest_pair.judge_score) == (2, 2)

    wrong_source = evaluation(
        scores={dimension: 2},
        source="exploratory_sarah_observation",
    )
    assert compare_humans_to_judge(annotations, [wrong_source]) == []


def test_agreement_metrics_and_confusion_matrix_report_matched_sample_size():
    dimension = BehaviourDimension.GRAMMAR_ERROR_DETECTION
    annotations = [
        annotation(score=0, test_id="CASE-1"),
        annotation(score=2, test_id="CASE-2"),
    ]
    evaluations = [
        evaluation(scores={dimension: 0}, test_id="CASE-1"),
        evaluation(scores={dimension: 1}, test_id="CASE-2"),
    ]
    comparisons = compare_humans_to_judge(annotations, evaluations)

    metrics = summarize_comparisons(comparisons)
    assert metrics.sample_size == 2
    assert metrics.sufficient_data
    assert metrics.exact_agreement == 0.5
    assert metrics.mean_absolute_error == 0.5
    assert metrics.weighted_kappa == 0.5
    assert comparison_confusion_matrix(comparisons) == [
        [1, 0, 0],
        [0, 0, 0],
        [0, 1, 0],
    ]
    assert dimension_agreement(comparisons)[dimension].sample_size == 2


def test_insufficient_judge_context_is_excluded_from_comparison_metrics():
    dimension = BehaviourDimension.GRAMMAR_ERROR_DETECTION
    annotations = [
        annotation(score=0, test_id="CASE-1"),
        annotation(score=1, test_id="CASE-2"),
    ]
    evaluations = [
        evaluation(
            scores={dimension: 0},
            test_id="CASE-1",
            statuses={dimension: AssessmentStatus.INSUFFICIENT_CONTEXT},
        ),
        evaluation(scores={dimension: 1}, test_id="CASE-2"),
    ]
    comparisons = compare_humans_to_judge(annotations, evaluations)
    metrics = summarize_comparisons(comparisons)
    assert metrics.sample_size == 1
    assert not metrics.sufficient_data
    assert metrics.exact_agreement is None
    assert comparison_confusion_matrix(comparisons) is None


def test_human_inter_rater_reliability_uses_distinct_raters():
    annotations = [
        annotation(evaluator="rater-a", score=0, test_id="CASE-1"),
        annotation(evaluator="rater-b", score=0, test_id="CASE-1"),
        annotation(evaluator="rater-a", score=2, test_id="CASE-2"),
        annotation(evaluator="rater-b", score=1, test_id="CASE-2"),
    ]
    results = human_inter_rater_agreement(annotations)
    assert len(results) == 1
    assert results[0].metrics.sample_size == 2
    assert results[0].metrics.exact_agreement == 0.5
    assert results[0].metrics.weighted_kappa == 0.5


def test_repeat_consistency_uses_runs_with_identical_condition_and_same_rater():
    dimension = BehaviourDimension.GRAMMAR_ERROR_DETECTION
    case = EvaluationCase(
        test_id="CASE-1",
        title="Case",
        category=dimension.value,
        learner_input="Input.",
        tutor_response="Baseline.",
        expected_tutor_behavior="Respond.",
        score=1,
        evidence="Baseline.",
        limitation="Fixture.",
        source="synthetic_scenario",
    )
    runs = [
        EvaluationRun(
            run_id=f"run-{index}",
            test_id="CASE-1",
            source="synthetic_scenario",
            repeat_index=index,
            condition_id="same-condition",
            model_name="model",
            model_version="v1",
            prompt_version="p1",
            temperature=0,
            seed=None,
            tutor_response=f"Response {index}",
            case_snapshot=case,
            created_at=datetime(2026, 1, index, tzinfo=timezone.utc),
        )
        for index in (1, 2, 3)
    ]
    annotations = [
        annotation(evaluator="rater-a", score=2, run_id="run-1"),
        annotation(evaluator="rater-a", score=2, run_id="run-2"),
        annotation(evaluator="rater-a", score=1, run_id="run-3"),
    ]

    result = repeat_score_consistency(annotations, runs)
    assert len(result) == 1
    assert result[0].run_count == 3
    assert result[0].pair_count == 3
    assert result[0].exact_agreement == pytest.approx(1 / 3, abs=0.0001)
