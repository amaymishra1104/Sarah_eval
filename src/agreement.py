"""Agreement and reproducibility statistics for human and judge annotations."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations

from src.judge import JudgeDimensionScore
from src.models import AssessmentStatus, BehaviourDimension, FailureCategory
from src.research_models import (
    EvaluationRun,
    HumanAnnotation,
    JudgeEvaluationRecord,
)

MINIMUM_COMPARISONS = 2


@dataclass(frozen=True)
class PairComparison:
    source: str
    test_id: str
    run_id: str | None
    dimension: BehaviourDimension
    human_evaluator: str
    judge_model: str
    human_score: int
    judge_score: int
    human_status: AssessmentStatus
    judge_status: AssessmentStatus
    human_failure_category: FailureCategory
    judge_failure_category: FailureCategory
    human_evidence: str
    judge_evidence: tuple[str, ...]
    judge_rationale: str
    judge_limitation: str
    judge_confidence: float

    @property
    def score_difference(self) -> int:
        """Signed difference: judge score minus human score."""
        return self.judge_score - self.human_score

    @property
    def eligible(self) -> bool:
        return (
            self.human_status == AssessmentStatus.ASSESSED
            and self.judge_status == AssessmentStatus.ASSESSED
        )


@dataclass(frozen=True)
class AgreementMetrics:
    sample_size: int
    sufficient_data: bool
    exact_agreement: float | None
    mean_absolute_error: float | None
    weighted_kappa: float | None


@dataclass(frozen=True)
class HumanRaterAgreement:
    source: str
    first_evaluator: str
    second_evaluator: str
    metrics: AgreementMetrics


@dataclass(frozen=True)
class RepeatScoreConsistency:
    source: str
    test_id: str
    condition_id: str
    dimension: BehaviourDimension
    evaluator_id: str
    run_count: int
    pair_count: int
    exact_agreement: float


def _latest_annotations(
    annotations: list[HumanAnnotation],
) -> list[HumanAnnotation]:
    latest: dict[
        tuple[str, str, str | None, str, BehaviourDimension], HumanAnnotation
    ] = {}
    for annotation in annotations:
        key = (
            annotation.source,
            annotation.test_id,
            annotation.run_id,
            annotation.evaluator_id,
            annotation.dimension,
        )
        current = latest.get(key)
        if current is None or (
            annotation.annotation_version,
            annotation.annotated_at,
        ) > (current.annotation_version, current.annotated_at):
            latest[key] = annotation
    return list(latest.values())


def compare_humans_to_judge(
    annotations: list[HumanAnnotation],
    evaluations: list[JudgeEvaluationRecord],
) -> list[PairComparison]:
    """Match latest human versions with the latest judge result for the same run."""
    latest_judges: dict[
        tuple[str, str, str | None, str, str], JudgeEvaluationRecord
    ] = {}
    for evaluation in evaluations:
        judge_key = (
            evaluation.source,
            evaluation.test_id,
            evaluation.run_id,
            evaluation.provider,
            evaluation.model,
        )
        current = latest_judges.get(judge_key)
        if current is None or (evaluation.evaluated_at, evaluation.evaluation_id) > (
            current.evaluated_at,
            current.evaluation_id,
        ):
            latest_judges[judge_key] = evaluation

    judges_by_case: dict[
        tuple[str, str, str | None, BehaviourDimension],
        list[tuple[JudgeEvaluationRecord, JudgeDimensionScore]],
    ] = defaultdict(list)
    for evaluation in latest_judges.values():
        for score in evaluation.result.dimension_scores:
            judges_by_case[
                (evaluation.source, evaluation.test_id, evaluation.run_id, score.dimension)
            ].append((evaluation, score))

    comparisons: list[PairComparison] = []
    for annotation in _latest_annotations(annotations):
        case_dimension_key = (
            annotation.source,
            annotation.test_id,
            annotation.run_id,
            annotation.dimension,
        )
        for evaluation, raw_score in judges_by_case.get(case_dimension_key, []):
            comparisons.append(
                PairComparison(
                    source=annotation.source,
                    test_id=annotation.test_id,
                    run_id=annotation.run_id,
                    dimension=annotation.dimension,
                    human_evaluator=annotation.evaluator_id,
                    judge_model=evaluation.model,
                    human_score=annotation.score,
                    judge_score=raw_score.score,
                    human_status=annotation.assessment_status,
                    judge_status=raw_score.assessment_status,
                    human_failure_category=annotation.failure_category,
                    judge_failure_category=raw_score.failure_category,
                    human_evidence=annotation.evidence,
                    judge_evidence=tuple(raw_score.evidence),
                    judge_rationale=raw_score.rationale,
                    judge_limitation=raw_score.limitation,
                    judge_confidence=raw_score.confidence,
                )
            )
    return comparisons


def weighted_cohen_kappa(score_pairs: list[tuple[int, int]]) -> float | None:
    """Return linearly weighted Cohen's kappa for ordinal scores 0–2."""
    if len(score_pairs) < MINIMUM_COMPARISONS:
        return None

    observed_agreement = 0.0
    human_counts = [0, 0, 0]
    judge_counts = [0, 0, 0]
    for human_score, judge_score in score_pairs:
        human_counts[human_score] += 1
        judge_counts[judge_score] += 1
        observed_agreement += 1.0 - abs(human_score - judge_score) / 2.0
    observed_agreement /= len(score_pairs)

    expected_agreement = sum(
        (1.0 - abs(human_score - judge_score) / 2.0)
        * human_counts[human_score]
        * judge_counts[judge_score]
        for human_score in range(3)
        for judge_score in range(3)
    ) / (len(score_pairs) ** 2)
    if expected_agreement == 1.0:
        return None
    return round(
        (observed_agreement - expected_agreement) / (1.0 - expected_agreement),
        4,
    )


def summarize_score_pairs(score_pairs: list[tuple[int, int]]) -> AgreementMetrics:
    sample_size = len(score_pairs)
    sufficient_data = sample_size >= MINIMUM_COMPARISONS
    if not sufficient_data:
        return AgreementMetrics(sample_size, False, None, None, None)

    exact = sum(left == right for left, right in score_pairs) / sample_size
    mean_absolute_error = sum(abs(left - right) for left, right in score_pairs) / sample_size
    return AgreementMetrics(
        sample_size=sample_size,
        sufficient_data=True,
        exact_agreement=round(exact, 4),
        mean_absolute_error=round(mean_absolute_error, 4),
        weighted_kappa=weighted_cohen_kappa(score_pairs),
    )


def summarize_comparisons(comparisons: list[PairComparison]) -> AgreementMetrics:
    eligible = [comparison for comparison in comparisons if comparison.eligible]
    return summarize_score_pairs(
        [(comparison.human_score, comparison.judge_score) for comparison in eligible]
    )


def comparison_confusion_matrix(
    comparisons: list[PairComparison],
) -> list[list[int]] | None:
    """Return rows=human and columns=judge counts when at least two pairs exist."""
    eligible = [comparison for comparison in comparisons if comparison.eligible]
    if len(eligible) < MINIMUM_COMPARISONS:
        return None
    matrix = [[0, 0, 0] for _ in range(3)]
    for comparison in eligible:
        matrix[comparison.human_score][comparison.judge_score] += 1
    return matrix


def dimension_agreement(
    comparisons: list[PairComparison],
) -> dict[BehaviourDimension, AgreementMetrics]:
    by_dimension: dict[BehaviourDimension, list[PairComparison]] = defaultdict(list)
    for comparison in comparisons:
        if comparison.eligible:
            by_dimension[comparison.dimension].append(comparison)
    return {
        dimension: summarize_score_pairs(
            [
                (comparison.human_score, comparison.judge_score)
                for comparison in by_dimension[dimension]
            ]
        )
        for dimension in BehaviourDimension
    }


def human_inter_rater_agreement(
    annotations: list[HumanAnnotation],
) -> list[HumanRaterAgreement]:
    """Compute pairwise weighted kappa from latest independent human annotations."""
    case_ratings: dict[
        tuple[str, str, str | None, BehaviourDimension],
        dict[str, int],
    ] = defaultdict(dict)
    for annotation in _latest_annotations(annotations):
        if annotation.assessment_status == AssessmentStatus.ASSESSED:
            key = (
                annotation.source,
                annotation.test_id,
                annotation.run_id,
                annotation.dimension,
            )
            case_ratings[key][annotation.evaluator_id] = annotation.score

    pair_scores: dict[tuple[str, str, str], list[tuple[int, int]]] = defaultdict(list)
    for (source, _, _, _), ratings in case_ratings.items():
        for first, second in combinations(sorted(ratings), 2):
            pair_scores[(source, first, second)].append(
                (ratings[first], ratings[second])
            )
    return [
        HumanRaterAgreement(
            source=source,
            first_evaluator=first,
            second_evaluator=second,
            metrics=summarize_score_pairs(scores),
        )
        for (source, first, second), scores in sorted(pair_scores.items())
    ]


def repeat_score_consistency(
    annotations: list[HumanAnnotation],
    runs: list[EvaluationRun],
) -> list[RepeatScoreConsistency]:
    """Compare same-rater scores across repeated runs of identical conditions."""
    run_conditions = {
        run.run_id: (run.test_id, run.source, run.condition_id)
        for run in runs
    }
    ratings: dict[
        tuple[str, str, str, BehaviourDimension, str], dict[str, int]
    ] = defaultdict(dict)
    for annotation in _latest_annotations(annotations):
        if (
            annotation.assessment_status != AssessmentStatus.ASSESSED
            or annotation.run_id not in run_conditions
        ):
            continue
        test_id, source, condition_id = run_conditions[annotation.run_id]
        if test_id != annotation.test_id or source != annotation.source:
            continue
        key = (
            source,
            test_id,
            condition_id,
            annotation.dimension,
            annotation.evaluator_id,
        )
        ratings[key][annotation.run_id] = annotation.score

    results: list[RepeatScoreConsistency] = []
    for (source, test_id, condition_id, dimension, evaluator_id), by_run in sorted(
        ratings.items(),
        key=lambda item: tuple(str(value) for value in item[0]),
    ):
        score_pairs = list(combinations(by_run.values(), 2))
        if len(score_pairs) < 1:
            continue
        results.append(
            RepeatScoreConsistency(
                source=source,
                test_id=test_id,
                condition_id=condition_id,
                dimension=dimension,
                evaluator_id=evaluator_id,
                run_count=len(by_run),
                pair_count=len(score_pairs),
                exact_agreement=round(
                    sum(left == right for left, right in score_pairs) / len(score_pairs),
                    4,
                ),
            )
        )
    return results
