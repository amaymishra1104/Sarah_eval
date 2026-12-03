"""Validated data models shared by the evaluator, judge, and dashboard."""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

NonEmptyString = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class BehaviourDimension(StrEnum):
    GRAMMAR_ERROR_DETECTION = "grammar_error_detection"
    PROACTIVE_ERROR_INTERVENTION = "proactive_error_intervention"
    SELF_CORRECTION_RECOGNITION = "self_correction_recognition"
    REPEATED_ERROR_INTERVENTION = "repeated_error_intervention"
    PEDAGOGICAL_EXPLANATION_QUALITY = "pedagogical_explanation_quality"
    CONVERSATIONAL_CONTEXT_RETENTION = "conversational_context_retention"
    ADAPTIVE_TEACHING = "adaptive_teaching"
    FEEDBACK_ALIGNMENT = "feedback_alignment"
    SPEECH_RECOGNITION_RELIABILITY = "speech_recognition_reliability"


class AssessmentStatus(StrEnum):
    ASSESSED = "assessed"
    INSUFFICIENT_CONTEXT = "insufficient_context"


class FailureCategory(StrEnum):
    NONE = "none"
    MISSED_OPPORTUNITY = "missed_opportunity"
    INCORRECT_CORRECTION = "incorrect_correction"
    WEAK_EXPLANATION = "weak_explanation"
    CONTEXT_LOSS = "context_loss"
    POOR_ADAPTATION = "poor_adaptation"
    MISALIGNED_FEEDBACK = "misaligned_feedback"
    OVER_INTERVENTION = "over_intervention"
    OTHER = "other"


class ScoringRubric(BaseModel):
    """Shared 0–2 anchors applied alongside case-specific evaluation criteria."""

    model_config = ConfigDict(extra="forbid")

    score_0: NonEmptyString = "Behaviour not demonstrated."
    score_1: NonEmptyString = "Behaviour partially demonstrated."
    score_2: NonEmptyString = "Behaviour successfully demonstrated."


class MetricAnnotations(BaseModel):
    """Optional human reference labels used only by the matching metric."""

    model_config = ConfigDict(extra="forbid")

    grammar_errors: list[NonEmptyString] | None = None
    detected_grammar_errors: list[NonEmptyString] | None = None
    proactive_intervention_expected: bool | None = None
    proactive_intervention_observed: bool | None = None
    self_correction_present: bool | None = None
    self_correction_recognized: bool | None = None
    repeated_error_present: bool | None = None
    repeated_error_intervened: bool | None = None
    pedagogy_eligible: bool | None = None
    context_retention_eligible: bool | None = None
    context_retained: bool | None = None
    feedback_alignment: bool | None = None

    @model_validator(mode="after")
    def validate_annotation_pairs(self) -> "MetricAnnotations":
        pairs = (
            ("grammar_errors", "detected_grammar_errors"),
            ("proactive_intervention_expected", "proactive_intervention_observed"),
            ("self_correction_present", "self_correction_recognized"),
            ("repeated_error_present", "repeated_error_intervened"),
            ("context_retention_eligible", "context_retained"),
        )
        for expected, observed in pairs:
            if getattr(self, observed) is not None and getattr(self, expected) is None:
                raise ValueError(f"{observed} requires {expected} ground truth")
        return self


class EvaluationCase(BaseModel):
    """A manually annotated tutor interaction or a labelled synthetic scenario."""

    model_config = ConfigDict(
        extra="ignore",
        populate_by_name=True,
        str_strip_whitespace=True,
        validate_assignment=True,
    )

    test_id: NonEmptyString = Field(
        validation_alias=AliasChoices("test_id", "id"),
    )
    title: NonEmptyString
    scenario: NonEmptyString | None = None
    category: NonEmptyString = Field(
        validation_alias=AliasChoices("category", "dimension"),
    )
    learner_proficiency: NonEmptyString = Field(
        default="unspecified",
        validation_alias=AliasChoices("learner_proficiency", "proficiency_level"),
    )
    learner_input: NonEmptyString
    conversation_context: str | None = None
    tutor_response: NonEmptyString = Field(
        validation_alias=AliasChoices("tutor_response", "observed_response"),
    )
    expected_tutor_behavior: NonEmptyString = Field(
        validation_alias=AliasChoices(
            "expected_tutor_behavior", "expected_behavior", "expected_behaviour"
        ),
    )
    evaluation_criteria: list[NonEmptyString] = Field(default_factory=list)
    scoring_rubric: ScoringRubric = Field(default_factory=ScoringRubric)
    score: int = Field(ge=0, le=2, strict=True)
    evidence: NonEmptyString
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    limitation: NonEmptyString = Field(
        validation_alias=AliasChoices("limitation", "uncertainty"),
    )
    source: NonEmptyString = "unspecified"
    metric_annotations: MetricAnnotations = Field(
        default_factory=MetricAnnotations,
        validation_alias=AliasChoices("metric_annotations", "annotations"),
    )

    @field_validator("confidence", mode="before")
    @classmethod
    def parse_confidence_level(cls, value: object) -> object:
        if isinstance(value, str):
            confidence_labels = {
                "low": 0.25,
                "medium": 0.5,
                "high": 0.85,
            }
            return confidence_labels.get(value.casefold(), value)
        return value

    @model_validator(mode="after")
    def complete_case_context(self) -> "EvaluationCase":
        if self.scenario is None:
            self.scenario = self.title
        if not self.evaluation_criteria:
            self.evaluation_criteria = [self.expected_tutor_behavior]
        return self


class CaseCollection(BaseModel):
    """Accepted wrapper format for uploaded datasets."""

    model_config = ConfigDict(extra="forbid")

    cases: list[EvaluationCase] = Field(min_length=1)
