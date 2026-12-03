"""Validated records for annotations, tutor runs, and stored judge evaluations."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Self
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.judge import JudgeResult
from src.models import (
    AssessmentStatus,
    BehaviourDimension,
    EvaluationCase,
    FailureCategory,
    NonEmptyString,
)


class AnnotationDraft(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    evaluator_id: NonEmptyString
    test_id: NonEmptyString
    source: NonEmptyString
    run_id: NonEmptyString | None = None
    dimension: BehaviourDimension
    score: int = Field(ge=0, le=2, strict=True)
    assessment_status: AssessmentStatus = AssessmentStatus.ASSESSED
    failure_category: FailureCategory
    evidence: str = ""
    comments: str = ""

    @model_validator(mode="after")
    def validate_assessment(self) -> Self:
        if self.assessment_status == AssessmentStatus.INSUFFICIENT_CONTEXT:
            if self.score != 0:
                raise ValueError(
                    "Insufficient-context annotations use score 0 as an unscored placeholder."
                )
        elif not self.evidence:
            raise ValueError("Evidence is required when the behaviour is assessed.")
        return self


class HumanAnnotation(AnnotationDraft):
    annotation_id: NonEmptyString
    annotated_at: datetime
    annotation_version: int = Field(ge=1)


class EvaluationRun(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: NonEmptyString
    test_id: NonEmptyString
    source: NonEmptyString
    repeat_index: int = Field(ge=1)
    condition_id: NonEmptyString
    model_name: NonEmptyString
    model_version: NonEmptyString
    prompt_version: NonEmptyString
    temperature: float = Field(ge=0.0, le=2.0)
    seed: int | None = Field(default=None, ge=0)
    tutor_response: NonEmptyString
    case_snapshot: EvaluationCase
    created_at: datetime

    @model_validator(mode="after")
    def match_case_snapshot(self) -> Self:
        if self.test_id != self.case_snapshot.test_id:
            raise ValueError("Run test_id must match its case snapshot.")
        if self.source != self.case_snapshot.source:
            raise ValueError("Run source must match its case snapshot.")
        return self

    def case_with_response(self) -> EvaluationCase:
        return self.case_snapshot.model_copy(update={"tutor_response": self.tutor_response})


class JudgeEvaluationRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    evaluation_id: NonEmptyString
    test_id: NonEmptyString
    source: NonEmptyString
    run_id: NonEmptyString | None = None
    provider: NonEmptyString
    model: NonEmptyString
    evaluated_at: datetime
    result: JudgeResult

    @model_validator(mode="after")
    def match_result_case(self) -> Self:
        if self.result.test_id != self.test_id:
            raise ValueError("Judge result test_id must match its evaluation record.")
        return self


def build_condition_id(
    case: EvaluationCase,
    *,
    model_name: str,
    model_version: str,
    prompt_version: str,
    temperature: float,
    seed: int | None,
) -> str:
    """Hash the controlled inputs and generation settings, excluding the response."""
    condition = {
        "case": case.model_dump(
            mode="json",
            include={
                "test_id",
                "source",
                "category",
                "scenario",
                "learner_proficiency",
                "learner_input",
                "conversation_context",
                "expected_tutor_behavior",
                "evaluation_criteria",
                "scoring_rubric",
            },
        ),
        "model_name": model_name.strip(),
        "model_version": model_version.strip(),
        "prompt_version": prompt_version.strip(),
        "temperature": temperature,
        "seed": seed,
    }
    encoded = json.dumps(condition, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def new_record_id() -> str:
    return str(uuid4())


def utc_now() -> datetime:
    return datetime.now(timezone.utc)
