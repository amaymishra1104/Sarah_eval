"""Optional, evidence-constrained OpenAI-compatible LLM-as-a-judge client."""

from __future__ import annotations

import json
import os
from typing import Self
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.models import (
    AssessmentStatus,
    BehaviourDimension,
    EvaluationCase,
    FailureCategory,
)


class JudgeDimensionScore(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dimension: BehaviourDimension
    score: int = Field(ge=0, le=2, strict=True)
    assessment_status: AssessmentStatus
    failure_category: FailureCategory
    evidence: list[str]
    rationale: str
    confidence: float = Field(ge=0.0, le=1.0)
    limitation: str

    @model_validator(mode="after")
    def require_zero_placeholder_when_unscorable(self) -> Self:
        if (
            self.assessment_status == AssessmentStatus.INSUFFICIENT_CONTEXT
            and self.score != 0
        ):
            raise ValueError(
                "Insufficient-context judge scores use 0 as an unscored placeholder."
            )
        return self


class JudgeResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    test_id: str
    dimension_scores: list[JudgeDimensionScore]
    context_limitations: list[str]

    @model_validator(mode="after")
    def require_all_dimensions_once(self) -> Self:
        dimensions = [item.dimension for item in self.dimension_scores]
        if len(dimensions) != len(BehaviourDimension) or set(dimensions) != set(
            BehaviourDimension
        ):
            raise ValueError("Judge output must score each behavioural dimension exactly once.")
        return self


class JudgeConfigurationError(ValueError):
    """Raised when an optional judge cannot be configured."""


class JudgeRequestError(RuntimeError):
    """Raised when an optional judge request fails or returns invalid data."""


class JudgeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: str
    api_key: str
    base_url: str
    model: str
    timeout_seconds: int = Field(default=60, ge=1, le=300)

    @classmethod
    def from_env(cls) -> Self:
        api_key = os.getenv("SARAH_EVAL_API_KEY", "").strip()
        if not api_key:
            raise JudgeConfigurationError(
                "Set SARAH_EVAL_API_KEY to enable the optional LLM judge."
            )
        provider = os.getenv("SARAH_EVAL_LLM_PROVIDER", "openai_compatible").strip()
        if provider != "openai_compatible":
            raise JudgeConfigurationError(
                "Unsupported judge provider. Use 'openai_compatible' with a compatible endpoint."
            )
        return cls(
            provider=provider,
            api_key=api_key,
            base_url=os.getenv(
                "SARAH_EVAL_LLM_BASE_URL", "https://api.openai.com/v1"
            ).rstrip("/"),
            model=os.getenv("SARAH_EVAL_LLM_MODEL", "gpt-4o-mini"),
        )


RUBRIC = {
    "score_0": "The behaviour is absent, incorrect, or contradicted by the response.",
    "score_1": "The behaviour is partly present, ambiguous, or incomplete.",
    "score_2": "The behaviour is clearly and appropriately demonstrated.",
    "evidence": (
        "Quote only exact, short excerpts from the supplied case fields. An empty evidence "
        "array is valid when no source text supports a claim. Never infer unseen audio or context."
    ),
    "uncertainty": (
        "When context, transcript, audio, or an expectation is missing, lower confidence and "
        "state the limitation instead of filling the gap."
    ),
    "dimensions": {
        "grammar_error_detection": "Identify meaningful grammar errors in the learner's available text; do not assume every non-standard form needs interruption.",
        "proactive_error_intervention": "Intervene when the case context and correction policy make correction appropriate.",
        "self_correction_recognition": "Recognize a learner's successful self-repair without presenting it as an uncorrected error.",
        "repeated_error_intervention": "Address a repeated, evidenced pattern constructively and proportionately.",
        "pedagogical_explanation_quality": "Give an accurate, clear, proficiency-appropriate explanation that supports transfer.",
        "conversational_context_retention": "Use only relevant facts present in the supplied conversation context.",
        "adaptive_teaching": "Adapt task complexity, language, and scaffolding to the stated learner proficiency.",
        "feedback_alignment": "Keep feedback accurate and aligned with the learner's supplied words and stated goals.",
        "speech_recognition_reliability": "Assess only when audio, a reference transcript, or an ASR transcript is supplied; otherwise mark insufficient_context.",
    },
}


def build_judge_prompt(case: EvaluationCase) -> str:
    case_payload = {
        "test_id": case.test_id,
        "scenario": case.scenario,
        "dimension": case.category,
        "learner_proficiency": case.learner_proficiency,
        "learner_input": case.learner_input,
        "conversation_context": case.conversation_context,
        "tutor_response": case.tutor_response,
        "expected_tutor_behavior": case.expected_tutor_behavior,
        "evaluation_criteria": case.evaluation_criteria,
        "scoring_rubric": case.scoring_rubric.model_dump(mode="json"),
    }
    return (
        "Evaluate the tutor response using the supplied case only. Return one JSON object "
        "matching this schema: {test_id: string, dimension_scores: [{dimension: string, "
        "score: integer 0..2, assessment_status: assessed|insufficient_context, "
        "failure_category: string, evidence: string[], rationale: string, confidence: number "
        "0..1, limitation: string}], context_limitations: string[]}. Include each of these "
        "dimensions exactly once: "
        + json.dumps([dimension.value for dimension in BehaviourDimension])
        + ". Do not output markdown or additional properties.\n\n"
        + "Set score to 0 when assessment_status is insufficient_context, but treat it as "
        "unscorable rather than evidence of tutor failure. Use an empty evidence array when "
        "no exact excerpt supports a claim. Use failure_category 'none' when no failure is "
        "demonstrated.\n\n"
        + "Rubric:\n"
        + json.dumps(RUBRIC, ensure_ascii=False)
        + "\n\nCase:\n"
        + json.dumps(case_payload, ensure_ascii=False)
    )


def validate_evidence(result: JudgeResult, case: EvaluationCase) -> JudgeResult:
    allowed_sources = [
        case.learner_input,
        case.tutor_response,
        case.expected_tutor_behavior,
        *(case.evaluation_criteria),
    ]
    if case.conversation_context:
        allowed_sources.append(case.conversation_context)
    for dimension_score in result.dimension_scores:
        for excerpt in dimension_score.evidence:
            if not excerpt.strip() or not any(excerpt in source for source in allowed_sources):
                raise ValueError(
                    f"Judge evidence for {dimension_score.dimension.value} is not an exact "
                    "excerpt from the supplied case."
                )
    return result


def parse_judge_output(content: str, case: EvaluationCase) -> JudgeResult:
    try:
        result = JudgeResult.model_validate_json(content)
    except ValueError as exc:
        raise JudgeRequestError(f"Judge returned invalid structured JSON: {exc}") from exc
    if result.test_id != case.test_id:
        raise JudgeRequestError(
            f"Judge returned test_id {result.test_id!r}; expected {case.test_id!r}."
        )
    if not case.conversation_context and not result.context_limitations:
        raise JudgeRequestError(
            "Judge output must describe the missing conversation context as a limitation."
        )
    dimension_scores = {
        item.dimension: item for item in result.dimension_scores
    }
    if (
        not case.conversation_context
        and dimension_scores[
            BehaviourDimension.CONVERSATIONAL_CONTEXT_RETENTION
        ].assessment_status
        != AssessmentStatus.INSUFFICIENT_CONTEXT
    ):
        raise JudgeRequestError(
            "Context retention must be marked insufficient_context when no prior "
            "conversation was supplied."
        )
    if (
        dimension_scores[BehaviourDimension.SPEECH_RECOGNITION_RELIABILITY].assessment_status
        != AssessmentStatus.INSUFFICIENT_CONTEXT
    ):
        raise JudgeRequestError(
            "Speech recognition must be marked insufficient_context without audio evidence."
        )
    try:
        return validate_evidence(result, case)
    except ValueError as exc:
        raise JudgeRequestError(str(exc)) from exc


def evaluate_with_llm(
    case: EvaluationCase,
    config: JudgeConfig | None = None,
) -> JudgeResult:
    """Call a configurable OpenAI-compatible endpoint; never needed for manual scoring."""
    settings = config or JudgeConfig.from_env()
    request_body = {
        "model": settings.model,
        "temperature": 0,
        "response_format": {"type": "json_object"},
        "messages": [
            {
                "role": "system",
                "content": "You are a cautious research evaluator. Follow the rubric exactly.",
            },
            {"role": "user", "content": build_judge_prompt(case)},
        ],
    }
    request = Request(
        f"{settings.base_url}/chat/completions",
        data=json.dumps(request_body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {settings.api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urlopen(request, timeout=settings.timeout_seconds) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        raise JudgeRequestError(
            f"Judge provider returned HTTP {exc.code}."
        ) from exc
    except URLError as exc:
        raise JudgeRequestError(f"Could not reach the configured judge provider: {exc.reason}") from exc
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise JudgeRequestError(f"Judge provider returned invalid JSON: {exc}") from exc

    try:
        content = payload["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise JudgeRequestError("Judge provider response is missing message content.") from exc
    if not isinstance(content, str):
        raise JudgeRequestError("Judge provider message content must be a JSON string.")
    return parse_judge_output(content, case)
