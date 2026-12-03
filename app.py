"""SarahEval research dashboard."""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from typing import NoReturn

import pandas as pd
import plotly.express as px
import streamlit as st
from pydantic import BaseModel, ValidationError

from src.agreement import (
    comparison_confusion_matrix,
    compare_humans_to_judge,
    dimension_agreement,
    human_inter_rater_agreement,
    repeat_score_consistency,
    summarize_comparisons,
)
from src.datasets import export_results, load_dataset, parse_dataset
from src.evaluator import evaluate_cases, score_label
from src.judge import (
    BehaviourDimension,
    JudgeConfigurationError,
    JudgeConfig,
    JudgeRequestError,
    evaluate_with_llm,
)
from src.models import (
    AssessmentStatus,
    EvaluationCase,
    FailureCategory,
)
from src.research_models import AnnotationDraft
from src.research_store import ResearchStore

DATA_DIR = Path(__file__).parent / "data"
DIMENSION_LABELS = {
    "grammar_error_detection": "Grammar error detection",
    "proactive_error_intervention": "Proactive error intervention",
    "self_correction_recognition": "Self-correction recognition",
    "repeated_error_intervention": "Repeated error intervention",
    "pedagogical_explanation_quality": "Pedagogical explanation",
    "conversational_context_retention": "Context retention",
    "adaptive_teaching": "Adaptive teaching",
    "feedback_alignment": "Feedback alignment",
    "speech_recognition_reliability": "Speech recognition reliability",
}
SOURCE_LABELS = {
    "exploratory_sarah_observation": "Exploratory Sarah observation",
    "synthetic_scenario": "Synthetic scenario",
    "unspecified": "Unspecified source",
}


def source_label(source: object) -> str:
    value = str(source)
    return SOURCE_LABELS.get(value, value)


def dimension_label(category: object) -> str:
    value = str(category)
    return DIMENSION_LABELS.get(value, value.replace("_", " ").title())


def stop_with_error(message: str) -> NoReturn:
    st.error(message)
    st.stop()
    raise RuntimeError("Streamlit stop returned unexpectedly.")


st.set_page_config(
    page_title="SarahEval | Tutor Behaviour Evaluation",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1440px;}
    [data-testid="stMetric"] {
      background: #f5f8fc; border: 1px solid #e4eaf2; padding: 1rem;
      border-radius: 0.6rem;
    }
    .research-note {padding: 0.8rem 1rem; background: #eef4fb; border-radius: 0.5rem;}
    </style>
    """,
    unsafe_allow_html=True,
)
flash_message = st.session_state.pop("research_flash_message", None)
if flash_message:
    st.success(flash_message)


@st.cache_data(show_spinner=False)
def load_builtin_cases() -> list[EvaluationCase]:
    return load_dataset(DATA_DIR / "benchmark.json") + load_dataset(
        DATA_DIR / "synthetic_benchmark.json"
    )


def display_case(case: EvaluationCase, *, show_case_label: bool = True) -> None:
    st.markdown(f"**Scenario**  \n{case.scenario}")
    st.markdown(f"**Learner input**  \n{case.learner_input}")
    st.markdown(
        f"**Conversation context**  \n"
        f"{case.conversation_context or '_No conversation context was supplied._'}"
    )
    st.markdown(f"**Tutor response**  \n{case.tutor_response}")
    st.markdown(f"**Expected behaviour**  \n{case.expected_tutor_behavior}")
    st.markdown("**Evaluation criteria**")
    for criterion in case.evaluation_criteria:
        st.markdown(f"- {criterion}")
    st.markdown("**Scoring rubric**")
    for score, description in (
        (0, case.scoring_rubric.score_0),
        (1, case.scoring_rubric.score_1),
        (2, case.scoring_rubric.score_2),
    ):
        st.markdown(f"- **{score}:** {description}")
    if show_case_label:
        st.markdown(
            f"**Baseline case label:** {case.score}/2 — {score_label(case.score)}"
        )
        st.markdown(f"**Baseline evidence:** {case.evidence}")
        st.markdown(f"**Baseline confidence:** {case.confidence:.0%}")
        st.markdown(f"**Baseline limitation:** {case.limitation}")
    st.caption(
        f"Source: {source_label(case.source)} · Proficiency: {case.learner_proficiency}"
    )


try:
    if "active_cases" not in st.session_state:
        st.session_state.active_cases = [
            case.model_dump(mode="json") for case in load_builtin_cases()
        ]
    cases = [
        EvaluationCase.model_validate(
            item.model_dump(mode="python") if isinstance(item, BaseModel) else item
        )
        for item in st.session_state.active_cases
    ]
    st.session_state.active_cases = [case.model_dump(mode="json") for case in cases]
except ValueError as exc:
    stop_with_error(f"Could not load the bundled benchmark: {exc}")

database_path = Path(
    os.getenv(
        "SARAH_EVAL_DB_PATH",
        str(DATA_DIR / "saraheval_research.sqlite3"),
    )
)
try:
    research_store = ResearchStore(database_path)
except (OSError, sqlite3.Error) as exc:
    stop_with_error(f"Could not open the local research database: {exc}")

st.title("SarahEval")
st.caption("Research prototype for evidence-based AI English tutor behaviour evaluation")
st.markdown(
    '<div class="research-note"><strong>Evidence note:</strong> exploratory Sarah '
    'examples are user-reported observations, not independently verified system results. '
    'Synthetic cases are authored test scenarios, not Sarah outputs. Scores describe '
    'only the labelled examples shown here.</div>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Explore the benchmark")
    sources = sorted({case.source for case in cases})
    default_source = (
        "exploratory_sarah_observation"
        if "exploratory_sarah_observation" in sources
        else sources[0]
    )
    source_filter = st.multiselect(
        "Data sources (select multiple to pool)",
        options=sources,
        default=[default_source],
        format_func=source_label,
    )
    st.caption(
        "The dashboard defaults to one source. Selecting multiple sources intentionally "
        "pools their case-level summaries."
    )
    categories = sorted({case.category for case in cases})
    category_filter = st.multiselect(
        "Behaviour dimensions",
        options=categories,
        default=categories,
        format_func=dimension_label,
    )
    proficiency_options = sorted({case.learner_proficiency for case in cases})
    proficiency_filter = st.multiselect(
        "Learner proficiency",
        options=proficiency_options,
        default=proficiency_options,
    )

filtered_cases = [
    case
    for case in cases
    if case.source in source_filter
    and case.category in category_filter
    and case.learner_proficiency in proficiency_filter
]
if not filtered_cases:
    st.warning("No cases match these filters. Select at least one source and dimension.")
    st.stop()

visible_case_keys = {(case.source, case.test_id) for case in filtered_cases}
try:
    visible_runs = [
        run
        for run in research_store.list_runs()
        if (run.source, run.test_id) in visible_case_keys
    ]
    visible_annotations = [
        annotation
        for annotation in research_store.list_annotations()
        if (annotation.source, annotation.test_id) in visible_case_keys
    ]
    visible_judge_evaluations = [
        evaluation
        for evaluation in research_store.list_judge_evaluations()
        if (evaluation.source, evaluation.test_id) in visible_case_keys
    ]
except (ValueError, sqlite3.Error) as exc:
    stop_with_error(f"Could not load persisted research records: {exc}")

comparisons = compare_humans_to_judge(
    visible_annotations,
    visible_judge_evaluations,
)
comparison_metrics = summarize_comparisons(comparisons)
human_rater_metrics = human_inter_rater_agreement(visible_annotations)
repeat_consistency = repeat_score_consistency(visible_annotations, visible_runs)

summary = evaluate_cases(filtered_cases)
tabs = st.tabs(
    [
        "Overview",
        "Benchmark Analysis",
        "Human vs LLM Judge",
        "Case Explorer",
        "Research Insights",
        "Annotation Workspace",
        "Dataset Management",
    ]
)

with tabs[0]:
    st.subheader("Benchmark overview")
    observed_count = sum(
        case.source == "exploratory_sarah_observation" for case in filtered_cases
    )
    synthetic_count = sum(case.source == "synthetic_scenario" for case in filtered_cases)
    first, second, third = st.columns(3)
    first.metric("Test cases", summary["case_count"])
    second.metric("Behaviour dimensions", len(DIMENSION_LABELS))
    third.metric("Human annotation versions", len(visible_annotations))
    fourth, fifth = st.columns(2)
    fourth.metric("Stored LLM evaluations", len(visible_judge_evaluations))
    fourth_help = (
        f"{comparison_metrics.sample_size} matched, assessable human–judge pairs; "
        f"at least 2 are required."
    )
    fifth.metric(
        "Human–judge exact agreement",
        (
            f"{comparison_metrics.exact_agreement:.0%}"
            if comparison_metrics.sufficient_data
            and comparison_metrics.exact_agreement is not None
            else "Not enough data"
        ),
        help=fourth_help,
    )
    st.metric(
        "Baseline case-label mean",
        f'{summary["average_score"]:.2f} / 2',
        help=(
            "Mean of the bundled or uploaded case labels. It is not a tutor-run score "
            "and is not counted as a versioned human annotation."
        ),
    )
    st.caption(
        f"Selected sources: {observed_count} exploratory Sarah observations and "
        f"{synthetic_count} synthetic cases. The source filter keeps their results separate."
    )

    st.subheader("Behavioural performance breakdown")
    dimension_rows = [
        {
            "Dimension": dimension_label(category),
            "Cases": values["cases"],
            "Mean score (0–2)": values["mean_score"],
            "Fully demonstrated": values["met_rate"],
            "Not demonstrated": values["missed_rate"],
        }
        for category, values in summary["dimensions"].items()
    ]
    dimension_frame = pd.DataFrame(dimension_rows)
    st.dataframe(
        dimension_frame.style.format(
            {
                "Mean score (0–2)": "{:.2f}",
                "Fully demonstrated": "{:.0%}",
                "Not demonstrated": "{:.0%}",
            }
        ),
        width="stretch",
        hide_index=True,
        alt="Case counts and baseline rubric score breakdown by selected behavioural dimension.",
    )
    st.caption(
        "Scores shown here are the selected cases' existing labels, not a population estimate."
    )

    st.subheader("Reference-grounded evaluation metrics")
    metric_rows = list(summary["metrics"].values())
    metric_columns = st.columns(2)
    for index, metric in enumerate(metric_rows):
        column = metric_columns[index % 2]
        with column:
            if metric["available"]:
                value = (
                    f'{metric["value"]:.0%}'
                    if metric["unit"] == "rate"
                    else f'{metric["value"]:.2f} / 2'
                )
                st.metric(
                    metric["name"],
                    value,
                    help=(
                        f'{metric["annotations_used"]} reference-annotated cases. '
                        f'Required ground truth: {metric["ground_truth_required"]}'
                    ),
                )
            else:
                st.metric(metric["name"], "Not available")
                st.caption(
                    f'Requires: {metric["ground_truth_required"]} '
                    "No eligible annotated denominator is available in this selection."
                )
    st.caption(
        "Rates use only reference-annotated cases in the current selection; synthetic labels "
        "may be included. Filter by source for source-specific values. Missing annotations "
        "are not imputed from rubric scores."
    )
    st.caption(f"Local annotation and run database: `{database_path}`")

with tabs[1]:
    st.subheader("Benchmark analysis")
    st.caption(
        "The bundled case labels are exploratory notes or authored synthetic reference "
        "annotations. They are distinct from scores entered in the Annotation Workspace."
    )
    category_scores = pd.DataFrame(
        [
            {
                "Dimension": dimension_label(category),
                "Mean score": values["mean_score"],
                "Cases": values["cases"],
            }
            for category, values in summary["dimensions"].items()
        ]
    )
    chart_col, distribution_col = st.columns([1.5, 1])
    with chart_col:
        chart = px.bar(
            category_scores,
            x="Mean score",
            y="Dimension",
            orientation="h",
            color="Mean score",
            color_continuous_scale=["#c4514b", "#e7b85c", "#43866a"],
            range_x=[0, 2],
            text="Mean score",
            hover_data=["Cases"],
        )
        chart.update_layout(
            height=max(360, 42 * len(category_scores)),
            coloraxis_showscale=False,
            xaxis_title="Mean manual rubric score (0–2)",
            yaxis_title=None,
            margin=dict(l=12, r=12, t=15, b=20),
        )
        chart.update_traces(texttemplate="%{text:.2f}", textposition="outside")
        st.plotly_chart(
            chart,
            width="stretch",
            alt="Mean baseline case-label score by behavioural dimension, from zero to two.",
        )
    with distribution_col:
        score_counts = pd.DataFrame(
            {
                "Score": ["Not demonstrated (0)", "Partial (1)", "Demonstrated (2)"],
                "Cases": [
                    sum(case.score == 0 for case in filtered_cases),
                    sum(case.score == 1 for case in filtered_cases),
                    sum(case.score == 2 for case in filtered_cases),
                ],
            }
        )
        failure_chart = px.bar(
            score_counts,
            x="Score",
            y="Cases",
            color="Score",
            color_discrete_sequence=["#c4514b", "#e7b85c", "#43866a"],
        )
        failure_chart.update_layout(
            height=360,
            showlegend=False,
            yaxis_title="Number of cases",
            margin=dict(l=12, r=12, t=15, b=20),
        )
        st.plotly_chart(
            failure_chart,
            width="stretch",
            alt="Counts of selected cases labelled not demonstrated, partial, or demonstrated.",
        )

    st.subheader("Source-wise comparison")
    source_rows = []
    for source in sorted({case.source for case in filtered_cases}):
        source_cases = [case for case in filtered_cases if case.source == source]
        source_rows.append(
            {
                "Source": source_label(source),
                "Cases": len(source_cases),
                "Mean baseline label (0–2)": round(
                    sum(case.score for case in source_cases) / len(source_cases), 2
                ),
                "Annotations": sum(
                    annotation.source == source for annotation in visible_annotations
                ),
                "Tutor runs": sum(run.source == source for run in visible_runs),
            }
        )
    st.dataframe(
        pd.DataFrame(source_rows),
        width="stretch",
        hide_index=True,
        alt="Selected case counts and baseline scores, human annotations, and tutor runs by source.",
    )

    st.subheader("Human inter-rater reliability")
    rater_rows = [
        {
            "Source": source_label(result.source),
            "Evaluator pair": f"{result.first_evaluator} / {result.second_evaluator}",
            "Matched annotations": result.metrics.sample_size,
            "Exact agreement": (
                result.metrics.exact_agreement
                if result.metrics.exact_agreement is not None
                else "Insufficient sample"
            ),
            "Weighted Cohen's kappa": (
                result.metrics.weighted_kappa
                if result.metrics.weighted_kappa is not None
                else "Insufficient or degenerate sample"
            ),
        }
        for result in human_rater_metrics
    ]
    if rater_rows:
        st.dataframe(
            pd.DataFrame(rater_rows),
            width="stretch",
            hide_index=True,
            alt="Pairwise exact agreement and weighted kappa for human evaluator pairs.",
        )
    else:
        st.info(
            "Inter-rater reliability is unavailable until at least two evaluators annotate "
            "the same case, run, and dimension."
        )

    st.subheader("Repeat-run score consistency")
    if repeat_consistency:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Source": source_label(item.source),
                        "Test ID": item.test_id,
                        "Dimension": dimension_label(item.dimension),
                        "Evaluator": item.evaluator_id,
                        "Runs rated": item.run_count,
                        "Run-score pairs": item.pair_count,
                        "Same-score rate": item.exact_agreement,
                    }
                    for item in repeat_consistency
                ]
            ),
            width="stretch",
            hide_index=True,
            alt="Same-rater score agreement across repeated runs of identical conditions.",
        )
        st.caption(
            "Same-rater score agreement across identical recorded conditions; this is not "
            "a measure of model output similarity or statistical reliability."
        )
    else:
        st.info(
            "No same-rater scores exist across repeated runs of an identical test condition."
        )

with tabs[2]:
    st.subheader("Human vs LLM judge")
    st.caption(
        "The judge is another evaluator, not ground truth. Agreement statistics compare "
        "only annotations matched on source, case, run, and behavioural dimension."
    )
    agreement_columns = st.columns(3)
    agreement_columns[0].metric(
        "Exact agreement",
        (
            f"{comparison_metrics.exact_agreement:.1%}"
            if comparison_metrics.sufficient_data
            and comparison_metrics.exact_agreement is not None
            else "Not available"
        ),
        help="Percentage of matched, assessable scores that are exactly equal.",
    )
    agreement_columns[1].metric(
        "Mean absolute error",
        (
            f"{comparison_metrics.mean_absolute_error:.2f}"
            if comparison_metrics.sufficient_data
            and comparison_metrics.mean_absolute_error is not None
            else "Not available"
        ),
        help="Mean absolute difference on the ordinal 0–2 scale.",
    )
    agreement_columns[2].metric(
        "Weighted Cohen's kappa",
        (
            f"{comparison_metrics.weighted_kappa:.3f}"
            if comparison_metrics.weighted_kappa is not None
            else "Not available"
        ),
        help=(
            "Linear weights treat a one-point disagreement as less severe than a two-point "
            "disagreement. Kappa can be undefined for degenerate score distributions."
        ),
    )
    st.caption(
        f"Matched, assessable pairs: n={comparison_metrics.sample_size}. "
        "Agreement metrics require at least two pairs; small samples remain preliminary."
    )
    if not comparison_metrics.sufficient_data:
        st.info(
            "Add at least two matched human and judge ratings with sufficient context to "
            "calculate agreement statistics."
        )

    st.subheader("Confusion matrix")
    matrix = comparison_confusion_matrix(comparisons)
    if matrix is None:
        st.info("A confusion matrix is withheld until at least two matched ratings exist.")
    else:
        matrix_frame = pd.DataFrame(
            matrix,
            index=["Human 0", "Human 1", "Human 2"],
            columns=["Judge 0", "Judge 1", "Judge 2"],
        )
        st.table(
            matrix_frame,
            alt="Confusion matrix with human scores as rows and judge scores as columns.",
        )
        st.caption("Rows are human scores; columns are LLM judge scores.")

    st.subheader("Dimension-wise agreement")
    dimension_rows = []
    for dimension, metrics in dimension_agreement(comparisons).items():
        dimension_rows.append(
            {
                "Dimension": dimension_label(dimension),
                "Matched pairs": metrics.sample_size,
                "Exact agreement": (
                    metrics.exact_agreement
                    if metrics.exact_agreement is not None
                    else "Not available"
                ),
                "Mean absolute error": (
                    metrics.mean_absolute_error
                    if metrics.mean_absolute_error is not None
                    else "Not available"
                ),
                "Weighted kappa": (
                    metrics.weighted_kappa
                    if metrics.weighted_kappa is not None
                    else "Not available"
                ),
            }
        )
    st.dataframe(
        pd.DataFrame(dimension_rows),
        width="stretch",
        hide_index=True,
        alt="Matched sample sizes and human–judge agreement statistics by dimension.",
    )

    unassessed_count = sum(not pair.eligible for pair in comparisons)
    st.caption(
        f"Matched pairs excluded for insufficient context: {unassessed_count}. "
        "Their placeholder scores are not counted as failures or included in agreement."
    )

    st.subheader("Disagreement cases")
    disagreements = [
        comparison
        for comparison in comparisons
        if comparison.eligible and comparison.score_difference != 0
    ]
    if disagreements:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Source": source_label(item.source),
                        "Test ID": item.test_id,
                        "Run ID": item.run_id or "baseline",
                        "Dimension": dimension_label(item.dimension),
                        "Human evaluator": item.human_evaluator,
                        "Human score": item.human_score,
                        "Judge model": item.judge_model,
                        "Judge score": item.judge_score,
                        "Difference (judge - human)": item.score_difference,
                        "Human evidence": item.human_evidence,
                        "Judge evidence": " | ".join(item.judge_evidence),
                        "Judge rationale": item.judge_rationale,
                        "Judge limitation": item.judge_limitation,
                    }
                    for item in disagreements
                ]
            ),
            width="stretch",
            hide_index=True,
            alt="Human and LLM score disagreements with matching source, run, evidence, and limitations.",
        )
    else:
        st.info("No eligible human–judge disagreements are present in this selection.")

    confidence_values = [
        score.confidence
        for evaluation in visible_judge_evaluations
        for score in evaluation.result.dimension_scores
        if score.assessment_status == AssessmentStatus.ASSESSED
    ]
    st.subheader("Judge confidence distribution")
    if confidence_values:
        confidence_frame = pd.DataFrame({"Confidence": confidence_values})
        confidence_chart = px.histogram(
            confidence_frame,
            x="Confidence",
            nbins=10,
            range_x=[0, 1],
            title="Self-reported judge confidence",
        )
        st.plotly_chart(
            confidence_chart,
            width="stretch",
            alt="Distribution of self-reported LLM judge confidence from zero to one.",
        )
        st.caption("Confidence is not calibrated probability and is not evidence of correctness.")
    else:
        st.info("No assessed judge confidence scores are stored for the selected cases.")

with tabs[3]:
    st.subheader("Case explorer")
    case_by_key = {(case.source, case.test_id): case for case in filtered_cases}
    selected_key = st.selectbox(
        "Select a case",
        options=list(case_by_key),
        format_func=lambda key: (
            f"{key[1]} · {case_by_key[key].title} · {source_label(key[0])}"
        ),
    )
    selected_case = case_by_key[selected_key]
    case_runs = [
        run
        for run in visible_runs
        if run.test_id == selected_case.test_id and run.source == selected_case.source
    ]
    selected_run_id = st.selectbox(
        "Tutor response",
        options=[None, *(run.run_id for run in case_runs)],
        format_func=lambda run_id: (
            "Bundled benchmark response"
            if run_id is None
            else next(
                (
                    f"Run {run.repeat_index} · {run.model_name} {run.model_version} · "
                    f"{run.created_at:%Y-%m-%d %H:%M UTC}"
                    for run in case_runs
                    if run.run_id == run_id
                ),
                str(run_id),
            )
        ),
        key=f"explorer-run-{selected_case.source}-{selected_case.test_id}",
    )
    selected_run = next(
        (run for run in case_runs if run.run_id == selected_run_id),
        None,
    )
    displayed_case = (
        selected_run.case_with_response() if selected_run is not None else selected_case
    )
    with st.container(border=True):
        st.markdown(f"### {displayed_case.title}")
        display_case(displayed_case, show_case_label=selected_run is None)
    if selected_run is not None:
        st.caption(
            f"Run {selected_run.repeat_index} of condition `{selected_run.condition_id[:12]}` · "
            f"model={selected_run.model_name} {selected_run.model_version} · "
            f"prompt={selected_run.prompt_version} · temperature={selected_run.temperature:g} · "
            f"seed={selected_run.seed if selected_run.seed is not None else 'unspecified'}"
        )

    case_annotations = [
        annotation
        for annotation in visible_annotations
        if annotation.test_id == selected_case.test_id
        and annotation.source == selected_case.source
        and annotation.run_id == selected_run_id
    ]
    st.markdown("#### Human annotation history")
    if case_annotations:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Evaluator": annotation.evaluator_id,
                        "Dimension": dimension_label(annotation.dimension),
                        "Score": annotation.score,
                        "Status": annotation.assessment_status.value,
                        "Failure category": annotation.failure_category.value,
                        "Evidence": annotation.evidence,
                        "Comments": annotation.comments,
                        "Version": annotation.annotation_version,
                        "Timestamp": annotation.annotated_at.isoformat(),
                    }
                    for annotation in case_annotations
                ]
            ),
            width="stretch",
            hide_index=True,
            alt="Human annotation versions, scores, evidence, comments, and timestamps for this response.",
        )
    else:
        st.info("No human annotations exist for this case and response run yet.")

    case_judgments = [
        evaluation
        for evaluation in visible_judge_evaluations
        if evaluation.test_id == selected_case.test_id
        and evaluation.source == selected_case.source
        and evaluation.run_id == selected_run_id
    ]
    st.markdown("#### Stored LLM evaluation")
    if case_judgments:
        for evaluation in case_judgments:
            st.caption(
                f"{evaluation.provider} · {evaluation.model} · "
                f"{evaluation.evaluated_at:%Y-%m-%d %H:%M UTC}"
            )
            st.json(evaluation.result.model_dump(mode="json"))
    else:
        st.info("No LLM evaluation is stored for this case and response run.")

    judge_key_is_set = bool(os.getenv("SARAH_EVAL_API_KEY", "").strip())
    if judge_key_is_set:
        st.warning(
            "An API key is configured. The selected case and tutor response are sent to the "
            "configured provider only after you press the button."
        )
        if st.button("Evaluate selected response with optional LLM judge"):
            try:
                config = JudgeConfig.from_env()
                result = evaluate_with_llm(displayed_case, config)
                research_store.save_judge_evaluation(
                    displayed_case,
                    result,
                    provider=config.provider,
                    model=config.model,
                    run_id=selected_run_id,
                )
                st.success("Validated judge result saved to the local research database.")
            except (
                JudgeConfigurationError,
                JudgeRequestError,
                sqlite3.Error,
                ValueError,
            ) as exc:
                st.error(str(exc))
    else:
        st.info(
            "Optional LLM judge is not configured. Manual annotations, metrics, and exports "
            "work without an API key."
        )

with tabs[4]:
    st.subheader("Research insights")
    st.caption(
        "Summaries describe only the currently filtered benchmark examples and stored records; "
        "they are not prevalence estimates for Sarah or another deployed tutor."
    )
    failure_counts: dict[str, int] = {}
    positive_counts: dict[str, int] = {}
    for case in filtered_cases:
        label = dimension_label(case.category)
        if case.score == 0:
            failure_counts[label] = failure_counts.get(label, 0) + 1
        if case.score == 2:
            positive_counts[label] = positive_counts.get(label, 0) + 1
    insight_col, positive_col = st.columns(2)
    with insight_col:
        st.markdown("#### Low-scoring baseline case labels")
        if failure_counts:
            for category, count in sorted(
                failure_counts.items(), key=lambda item: (-item[1], item[0])
            ):
                st.markdown(f"- **{category}:** {count} case(s) scored 0")
        else:
            st.write("No selected cases received a score of 0.")
    with positive_col:
        st.markdown("#### Positive behaviours in baseline case labels")
        if positive_counts:
            for category, count in sorted(
                positive_counts.items(), key=lambda item: (-item[1], item[0])
            ):
                st.markdown(f"- **{category}:** {count} case(s) scored 2")
        else:
            st.write("No selected cases received a score of 2.")
    st.markdown("#### Human-selected failure categories")
    failure_category_counts: dict[str, int] = {}
    for annotation in visible_annotations:
        if annotation.failure_category != FailureCategory.NONE:
            label = annotation.failure_category.value.replace("_", " ").title()
            failure_category_counts[label] = failure_category_counts.get(label, 0) + 1
    if failure_category_counts:
        for category, count in sorted(
            failure_category_counts.items(), key=lambda item: (-item[1], item[0])
        ):
            st.markdown(f"- **{category}:** {count} versioned annotation(s)")
    else:
        st.write("No human-selected failure categories are stored for this source selection.")

    st.markdown("#### Reproducibility")
    if repeat_consistency:
        paired_scores = sum(item.pair_count for item in repeat_consistency)
        same_score_pairs = sum(
            item.exact_agreement * item.pair_count for item in repeat_consistency
        )
        st.write(
            f"{paired_scores} same-rater score pairs across identical recorded conditions; "
            f"pooled exact score match {same_score_pairs / paired_scores:.1%}."
        )
    else:
        st.write(
            "No same-rater, same-condition repeated-run ratings are available. "
            "Text outputs alone are not treated as an outcome-consistency metric."
        )

    st.markdown("#### Recommendations for additional experiments")
    recommendations = [
        "Repeat the same prompt and generation settings; record model, prompt version, temperature, and seed.",
        "Collect independent, blinded human ratings on the same captured tutor response.",
    ]
    if not visible_annotations:
        recommendations.append(
            "Annotate cases in the workspace; bundled labels lack evaluator IDs and timestamps "
            "and are not retroactively converted into annotation records."
        )
    if not any(
        case.metric_annotations.grammar_errors is not None
        and case.metric_annotations.detected_grammar_errors is not None
        for case in filtered_cases
    ):
        recommendations.append(
            "Annotate reference grammar-error spans and verified detections to estimate recall."
        )
    if not any(case.metric_annotations.feedback_alignment is not None for case in filtered_cases):
        recommendations.append(
            "Compare feedback with a verified transcript and independent reference labels."
        )
    recommendations.append(
        "For speech-recognition studies, retain audio, a reference transcript, and the system transcript."
    )
    for recommendation in recommendations:
        st.markdown(f"- {recommendation}")

    st.markdown("#### Limitations")
    st.markdown(
        "- Agreement is preliminary and is withheld below two matched, assessable pairs.\n"
        "- Weighted kappa can be undefined for degenerate score distributions; it is not correlation.\n"
        "- Human and judge scores are matched by exact source, case, response run, and dimension.\n"
        "- Existing case labels are not treated as new evaluator-attributed annotations.\n"
        "- Synthetic cases test the evaluation workflow and are not observations of a deployed tutor."
    )

with tabs[5]:
    st.subheader("Annotation workspace")
    st.caption(
        "Use an evaluator ID or pseudonym, not personal contact information. Each submission "
        "is appended as a new version; independent evaluators remain separate."
    )
    workspace_case_key = st.selectbox(
        "Case to annotate",
        options=list(case_by_key),
        format_func=lambda key: (
            f"{key[1]} · {case_by_key[key].title} · {source_label(key[0])}"
        ),
        key="annotation-case",
    )
    workspace_case = case_by_key[workspace_case_key]
    workspace_runs = [
        run
        for run in visible_runs
        if run.test_id == workspace_case.test_id and run.source == workspace_case.source
    ]
    workspace_run_id = st.selectbox(
        "Response to annotate",
        options=[None, *(run.run_id for run in workspace_runs)],
        format_func=lambda run_id: (
            "Bundled benchmark response"
            if run_id is None
            else next(
                (
                    f"Run {run.repeat_index} · {run.model_name} {run.model_version} · "
                    f"{run.created_at:%Y-%m-%d %H:%M UTC}"
                    for run in workspace_runs
                    if run.run_id == run_id
                ),
                str(run_id),
            )
        ),
        key=f"annotation-run-{workspace_case.source}-{workspace_case.test_id}",
    )
    workspace_run = next(
        (run for run in workspace_runs if run.run_id == workspace_run_id),
        None,
    )
    annotation_case = (
        workspace_run.case_with_response()
        if workspace_run is not None
        else workspace_case
    )
    with st.container(border=True):
        st.markdown(f"### {annotation_case.title}")
        display_case(annotation_case, show_case_label=workspace_run is None)

    st.subheader("Record a tutor response run")
    st.caption(
        "Paste a response obtained from the tutor under study. SarahEval records the supplied "
        "response and settings; it does not call Stimuler or generate tutor responses."
    )
    with st.form(
        f"run-form-{workspace_case.source}-{workspace_case.test_id}",
        border=True,
    ):
        model_name = st.text_input(
            "Tutor model/system",
            value="unspecified",
            help="Use a stable label across repeat runs.",
        )
        model_version = st.text_input("Model version", value="unspecified")
        prompt_version = st.text_input("Prompt or protocol version", value="unspecified")
        temperature = st.number_input(
            "Temperature",
            min_value=0.0,
            max_value=2.0,
            value=0.0,
            step=0.1,
        )
        use_seed = st.checkbox("Specify a random seed")
        seed_input = st.number_input(
            "Random seed",
            min_value=0,
            max_value=2147483647,
            value=0,
            step=1,
        )
        tutor_response = st.text_area(
            "Captured tutor response",
            placeholder="Paste the tutor's response for this test case.",
        )
        submit_run = st.form_submit_button(
            "Record response run", type="primary", width="stretch"
        )
    if submit_run:
        try:
            saved_run = research_store.record_run(
                workspace_case,
                tutor_response=tutor_response,
                model_name=model_name,
                model_version=model_version,
                prompt_version=prompt_version,
                temperature=temperature,
                seed=seed_input if use_seed else None,
            )
        except (ValidationError, ValueError, sqlite3.Error) as exc:
            st.error(f"Tutor response run was not saved: {exc}")
        else:
            st.session_state["research_flash_message"] = (
                f"Recorded run {saved_run.repeat_index} for condition "
                f"{saved_run.condition_id[:12]}."
            )
            st.rerun()

    evaluator_id = st.text_input(
        "Evaluator ID or pseudonym",
        placeholder="e.g. rater-01",
        key="annotation-evaluator-id",
    )
    status_key = (
        f"annotation-status-{workspace_case.source}-{workspace_case.test_id}-"
        f"{workspace_run_id or 'baseline'}"
    )
    assessment_status = st.selectbox(
        "Assessment status",
        options=list(AssessmentStatus),
        format_func=lambda status: (
            "Assessable"
            if status == AssessmentStatus.ASSESSED
            else "Insufficient context"
        ),
        key=status_key,
        help=(
            "Insufficient-context records use score 0 only as a placeholder and are excluded "
            "from agreement calculations."
        ),
    )
    if assessment_status is None:
        stop_with_error("Choose whether the response can be assessed with available context.")
    if assessment_status == AssessmentStatus.INSUFFICIENT_CONTEXT:
        st.info(
            "Score 0 is stored as an unscored placeholder. This record is excluded from "
            "agreement and error metrics."
        )

    dimension_options = list(BehaviourDimension)
    default_dimension = next(
        (
            index
            for index, dimension in enumerate(dimension_options)
            if dimension.value == workspace_case.category
        ),
        0,
    )
    with st.form(
        f"annotation-form-{workspace_case.source}-{workspace_case.test_id}-"
        f"{workspace_run_id or 'baseline'}",
        border=True,
    ):
        selected_dimension = st.selectbox(
            "Behavioural dimension",
            options=dimension_options,
            index=default_dimension,
            format_func=dimension_label,
        )
        if assessment_status == AssessmentStatus.ASSESSED:
            selected_score = st.selectbox(
                "Score",
                options=[0, 1, 2],
                format_func=lambda score: f"{score} — {score_label(score)}",
            )
        else:
            selected_score = 0
            st.caption("Score 0 is a placeholder, not a finding of tutor failure.")
        selected_failure = st.selectbox(
            "Behavioural failure category",
            options=list(FailureCategory),
            format_func=lambda category: category.value.replace("_", " ").title(),
        )
        evidence = st.text_area(
            "Supporting evidence",
            placeholder="Quote or describe the relevant supplied text. Leave blank only when context is insufficient.",
        )
        comments = st.text_area("Evaluator comments (optional)")
        submit_annotation = st.form_submit_button(
            "Save annotation", type="primary", width="stretch"
        )

    if submit_annotation and (
        selected_dimension is None or selected_failure is None
    ):
        st.error("Choose a behavioural dimension and failure category before saving.")
    elif submit_annotation:
        try:
            draft = AnnotationDraft(
                evaluator_id=evaluator_id,
                test_id=workspace_case.test_id,
                source=workspace_case.source,
                run_id=workspace_run_id,
                dimension=selected_dimension,
                score=selected_score,
                assessment_status=assessment_status,
                failure_category=selected_failure,
                evidence=evidence,
                comments=comments,
            )
            saved_annotation = research_store.add_annotation(draft, workspace_case)
        except (ValidationError, ValueError, sqlite3.Error) as exc:
            st.error(f"Annotation was not saved: {exc}")
        else:
            st.session_state["research_flash_message"] = (
                f"Saved version {saved_annotation.annotation_version} for "
                f"{saved_annotation.evaluator_id}."
            )
            st.rerun()

    annotation_history = [
        annotation
        for annotation in research_store.list_annotations(
            test_id=workspace_case.test_id,
            source=workspace_case.source,
        )
        if annotation.run_id == workspace_run_id
    ]
    st.subheader("Annotation history")
    if annotation_history:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Evaluator": annotation.evaluator_id,
                        "Dimension": dimension_label(annotation.dimension),
                        "Score": annotation.score,
                        "Status": annotation.assessment_status.value,
                        "Failure category": annotation.failure_category.value,
                        "Evidence": annotation.evidence,
                        "Comments": annotation.comments,
                        "Version": annotation.annotation_version,
                        "Timestamp": annotation.annotated_at.isoformat(),
                    }
                    for annotation in annotation_history
                ]
            ),
            width="stretch",
            hide_index=True,
            alt="Annotation history with evaluator, dimension, score, evidence, version, and timestamp.",
        )
    else:
        st.info("No annotations have been submitted for this case and response.")

with tabs[6]:
    st.subheader("Dataset management")
    st.write(
        "Upload a JSON array of cases or an object containing a `cases` array. The dataset "
        "is schema-validated before it can replace the active dashboard data."
    )
    upload = st.file_uploader("Upload evaluation dataset", type=["json"])
    if upload is not None:
        try:
            uploaded_cases = parse_dataset(upload.getvalue())
            st.success(
                f"Validated {len(uploaded_cases)} case(s); test IDs are unique."
            )
            st.dataframe(
                export_results(uploaded_cases)[
                    ["test_id", "title", "category", "score", "source"]
                ],
                width="stretch",
                hide_index=True,
                alt="Validated upload preview showing unique test IDs, categories, scores, and sources.",
            )
            if st.button("Use this uploaded dataset"):
                st.session_state.active_cases = [
                    case.model_dump(mode="json") for case in uploaded_cases
                ]
                st.rerun()
        except ValueError as exc:
            st.error(str(exc))

    st.markdown("---")
    st.markdown("#### Export current filtered results")
    results = export_results(filtered_cases)
    csv_results = results.copy()
    for column in ("metric_annotations", "scoring_rubric"):
        csv_results[column] = csv_results[column].map(
            lambda value: json.dumps(value, ensure_ascii=False)
        )
    csv_bytes = csv_results.to_csv(index=False).encode("utf-8")
    json_bytes = json.dumps(
        results.to_dict(orient="records"), ensure_ascii=False, indent=2, default=str
    ).encode("utf-8")
    csv_col, json_col = st.columns(2)
    csv_col.download_button(
        "Download CSV",
        data=csv_bytes,
        file_name="saraheval_results.csv",
        mime="text/csv",
        width="stretch",
    )
    json_col.download_button(
        "Download JSON",
        data=json_bytes,
        file_name="saraheval_results.json",
        mime="application/json",
        width="stretch",
    )
    st.caption(
        "Exports include source labels, rubric scores, evidence, uncertainty, and any "
        "available metric annotations."
    )

    st.markdown("#### Export human annotation history")
    annotation_records = [
        annotation.model_dump(mode="json") for annotation in visible_annotations
    ]
    annotation_frame = pd.DataFrame(annotation_records)
    annotation_csv = annotation_frame.to_csv(index=False).encode("utf-8")
    annotation_json = json.dumps(
        annotation_records, ensure_ascii=False, indent=2, default=str
    ).encode("utf-8")
    annotation_csv_col, annotation_json_col = st.columns(2)
    annotation_csv_col.download_button(
        "Download annotations CSV",
        data=annotation_csv,
        file_name="saraheval_human_annotations.csv",
        mime="text/csv",
        width="stretch",
    )
    annotation_json_col.download_button(
        "Download annotations JSON",
        data=annotation_json,
        file_name="saraheval_human_annotations.json",
        mime="application/json",
        width="stretch",
    )

    st.markdown("#### Export stored LLM evaluations")
    judge_rows = [
        {
            "evaluation_id": evaluation.evaluation_id,
            "test_id": evaluation.test_id,
            "source": evaluation.source,
            "run_id": evaluation.run_id,
            "provider": evaluation.provider,
            "model": evaluation.model,
            "evaluated_at": evaluation.evaluated_at.isoformat(),
            "dimension": item.dimension.value,
            "score": item.score,
            "assessment_status": item.assessment_status.value,
            "failure_category": item.failure_category.value,
            "evidence": json.dumps(item.evidence, ensure_ascii=False),
            "rationale": item.rationale,
            "confidence": item.confidence,
            "limitation": item.limitation,
        }
        for evaluation in visible_judge_evaluations
        for item in evaluation.result.dimension_scores
    ]
    judge_frame = pd.DataFrame(judge_rows)
    judge_csv = judge_frame.to_csv(index=False).encode("utf-8")
    judge_json = json.dumps(
        [evaluation.model_dump(mode="json") for evaluation in visible_judge_evaluations],
        ensure_ascii=False,
        indent=2,
        default=str,
    ).encode("utf-8")
    judge_csv_col, judge_json_col = st.columns(2)
    judge_csv_col.download_button(
        "Download LLM evaluations CSV",
        data=judge_csv,
        file_name="saraheval_llm_evaluations.csv",
        mime="text/csv",
        width="stretch",
    )
    judge_json_col.download_button(
        "Download LLM evaluations JSON",
        data=judge_json,
        file_name="saraheval_llm_evaluations.json",
        mime="application/json",
        width="stretch",
    )

    st.markdown("#### Export controlled tutor runs")
    run_rows = [
        {
            "run_id": run.run_id,
            "test_id": run.test_id,
            "source": run.source,
            "repeat_index": run.repeat_index,
            "condition_id": run.condition_id,
            "model_name": run.model_name,
            "model_version": run.model_version,
            "prompt_version": run.prompt_version,
            "temperature": run.temperature,
            "seed": run.seed,
            "learner_proficiency": run.case_snapshot.learner_proficiency,
            "scenario": run.case_snapshot.scenario,
            "learner_input": run.case_snapshot.learner_input,
            "conversation_context": run.case_snapshot.conversation_context,
            "expected_tutor_behavior": run.case_snapshot.expected_tutor_behavior,
            "tutor_response": run.tutor_response,
            "created_at": run.created_at.isoformat(),
        }
        for run in visible_runs
    ]
    run_frame = pd.DataFrame(run_rows)
    run_csv = run_frame.to_csv(index=False).encode("utf-8")
    run_json = json.dumps(
        [run.model_dump(mode="json") for run in visible_runs],
        ensure_ascii=False,
        indent=2,
        default=str,
    ).encode("utf-8")
    run_csv_col, run_json_col = st.columns(2)
    run_csv_col.download_button(
        "Download tutor runs CSV",
        data=run_csv,
        file_name="saraheval_tutor_runs.csv",
        mime="text/csv",
        width="stretch",
    )
    run_json_col.download_button(
        "Download tutor runs JSON",
        data=run_json,
        file_name="saraheval_tutor_runs.json",
        mime="application/json",
        width="stretch",
    )
