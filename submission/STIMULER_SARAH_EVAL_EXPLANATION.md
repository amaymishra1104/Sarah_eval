# SarahEval 2.0
## A research framework for evaluating AI English-tutor behaviour

**Project explanation for the Model Behavior & Evals Intern application**
**Repository:** [github.com/amaymishra1104/Sarah_eval](https://github.com/amaymishra1104/Sarah_eval)

---

## 1. Executive Summary

SarahEval 2.0 is a research-oriented prototype for examining whether an AI
English tutor responds to learner needs in ways that support learning—not just
whether it keeps a conversation going. It turns observed interactions and
controlled scenarios into structured cases that can be reviewed by human
evaluators, optionally scored by an LLM judge, and compared using agreement
metrics.

Conversational fluency and learner progress are related, but they are not the
same outcome. A friendly, natural exchange can still miss a useful teaching
moment; an immediate correction can also interrupt a learner unnecessarily.
SarahEval is designed to make those trade-offs discussable and measurable while
keeping the evidence, uncertainty, and limits of each case visible.

## 2. Problem Identification: Observing Sarah

The project began with individual exploratory interactions with Sarah. The
following examples are observations, not controlled experiments or proof of a
product-wide pattern.

| Observation | Interaction described | Evaluation question |
| --- | --- | --- |
| **A — Missed grammar correction** | I said, “Yesterday I go to office.” Sarah continued by asking what I did at the office. When I explicitly asked whether the sentence was correct, Sarah supplied: “I went to the office.” | Was immediate feedback expected in that context, or was correction intentionally deferred to preserve fluency? |
| **B — Repeated missed correction** | I also used “Yesterday I go to the market” and “Last week I go to Mumbai.” Sarah continued the conversation without correcting those errors in those turns. | Did the tutor retain the recurring past-tense pattern and address it at an appropriate point? |
| **C — Self-correction recognition** | I said, “Yesterday I go... sorry, yesterday I went to office.” Sarah continued without explicitly acknowledging the self-correction. | Did the tutor recognise the learner’s successful repair, and would brief acknowledgement have supported learning? |

The repository captures the office example as exploratory case `OBS-02`, the
Mumbai example as `OBS-05`, and the self-correction as `OBS-03`. The market
example and the follow-up in which I explicitly asked whether the sentence was
correct are part of the interaction description above; they are not separate
records in the bundled benchmark. This distinction matters: the project should
not imply that every detail in a narrative is already represented in its data.

One possible interpretation is that Sarah may sometimes prioritise
conversational continuity over timely learning feedback. That is a hypothesis
to test, not a conclusion. A tutor may deliberately defer correction to avoid
interrupting speech, then provide feedback later. Evaluation therefore needs to
distinguish a deliberate pedagogical choice from a missed learning opportunity,
using the tutor’s stated correction policy, the surrounding conversation, and
any later feedback.

## 3. Evaluation Question

> **“Does the tutor recognise and respond appropriately to learner errors and
> self-corrections, while balancing grammatical accuracy with conversational
> fluency?”**

This question is measurable when “appropriately” is operationalised before
scoring. For each eligible event, evaluators can identify the learner’s error
or self-repair, determine whether the tutor noticed it, record whether feedback
was immediate, delayed, or absent, and judge the feedback’s accuracy and
pedagogical fit. Conversation continuity can be assessed alongside those
outcomes rather than treated as a substitute for them.

The key unit is an **opportunity**, not a whole conversation impression. An
error may not require interruption; a self-correction is not an uncorrected
error; and a missing transcript or correction-policy context may make a rating
unassessable.

## 4. Evaluation Framework

### Implemented in the repository

- **Validated cases:** Pydantic models define the case schema, 0–2 rubric,
  behavioural dimensions, source labels, optional metric-reference annotations,
  and constraints such as valid score ranges. Legacy field aliases are accepted
  for existing datasets.
- **Separated evidence sources:** `data/benchmark.json` contains nine
  exploratory Sarah observations. `data/synthetic_benchmark.json` contains 23
  authored synthetic scenarios. Their source labels remain distinct; synthetic
  cases are not Sarah outputs or real-user observations.
- **Human annotation workspace:** An evaluator selects a case and optionally a
  captured response run, then records one dimension, score, assessment status,
  failure category, evidence, comments, and an evaluator ID or pseudonym.
- **Versioned local storage:** `ResearchStore` persists annotations, manually
  captured tutor runs, and judge results in SQLite. Annotation revisions append
  a new ID/version rather than replacing earlier records. Runs record the case
  snapshot and condition information such as model/system label, version,
  prompt/protocol version, temperature, and optional seed.
- **Optional LLM judge:** On an explicit user action, the app can send the
  selected case to an OpenAI-compatible Chat Completions endpoint. The judge
  returns a structured score for each of the nine behavioural dimensions.
  Baseline labels, human evidence, and metric-reference labels are excluded from
  the judge prompt to reduce label leakage.
- **Evidence validation:** Judge evidence must be an exact, non-empty excerpt
  from supplied case text. Invalid or paraphrased quotes are rejected. Missing
  conversation history and audio evidence are treated as limitations; the text
  workflow cannot establish speech-recognition reliability without suitable
  audio/transcript evidence.
- **Dataset validation and exports:** Uploaded JSON can be an array or an
  object containing a `cases` array. Cases are schema-validated and duplicate
  test IDs rejected before activation. The dashboard exports case results,
  annotations, judge evaluations, and captured runs as CSV or JSON.
- **Streamlit dashboard:** `app.py` provides seven sections: Overview,
  Benchmark Analysis, Human vs LLM Judge, Case Explorer, Research Insights,
  Annotation Workspace, and Dataset Management. Views distinguish bundled
  labels from evaluator annotations and show unavailable states when reference
  data is absent.

### Important boundary

SarahEval records tutor runs supplied by a user; it does not call Sarah or
generate tutor responses. The bundled case scores and evidence are retained as
case labels, not retroactively represented as evaluator-attributed annotations.
The existing annotation form also does not have a dedicated field for whether a
correction was immediate or delayed. That timing distinction belongs in a
future annotation protocol or schema extension, not in a claim about current
functionality.

## 5. Evaluation Metrics

Human–judge comparisons are paired only when **source, case ID, response run,
and behavioural dimension** match. The implementation uses the latest human
annotation version for each evaluator and the latest judge evaluation for each
provider/model grouping. Insufficient-context ratings are excluded from
assessable comparisons.

| Metric | What it tells us | How to interpret it |
| --- | --- | --- |
| **Exact agreement** | The share of eligible paired ratings with identical 0–2 scores. | Intuitive agreement, but it does not distinguish a one-point from a two-point disagreement. |
| **Mean absolute error (MAE)** | The average absolute score difference on the ordinal 0–2 scale. | Summarises disagreement magnitude; it is not a correlation coefficient. |
| **Linearly weighted Cohen’s kappa** | Agreement beyond chance expectation, with partial credit for closer ordinal ratings. | A one-point disagreement is penalised less than a two-point disagreement. It can be undefined for degenerate score distributions. |
| **Confusion matrix** | Counts of paired human and judge scores. | The displayed matrix uses human scores as rows and judge scores as columns, making systematic over- or under-scoring easier to inspect. |
| **Dimension-wise agreement** | The agreement metrics and matched-pair count for each behaviour dimension. | Helps reveal that judge alignment may vary by task; small per-dimension samples remain unstable. |
| **Human inter-rater reliability** | Pairwise weighted kappa for distinct human evaluators rating the same source, case, run, and dimension. | Indicates consistency between raters; it does not show that either rater is correct. |
| **Repeated-run score consistency** | Same-rater exact score matches across runs recorded under the same condition. | Measures rating consistency across those runs, not text similarity or proof that the upstream model/settings were identical. |

Exact agreement, MAE, and the confusion matrix are withheld until at least two
assessable matched pairs exist; kappa is also withheld when insufficient or
degenerate. This two-pair threshold is a software guard against presenting a
single pair as a stable summary, **not** a claim that two pairs are enough for
reliable research inference. The repository does not calculate confidence
intervals or statistical significance. Results should always be reported with
their sample sizes and study limitations.

Agreement is not correlation. Correlation measures co-variation; two evaluators
can correlate while systematically assigning different scores. Agreement
metrics directly examine whether their ratings match, including the magnitude
and chance-adjusted pattern of disagreement.

The code also implements reference-grounded case metrics such as grammar error
recall, proactive intervention, self-correction recognition, repeated-error
intervention, pedagogical explanation quality, context retention, and feedback
alignment. These require the corresponding eligibility and reference labels.
When those annotations are absent, the metric is unavailable—not inferred from
the case’s general rubric score.

## 6. Human Evaluation Methodology

### What the current interface records

The implemented workflow captures the evaluator, case/source, optional run,
behavioural dimension, 0–2 score, assessability, failure category, evidence,
comments, timestamp, and annotation version. Optional case-level
`metric_annotations` can represent grammar-error spans and reference labels for
correction opportunities, self-correction, repeated errors, context retention,
and feedback alignment.

The current interface does **not** ask separate structured questions for error
occurrence, recognition, correction timing, correction accuracy, self-correction
acknowledgement, or conversational continuity on every annotation. Those are
proposed additions to the evaluation protocol below; they should not be
mistaken for fields already captured by the app.

### Proposed annotation guidance

For each interaction opportunity, independent raters should record:

1. Whether a learner error or self-correction occurred, with the exact evidence
   span and error category.
2. Whether the tutor recognised the issue, corrected it, or acknowledged the
   learner’s self-correction.
3. Correction timing: immediate, later in the same interaction/session, or not
   observed. “Not observed” should not be recoded as “never corrected” without
   reviewing the relevant session.
4. Correction accuracy and usefulness against a written rubric, including
   whether the explanation is appropriate for the learner’s proficiency.
5. Whether the intervention preserved conversational continuity or disrupted
   the learner’s turn.
6. Whether enough context is available to assess the event; insufficient
   context should remain unscored rather than become a failure score.

Raters should distinguish factual coding (what happened and when) from
judgement (whether the response was pedagogically appropriate). A rubric should
allow a justified delayed correction to score well when it matches the agreed
teaching policy.

## 7. How to Measure This Behaviour at Scale

The following is a **proposed protocol**, not an evaluation already conducted:

1. **Collect representative interactions** across learner proficiency,
   session stage, task type, and relevant correction preferences. Preserve the
   necessary conversation context and, where speech recognition is in scope,
   obtain an appropriate audio/transcript reference.
2. **Identify eligible opportunities** for grammar errors and self-corrections
   using a documented rubric. Record the exact learner span and why feedback
   would or would not be appropriate.
3. **Use independent evaluators.** Train raters on examples, blind them to one
   another’s labels and any judge output, and double-code the same opportunities
   so inter-rater reliability can be estimated.
4. **Record intervention timing** as immediate, delayed, or not observed,
   alongside recognition and acknowledgement. Define the observation window
   before coding.
5. **Assess quality, not just presence.** Score correction accuracy,
   pedagogical appropriateness, proficiency fit, and conversational continuity
   separately so a correction is not rewarded merely for occurring.
6. **Compare with the optional LLM judge** on the exact same case/run/dimension
   pairs. Keep the judge blind to human labels and inspect evidence and
   disagreement cases.
7. **Calculate agreement and disagreement metrics** with matched sample sizes.
   Adjudicate disagreements under a pre-specified process and report
   uncertainty; do not treat an LLM judge as ground truth.
8. **Analyse pre-specified slices** by proficiency, error category, correction
   policy, and timing. Avoid unsupported subgroup conclusions when a slice has
   too little data.

Preregistering the rubric, sampling approach, and analysis plan would help
separate genuine behavioural patterns from post-hoc interpretation.

## 8. Technical Architecture

```text
Bundled exploratory / synthetic JSON ─┐
Uploaded JSON ──> parser + Pydantic ──┴──> active cases ──> Streamlit views
                                                       ├──> reference metrics
                                                       ├──> human annotation UI
                                                       └──> explicit optional judge call
Human annotations / captured runs / validated judge results
                         └──> ResearchStore ──> local SQLite
Active cases + stored records ──> agreement / repeat metrics ──> dashboard
Dashboard data ──> CSV and JSON exports
```

| Layer | Repository implementation |
| --- | --- |
| **Frontend** | `app.py`: Streamlit filters, seven tabs, tables/charts, annotation forms, judge action, dataset upload, and downloads. |
| **Evaluation and metrics** | `src/evaluator.py` validates cases and aggregates 0–2 case labels; `src/metrics.py` calculates reference-dependent metrics; `src/agreement.py` pairs ratings and calculates agreement/repeat statistics. |
| **Data models** | `src/models.py` defines cases, rubric, dimensions, and optional metric labels; `src/research_models.py` defines annotation, run, and judge-record schemas. |
| **Storage** | `src/research_store.py` uses SQLite tables for versioned human annotations, tutor runs, and judge evaluations. The default database is local at `data/saraheval_research.sqlite3`. |
| **Dataset layer** | `src/datasets.py` parses JSON, validates cases through `src/evaluator.py`, and creates tabular case exports. |
| **LLM integration** | `src/judge.py` builds the case-only prompt, calls an OpenAI-compatible endpoint on request, validates structured output, and checks evidence excerpts. |
| **Tests** | `tests/` covers case and dataset validation, metric and agreement logic, evidence-constrained judge output, SQLite versioning/run storage, and a Streamlit UI workflow. |

The dashboard offers Research Insights and CSV/JSON downloads. The repository
does not currently implement a dedicated, generated research report.

## 9. Testing and Verification

The verified software checks for this repository were:

- **Pytest:** 41 tests passed.
- **Mypy:** no issues found in 16 source files.
- **Compile check:** `python -m compileall -q app.py src tests` passed.
- **Dependency consistency:** `python -m pip check` passed.
- **Browser verification:** all seven dashboard sections rendered; empty
  annotation/judge states were visible.
- **Isolated Streamlit smoke test:** the app started, returned HTTP 200 for its
  health and page endpoints, and loaded in the browser using a separate
  temporary SQLite database.

These are software quality checks. They do **not** establish that Sarah’s
behaviour has been statistically validated, nor do they provide a product
performance result.

## 10. Limitations and Future Work

- The nine exploratory cases are limited observations, not a representative
  sample and not independent verification of Sarah’s behaviour.
- The 23 synthetic cases are authored test scenarios. They exercise the
  evaluation workflow; they are not real users, Sarah responses, or evidence of
  tutor capability.
- More independent human annotations, a trained rubric, and adjudication are
  needed before interpreting evaluator agreement or behaviour rates.
- LLM judge outputs are another evaluator’s ratings, not ground truth. They
  require comparison with human annotations and case-level review.
- A larger controlled evaluation with planned sampling, repeated trials, and
  suitable audio/transcript evidence is needed before product-wide conclusions.
- The current annotation workflow does not capture correction timing as a
  structured field, and the project has no dedicated research-report generator.

Practical next steps are to extend the annotation schema with event-level error
and self-repair labels, timing and correction-quality fields; write and pilot a
rater handbook; collect blinded double annotations; add uncertainty intervals
and appropriate sample-size planning; and validate the judge on held-out human
ratings before relying on it for analysis. Any change should preserve the
separation between exploratory observations and synthetic cases.

## 11. Why This Project Matters to Stimuler

SarahEval demonstrates a way to turn qualitative product observations into
testable evaluation questions without treating a small set of anecdotes as a
verdict. It connects behavioural details—such as when a correction occurs,
whether a self-repair is recognised, and whether feedback disrupts flow—to
explicit annotation criteria and measurable outcomes.

The project also reflects several practical evaluation principles: preserve
provenance, separate synthetic from observed evidence, require evidence for
ratings, compare evaluators on matched cases, inspect disagreement rather than
hide it, and display sample-size limitations. Its focus on the trade-off
between useful instruction and conversational fluency is directly relevant to
AI tutoring, where both learner experience and learning support matter.

This is an evaluation prototype, not a tutor implementation. Its value is in
making behavioural questions clearer, reviewable, and progressively testable;
the observations and software checks presented here should not be overstated
as evidence of Sarah’s overall performance.
