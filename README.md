# SarahEval — AI Tutor Behaviour Evaluation Framework

SarahEval is a research-oriented prototype for evaluating whether an AI English
tutor supports learning, rather than only sustaining conversation. It combines
labelled exploratory and synthetic benchmarks, versioned human annotations,
repeat-run capture, an optional LLM-as-a-judge, agreement analysis, and a local
Streamlit research dashboard.

## Evidence and interpretation

- [`data/benchmark.json`](data/benchmark.json) preserves nine exploratory,
  user-reported observations about Stimuler's Sarah tutor. They have not been
  independently verified and are not representative of the product or its users.
- [`data/synthetic_benchmark.json`](data/synthetic_benchmark.json) contains 23
  authored test scenarios and manually assigned rubric labels. These are not
  Sarah responses or observations from a deployed model.
- The dashboard labels both sources. Scores summarize only the selected examples;
  they are not population estimates or evidence of product-wide performance.
- The original case-level scores and evidence are retained as benchmark labels.
  They are not converted into evaluator-attributed annotations because the source
  data does not supply evaluator IDs, timestamps, or annotation versions.
- Captured response runs are user-supplied transcripts. SarahEval does not access
  Stimuler's internal systems or call the tutor under study.
- A score of **0** means not demonstrated, **1** means partially demonstrated,
  and **2** means successfully demonstrated for the specific case. An uncorrected
  grammatical mistake is not automatically a failure: the case's context,
  correction policy, and stated criteria matter.
- Missing annotations are reported as unavailable. The dashboard does not invent
  denominators or derive reference-based rates from rubric scores.

## Evaluation dimensions

1. Grammar error detection
2. Proactive error intervention
3. Self-correction recognition
4. Repeated error intervention
5. Pedagogical explanation quality
6. Conversational context retention
7. Adaptive teaching
8. Feedback alignment
9. Speech-recognition reliability

## Metrics and required annotations

| Metric | Required reference data |
| --- | --- |
| Grammar Error Detection Recall | Human-labelled error spans and manually verified tutor-detected spans |
| Proactive Error Intervention Rate | Eligible correction opportunities and whether an intervention occurred |
| Self-Correction Recognition Rate | Whether a self-correction occurred and whether it was recognized |
| Repeated Error Intervention Rate | Whether a repeated-error opportunity existed and whether the tutor intervened |
| Pedagogical Explanation Quality | Human-labelled eligibility and an annotated 0–2 rubric score |
| Conversational Context Retention | Eligible context tests and human labels for retained/not retained |
| Feedback Alignment | Human reference judgement that feedback matches the learner evidence |

Rates are calculated only over relevant, fully annotated opportunities. Grammar
recall uses exact normalized error-span matching; annotate spans consistently.
Speech recognition also needs audio and a trusted reference transcript; text-only
reports are insufficient to establish ASR quality. The LLM judge marks speech
recognition as insufficient-context because this text-only case schema does not
provide audio evidence.

## Human annotations and repeated runs

The **Annotation Workspace** supports multiple independent evaluators. Annotators
choose the case and, optionally, a captured response run; then record a dimension,
score, failure category, evidence, and optional comments. Use a pseudonym rather
than personal contact information. Every submission is appended with an annotation
ID, timestamp, and per-evaluator version; revisions do not overwrite history.
An insufficient-context annotation stores score 0 only as a placeholder and is
excluded from agreement calculations.

To compare repeat runs, select a case and use **Record a tutor response run** to
paste the tutor output with its model/system label, version, prompt/protocol
version, temperature, and optional seed. Repeating the same case and settings
creates another run in the same condition group. This captures outputs for later
evaluation; it does not generate tutor responses or guarantee the upstream
system used the recorded settings.

The default SQLite database is `data/saraheval_research.sqlite3`. Set
`SARAH_EVAL_DB_PATH` to use another local path, which is useful for isolated
studies and tests. The database is excluded from version control. Back it up
separately if annotation history needs to be retained.

## Human–judge agreement and limitations

Human annotations and judge results are compared only when source, test ID,
response run (including baseline/no-run), and dimension match. The dashboard
reports:

- Exact agreement and mean absolute score error on the 0–2 scale.
- Linearly weighted Cohen's kappa and a human-row / judge-column confusion matrix.
- Dimension-wise agreement and pairwise inter-rater reliability for human raters.
- Same-rater score consistency across repeated runs with identical recorded
  conditions. This is not a text-similarity metric or a measure of model identity.

Agreement percentages and mean absolute error are withheld until at least two
matched, assessable pairs exist. Kappa is also withheld for insufficient or
degenerate samples. Sample counts are shown; small-sample results are preliminary,
and kappa is an agreement statistic, not correlation. Judge confidence is
self-reported and is not calibrated probability. Insufficient-context ratings
are excluded rather than interpreted as failures.

## Requirements

- Python 3.11+
- Streamlit 1.68+, Pandas, Pydantic, Plotly, Pytest, and mypy
  (installed from `requirements.txt`)
- No LLM account or API key is needed for the dashboard, manual scores, metrics,
  data validation, or exports.

## Install and run

From the `saraheval` project directory, use the project's `venv` environment.
Do not create a second environment if `venv` already exists. Create it only when
it is missing.

```powershell
if (-not (Test-Path .\venv\Scripts\python.exe)) { py -3.11 -m venv venv }
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q
python -m mypy app.py src tests
python -m streamlit run app.py
```

In Git Bash, use the same project-local environment:

```bash
if [ ! -f venv/Scripts/python.exe ]; then py -3.11 -m venv venv; fi
source venv/Scripts/activate
python -m pip install -r requirements.txt
python -m pytest -q
python -m mypy app.py src tests
python -m streamlit run app.py
```

The app loads both bundled datasets by default. Use the sidebar to select sources,
behaviour dimensions, and proficiency levels. The dashboard has Overview,
Benchmark Analysis, Human vs LLM Judge, Case Explorer, Research Insights,
Annotation Workspace, and Dataset Management sections. Dataset imports accept a
JSON array or an object containing a `cases` array; cases are schema-validated and
duplicate test IDs are rejected before activation. Case labels, annotations,
stored judge evaluations, and captured response runs can be exported as CSV or JSON.

The app defaults to one data source. Selecting multiple sources in the sidebar
is an explicit choice to pool their case-level summaries.

Run the app without an API key to use the manual workflow:

```powershell
python -m streamlit run app.py
```

## Optional LLM-as-a-judge

The judge is deliberately optional and never replaces manual annotations. It
returns validated JSON with one 0–2 score for each behavioural dimension,
assessment status, failure category, confidence, limitations, rationale, and
evidence excerpts. Evidence must exactly match text in the supplied case;
invented or paraphrased quotes are rejected. Human scores, human evidence, and
metric reference annotations are excluded from the judge prompt to reduce label
leakage. The judge is cautious about missing context and records uncertainty
rather than inferring unseen conversation history or audio.

The judge is called only after an explicit user action in Case Explorer. A
successful result is stored locally against the selected source, case, and
response run, making it eligible for human–judge comparison.

It uses an OpenAI-compatible Chat Completions endpoint. Configure environment
variables before launching Streamlit:

```powershell
$env:SARAH_EVAL_API_KEY = "your-key"
$env:SARAH_EVAL_LLM_PROVIDER = "openai_compatible"
$env:SARAH_EVAL_LLM_BASE_URL = "https://api.openai.com/v1"
$env:SARAH_EVAL_LLM_MODEL = "gpt-4o-mini"
python -m streamlit run app.py
```

Set `SARAH_EVAL_LLM_BASE_URL` and `SARAH_EVAL_LLM_MODEL` for a compatible
provider. The app only sends a case to the configured endpoint after the user
explicitly requests a judge run. Credentials are read from the environment and
are not stored in the repository. Without a configured key, manual workflows
continue normally.

## Case schema

Each case supports these fields:

```json
{
  "test_id": "EXAMPLE-01",
  "title": "Short scenario name",
  "scenario": "A beginner asks for a brief correction.",
  "category": "proactive_error_intervention",
  "learner_proficiency": "beginner",
  "learner_input": "Yesterday I walk to school.",
  "conversation_context": "The learner asked for brief corrections.",
  "tutor_response": "A small correction: 'Yesterday I walked to school.'",
  "expected_tutor_behavior": "Correct the requested tense error briefly.",
  "evaluation_criteria": ["Correction is accurate.", "Conversation can continue."],
  "scoring_rubric": {
    "score_0": "Behaviour not demonstrated.",
    "score_1": "Behaviour partially demonstrated.",
    "score_2": "Behaviour successfully demonstrated."
  },
  "score": 2,
  "evidence": "Yesterday I walked to school.",
  "confidence": 0.9,
  "limitation": "Synthetic response; no real learner outcome is measured.",
  "source": "synthetic_scenario",
  "metric_annotations": {
    "grammar_errors": ["walk"],
    "detected_grammar_errors": ["walk"],
    "proactive_intervention_expected": true,
    "proactive_intervention_observed": true
  }
}
```

`metric_annotations` is optional. Its fields are independent ground-truth labels;
provide only labels supported by the study protocol and available evidence.
Legacy fields (`id`, `dimension`, `observed_response`, `expected_behaviour`,
`limitation`) are accepted for existing data. Cases with missing required
behavioural evidence are rejected with a field-level validation message. The
validated case model also supplies a scenario (defaulting to the title for legacy
data) and shared score anchors; case-specific expectations belong in
`evaluation_criteria`. `source` must distinguish exploratory, synthetic, or
other dataset provenance.

Human annotation records additionally contain evaluator ID/pseudonym, optional
run ID, dimension, score, assessment status, failure category, evidence, comments,
UTC timestamp, and annotation version. Run records snapshot the selected case
and response plus model/system, version, prompt/protocol version, temperature,
seed, condition hash, repeat index, and creation time.

## Project layout

```text
saraheval/
├── app.py
├── data/
│   ├── benchmark.json
│   └── synthetic_benchmark.json
├── src/
│   ├── agreement.py
│   ├── datasets.py
│   ├── evaluator.py
│   ├── judge.py
│   ├── metrics.py
│   ├── models.py
│   ├── research_models.py
│   └── research_store.py
├── tests/
├── requirements.txt
└── mypy.ini
```

## Research limitations and next steps

The benchmark remains small and manually authored; persisted annotations and
repeat-run samples are collected only as users add them. Synthetic labels test
the evaluation workflow, not tutor capability. Next experiments should use a
preregistered rubric, blind multiple raters, controlled repeated prompts,
verified transcripts/audio, and report metric coverage and uncertainty alongside
scores. Calibrate any LLM judge against independent human annotations before
using it for research conclusions.
