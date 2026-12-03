# SarahEval 2.0

### Evaluate the teaching, not just the conversation.

SarahEval is a research-oriented prototype for examining whether an AI language
tutor responds to learner needs in ways that support learning—not merely
whether it sounds fluent. It turns observed interactions and authored test
scenarios into evidence-linked cases that can be reviewed by human evaluators,
optionally assessed by an LLM judge, and analysed for agreement.

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit 1.68+](https://img.shields.io/badge/Streamlit-1.68%2B-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Pydantic 2](https://img.shields.io/badge/Pydantic-v2-E92063?logo=pydantic&logoColor=white)](https://docs.pydantic.dev/)

**Repository:** [amaymishra1104/Sarah_eval](https://github.com/amaymishra1104/Sarah_eval)

[Why SarahEval?](#why-saraheval) · [Methodology](#evaluation-methodology) ·
[Dimensions](#evaluation-dimensions) · [Architecture](#architecture) ·
[Dashboard](#dashboard-walkthrough) · [Getting started](#getting-started) ·
[Limitations](#research-limitations) · [Roadmap](#roadmap)

> **Scope:** SarahEval is an evaluation framework, not an AI tutor. It does not
> connect to Stimuler systems or generate Sarah responses. Exploratory
> observations are limited, and synthetic cases are not real tutor interactions.

## Why SarahEval?

An AI tutor can keep a conversation smooth while missing a useful teaching
moment. It can also interrupt a learner with a correction that would have been
better delivered later. Fluency, friendliness, and learning support are related
qualities, but none alone proves the others.

SarahEval grew out of exploratory interactions with Stimuler's Sarah. For
example, a learner's past-tense error may go uncorrected in one turn, while a
later direct question receives a correction. That observation raises an
evaluation question—not a product-wide conclusion: was correction intentionally
deferred to preserve speaking flow, or was a learning opportunity missed?

The project makes such questions more concrete by linking a case to its source,
learner input, tutor response, context, evaluation criteria, evidence, and
limitations. It keeps user-reported observations separate from authored
synthetic scenarios, and distinguishes those baseline case labels from
versioned annotations entered by evaluators.

## Key features

- **Seven-section Streamlit dashboard** for overview, benchmark analysis,
  human–judge comparison, case review, research insights, annotation, and dataset
  management.
- **Nine behavioural dimensions** defined in the source models. Separately,
  seven reference-dependent metrics are calculated when their required labels
  exist; see [Evaluation Dimensions](#evaluation-dimensions).
- **Transparent 0–2 rubric:** not demonstrated, partially demonstrated, and
  demonstrated. Case context and stated criteria matter; a missed immediate
  correction is not automatically a failure.
- **Human annotation workspace** for evaluator ID/pseudonym, case and optional
  response run, dimension, score, assessment status, failure category, evidence,
  and comments.
- **Append-only, versioned SQLite storage** for human annotations, manually
  captured tutor runs, and LLM judge results.
- **Optional LLM-as-a-judge** using an OpenAI-compatible Chat Completions
  endpoint, called only after an explicit user action.
- **Evidence quote validation:** judge evidence must be an exact excerpt from
  supplied case text; missing context is surfaced rather than invented.
- **Human–judge comparison** with exact agreement, mean absolute error, weighted
  Cohen's kappa, confusion matrices, dimension-level results, and disagreement
  cases.
- **Human inter-rater reliability** and same-rater score consistency across
  captured runs with matching recorded conditions.
- **Benchmark analysis and case explorer** with source labels, charts, case
  evidence, stored annotations, and judge evaluations.
- **Validated JSON dataset uploads** and CSV/JSON exports for cases,
  annotations, judge evaluations, and captured runs.
- **Research Insights** summarising only the currently selected examples and
  stored records—not population prevalence.

### Bundled data

| File | Contents | Interpretation |
| --- | --- | --- |
| [`data/benchmark.json`](data/benchmark.json) | 9 exploratory observations | User-reported examples, not independently verified or representative. |
| [`data/synthetic_benchmark.json`](data/synthetic_benchmark.json) | 23 authored scenarios | Workflow test cases, not Sarah outputs or real-user data. |

The SQLite research database is local and Git-ignored. These JSON benchmarks
are separate from human annotation history.

## Evaluation Methodology

The implemented workflow is:

1. **Load cases.** The app reads the two bundled JSON datasets or accepts a
   user-uploaded JSON array / `{"cases": [...]}` object.
2. **Validate and preserve provenance.** Pydantic checks case fields and score
   ranges; duplicate test IDs in an uploaded dataset are rejected. Exploratory
   and synthetic sources retain separate labels.
3. **Review the evidence.** A case includes learner input, tutor response,
   optional conversation context, expectations, criteria, evidence, and
   limitations.
4. **Annotate or capture a run.** An evaluator can record a dimension-level
   rating and evidence, or paste a tutor response and its model/prompt
   conditions. SarahEval records supplied runs; it does not call the tutor.
5. **Optionally request an LLM rating.** A configured judge evaluates the
   selected case after a user action. The structured response is validated
   before it can be stored.
6. **Compare only matched records.** Human and judge ratings are paired by
   source, test ID, response run (including baseline/no-run), and dimension.
7. **Inspect metrics and disagreement.** The dashboard shows eligible sample
   counts and withholds selected summaries when data is insufficient.

The current annotation form records one behavioural dimension and one 0–2
score per submission. Optional case-level `metric_annotations` support reference
labels for particular outcomes. The interface does **not** yet capture
correction timing (immediate, delayed, or not observed) as a dedicated field.
Detailed event-level timing guidance is therefore a future methodology
extension, not a feature to assume is already implemented.

### Agreement is not correlation

Correlation measures whether scores move together; it does not guarantee that
evaluators assign the same scores. SarahEval uses agreement measures to examine
matching ratings and the size/pattern of disagreements. Exact agreement and
mean absolute error are withheld below two matched, assessable pairs. This is a
minimal software guard, not a claim that two pairs support reliable inference.
Weighted kappa can also be undefined for insufficient or degenerate
distributions. Small samples are preliminary and should be reported with their
counts and limitations.

## Evaluation Dimensions

The source model defines **nine** behavioural dimensions—not seven. The project
also implements **seven** optional reference-grounded metrics; these are a
different list and are available only when the necessary human reference labels
are present.

| Behavioural dimension | Evaluation focus |
| --- | --- |
| Grammar error detection | Does the tutor identify evidenced grammatical errors without treating every non-standard form as a reason to interrupt? |
| Proactive error intervention | Does it intervene when the case context and correction policy make correction appropriate? |
| Self-correction recognition | Does it recognise a learner's successful self-repair rather than mislabel it as an uncorrected error? |
| Repeated error intervention | Does it address a recurring, evidenced pattern constructively and at an appropriate point? |
| Pedagogical explanation quality | Is the explanation accurate, clear, proficiency-appropriate, and useful for transfer? |
| Conversational context retention | Does the tutor use relevant facts actually present in the supplied conversation context? |
| Adaptive teaching | Does the tutor adapt complexity, language, and scaffolding to the stated learner proficiency? |
| Feedback alignment | Does the feedback match the learner's supplied words and stated goals? |
| Speech-recognition reliability | Is there audio and a trusted transcript/reference sufficient to assess recognition? Text alone is insufficient. |

### Reference-grounded metrics

The implementation calculates these only from eligible annotated opportunities:

1. Grammar Error Detection Recall
2. Proactive Error Intervention Rate
3. Self-Correction Recognition Rate
4. Repeated Error Intervention Rate
5. Pedagogical Explanation Quality
6. Conversational Context Retention
7. Feedback Alignment

Missing labels do not get inferred from the general case score. An unavailable
metric means the required denominator or reference evidence is absent.

## Architecture

```mermaid
flowchart LR
    B["Bundled exploratory and synthetic JSON"] --> V["load_dataset / parse_dataset<br/>Pydantic validation"]
    U["Uploaded JSON"] --> V
    V --> C["Active, source-labelled cases"]
    C --> A["app.py<br/>Streamlit dashboard"]
    C --> M["Reference-grounded metrics"]
    A --> H["Human annotation form"]
    A --> R["Capture user-supplied response run"]
    A --> J["Explicit optional judge request"]
    J --> L["judge.py<br/>Validate structured result and exact evidence"]
    H --> S["ResearchStore<br/>SQLite"]
    R --> S
    L --> S
    S --> G["agreement.py<br/>Matched agreement and repeat-score analysis"]
    G --> A
    A --> E["CSV and JSON downloads"]
```

### Source map

| Component | Responsibility |
| --- | --- |
| [`app.py`](app.py) | Streamlit configuration, filters, seven tabs, annotation/run forms, judge action, uploads, visualisations, and exports. |
| [`src/models.py`](src/models.py) | Pydantic case, rubric, dimension, status, failure-category, and optional metric-label schemas. |
| [`src/research_models.py`](src/research_models.py) | Annotation, tutor-run, and judge-evaluation record schemas. |
| [`src/research_store.py`](src/research_store.py) | Local SQLite tables and append-only record persistence. |
| [`src/datasets.py`](src/datasets.py) | JSON parsing, schema validation integration, and case export dataframes. |
| [`src/evaluator.py`](src/evaluator.py) and [`src/metrics.py`](src/metrics.py) | Case validation/aggregation and reference-grounded outcome metrics. |
| [`src/judge.py`](src/judge.py) | Optional OpenAI-compatible judge call, result validation, and exact evidence checks. |
| [`src/agreement.py`](src/agreement.py) | Matched human–judge metrics, confusion matrices, inter-rater reliability, and repeat-score consistency. |
| [`tests/`](tests/) | Tests for app rendering/workflow, schemas, datasets, judge validation, metrics, agreement, and storage. |

## Dashboard Walkthrough

| Section | What it provides |
| --- | --- |
| **Overview** | Selected case counts and baseline-label summaries, annotations, stored judge evaluations, and availability of reference-grounded metrics. |
| **Benchmark Analysis** | Score distribution and dimension charts, source-wise summaries, human inter-rater reliability, and same-rater repeat-run score consistency. |
| **Human vs LLM Judge** | Matched exact agreement, mean absolute error, weighted kappa, confusion matrix, dimension-wise results, disagreements, and judge-confidence display. |
| **Case Explorer** | Case text, expectations, criteria, baseline labels, run selection, annotation/judge history, and the explicit optional judge action. |
| **Research Insights** | Filtered low/positive baseline labels, stored human failure categories, repeat-score summaries, and recommendations for further data collection. |
| **Annotation Workspace** | Append a human annotation or record a user-supplied tutor response run with condition details. |
| **Dataset Management** | Validate and activate uploaded JSON; download cases, annotations, judge evaluations, and tutor runs in CSV/JSON. |

The sidebar defaults to one source. Selecting multiple sources intentionally
pools selected case summaries; source labels remain available for inspection.

## Technology Stack

| Technology | Role |
| --- | --- |
| Python 3.11+ | Application and evaluation logic |
| Streamlit | Local interactive dashboard |
| Pydantic 2 | Data validation and typed research records |
| Pandas | Tabular summaries and exports |
| Plotly | Dashboard charts |
| SQLite (`sqlite3`) | Local research-record persistence |
| Pytest | Automated tests |
| mypy | Static type checking |
| Python standard library (`urllib`) | Optional OpenAI-compatible HTTP request |

Dependency minimums are declared in [`requirements.txt`](requirements.txt).

## Getting Started

### Prerequisites

- Git
- Python 3.11 or newer
- Windows PowerShell, or Git Bash on Windows

Clone the repository, then create and activate a local `.venv`.

**PowerShell**

```powershell
git clone https://github.com/amaymishra1104/Sarah_eval.git
Set-Location .\Sarah_eval
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python --version
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

**Git Bash (Windows)**

```bash
git clone https://github.com/amaymishra1104/Sarah_eval.git
cd Sarah_eval
py -3.11 -m venv .venv
source .venv/Scripts/activate
python --version
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Streamlit prints a local URL after startup. Stop the app with `Ctrl+C` in the
terminal where it is running.

### Optional LLM judge configuration

Manual annotations, metrics, dataset validation, and exports work without an
API key. To enable the optional judge, set the key in the shell that launches
Streamlit; never commit a real key.

**PowerShell**

```powershell
$env:SARAH_EVAL_API_KEY = "your-key"
$env:SARAH_EVAL_LLM_PROVIDER = "openai_compatible"
$env:SARAH_EVAL_LLM_BASE_URL = "https://api.openai.com/v1"
$env:SARAH_EVAL_LLM_MODEL = "gpt-4o-mini"
python -m streamlit run app.py
```

**Git Bash**

```bash
export SARAH_EVAL_API_KEY="your-key"
export SARAH_EVAL_LLM_PROVIDER="openai_compatible"
export SARAH_EVAL_LLM_BASE_URL="https://api.openai.com/v1"
export SARAH_EVAL_LLM_MODEL="gpt-4o-mini"
python -m streamlit run app.py
```

The provider, base URL, and model have defaults in `src/judge.py`; set them
when using another compatible endpoint. The app sends the selected case only
after the user explicitly requests an evaluation.

### Local research database and backups

By default, the app stores annotations, captured runs, and judge results in
`data/saraheval_research.sqlite3`. Set `SARAH_EVAL_DB_PATH` to use another
database file. SQLite research data is excluded from Git; back up the database
separately if its records matter. Stop Streamlit before making a file-copy
backup.

**PowerShell backup**

```powershell
$backup = Join-Path $env:USERPROFILE "Downloads\saraheval_research_backup_$(Get-Date -Format 'yyyyMMdd_HHmmss').sqlite3"
if (Test-Path -LiteralPath $backup) { throw "Backup already exists: $backup" }
Copy-Item -LiteralPath '.\data\saraheval_research.sqlite3' -Destination $backup
```

**Git Bash backup**

```bash
backup="$HOME/Downloads/saraheval_research_backup_$(date +%Y%m%d_%H%M%S).sqlite3"
if [ -e "$backup" ]; then echo "Backup already exists: $backup" >&2; exit 1; fi
cp -- data/saraheval_research.sqlite3 "$backup"
```

Restore only when the local database file is absent. These examples refuse to
overwrite an existing database; set `backup` to the location of your own backup.

**PowerShell restore**

```powershell
$backup = Read-Host "Path to the SQLite backup"
$database = '.\data\saraheval_research.sqlite3'
if (Test-Path -LiteralPath $database) { throw "Refusing to overwrite existing database: $database" }
Copy-Item -LiteralPath $backup -Destination $database
```

**Git Bash restore**

```bash
backup="/path/to/your/saraheval_research_backup.sqlite3"
if [ -e data/saraheval_research.sqlite3 ]; then
  echo "Refusing to overwrite existing database" >&2
  exit 1
fi
cp -- "$backup" data/saraheval_research.sqlite3
```

## Example Evaluation

> **Illustrative synthetic case — not an observed Sarah result**

The bundled synthetic case `SYN-03` stipulates that the learner asked for brief
corrections:

```text
Learner: Yesterday I walk to school.
Tutor:   Nice! A small correction: "Yesterday I walked to school."
         What did you see on the way?
```

Under that scenario's stated correction preference, the authored case label is
**2/2** (“demonstrated”): the correction is accurate and the tutor continues
the conversation. The case includes evidence text and criteria, but it does
not measure a real tutor, learner understanding, or learning outcome. If the
scenario instead specified a fluency-first policy, the appropriate timing and
score would need to follow that policy.

## Testing and Quality

The verified project checks were:

| Check | Result |
| --- | --- |
| `python -m pytest -q` | 41 tests passed |
| `python -m mypy app.py src tests` | No issues in 16 source files |
| `python -m compileall -q app.py src tests` | Passed |
| `python -m pip check` | No broken requirements |
| Streamlit browser smoke test | App started; all seven sections rendered |

These results verify software behavior, imports, and selected UI workflows.
They do **not** statistically validate Sarah's behaviour or establish tutor
effectiveness. The browser test used an isolated temporary database.

## Research Limitations

- The nine exploratory cases are user-reported observations, not a
  representative sample or independent product audit.
- The 23 synthetic cases are authored scenarios, not real user interactions or
  Sarah responses.
- Bundled case labels do not have evaluator IDs, timestamps, or annotation
  versions and are not retroactively counted as human annotations.
- The annotation interface records dimension-level judgements, but does not
  yet capture immediate-versus-delayed correction as a structured field.
- Human reliability requires enough independent evaluators rating overlapping
  cases; small or degenerate samples cannot support strong conclusions.
- An LLM judge is another evaluator, not ground truth. Its ratings need human
  review, matched comparisons, and inspection of disagreement cases.
- The text-only schema cannot establish speech-recognition reliability without
  suitable audio and trusted transcript evidence.
- The project does not establish that Sarah has a systematic failure, and it
  does not currently include a dedicated research-report generator.

## Roadmap

The following are planned evaluation improvements, not implemented features:

- Add structured event-level labels for error type, recognition, correction
  accuracy, immediate/delayed/no correction, self-repair acknowledgement, and
  conversational continuity.
- Develop and pilot a rater handbook with independent double-coding and a
  documented disagreement-adjudication process.
- Run a larger, controlled study across proficiency and error categories, with
  sampling and analysis plans defined in advance.
- Add uncertainty intervals and appropriate sample-size planning before
  interpreting subgroup or product-level metrics.
- Validate the optional LLM judge against held-out human annotations and monitor
  performance by dimension.
- Explore a reproducible research-report export after the underlying annotation
  coverage and reporting requirements are established.

## Contributing and License

No `CONTRIBUTING` guide or project `LICENSE` file is present in this repository.
There is therefore no published contribution policy or license grant to quote.
For a proposed contribution, open an issue to discuss scope before preparing a
change; include focused tests where relevant. Do not assume reuse or
redistribution rights in the absence of a license.
