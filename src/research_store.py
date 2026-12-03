"""Local SQLite persistence for versioned annotations, tutor runs, and judge results."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

from src.judge import JudgeResult
from src.models import EvaluationCase
from src.research_models import (
    AnnotationDraft,
    EvaluationRun,
    HumanAnnotation,
    JudgeEvaluationRecord,
    build_condition_id,
    new_record_id,
    utc_now,
)


class ResearchStore:
    """Append-only local research records backed by SQLite."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=10)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        with closing(self._connect()) as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS human_annotations (
                    annotation_id TEXT PRIMARY KEY,
                    test_id TEXT NOT NULL,
                    source TEXT NOT NULL,
                    evaluator_id TEXT NOT NULL,
                    run_id TEXT,
                    dimension TEXT NOT NULL,
                    annotation_version INTEGER NOT NULL,
                    annotated_at TEXT NOT NULL,
                    record_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_annotations_case
                    ON human_annotations (source, test_id, run_id, dimension);
                CREATE TABLE IF NOT EXISTS tutor_runs (
                    run_id TEXT PRIMARY KEY,
                    test_id TEXT NOT NULL,
                    source TEXT NOT NULL,
                    condition_id TEXT NOT NULL,
                    repeat_index INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    record_json TEXT NOT NULL,
                    UNIQUE (source, test_id, condition_id, repeat_index)
                );
                CREATE INDEX IF NOT EXISTS idx_runs_case
                    ON tutor_runs (source, test_id, created_at);
                CREATE TABLE IF NOT EXISTS judge_evaluations (
                    evaluation_id TEXT PRIMARY KEY,
                    test_id TEXT NOT NULL,
                    source TEXT NOT NULL,
                    run_id TEXT,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    evaluated_at TEXT NOT NULL,
                    record_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_judge_case
                    ON judge_evaluations (source, test_id, run_id, evaluated_at);
                """
            )

    def add_annotation(
        self,
        draft: AnnotationDraft,
        case: EvaluationCase,
    ) -> HumanAnnotation:
        if draft.test_id != case.test_id or draft.source != case.source:
            raise ValueError("Annotation test_id and source must match the selected case.")
        if draft.run_id is not None:
            run = self.get_run(draft.run_id)
            if run is None:
                raise ValueError(f"Tutor run {draft.run_id!r} does not exist.")
            if run.test_id != draft.test_id or run.source != draft.source:
                raise ValueError("Annotation run must belong to the selected case and source.")

        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            with connection:
                version_row = connection.execute(
                    """
                    SELECT MAX(annotation_version) AS latest_version
                    FROM human_annotations
                    WHERE test_id = ? AND source = ? AND evaluator_id = ?
                      AND COALESCE(run_id, '') = ? AND dimension = ?
                    """,
                    (
                        draft.test_id,
                        draft.source,
                        draft.evaluator_id,
                        draft.run_id or "",
                        draft.dimension.value,
                    ),
                ).fetchone()
                annotation = HumanAnnotation(
                    **draft.model_dump(mode="python"),
                    annotation_id=new_record_id(),
                    annotated_at=utc_now(),
                    annotation_version=(version_row["latest_version"] or 0) + 1,
                )
                connection.execute(
                    """
                    INSERT INTO human_annotations
                        (annotation_id, test_id, source, evaluator_id, run_id, dimension,
                         annotation_version, annotated_at, record_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        annotation.annotation_id,
                        annotation.test_id,
                        annotation.source,
                        annotation.evaluator_id,
                        annotation.run_id,
                        annotation.dimension.value,
                        annotation.annotation_version,
                        annotation.annotated_at.isoformat(),
                        annotation.model_dump_json(),
                    ),
                )
            return annotation

    def record_run(
        self,
        case: EvaluationCase,
        *,
        tutor_response: str,
        model_name: str,
        model_version: str,
        prompt_version: str,
        temperature: float,
        seed: int | None,
    ) -> EvaluationRun:
        condition_id = build_condition_id(
            case,
            model_name=model_name,
            model_version=model_version,
            prompt_version=prompt_version,
            temperature=temperature,
            seed=seed,
        )
        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            with connection:
                repeat_row = connection.execute(
                    """
                    SELECT MAX(repeat_index) AS latest_repeat
                    FROM tutor_runs
                    WHERE test_id = ? AND source = ? AND condition_id = ?
                    """,
                    (case.test_id, case.source, condition_id),
                ).fetchone()
                run = EvaluationRun(
                    run_id=new_record_id(),
                    test_id=case.test_id,
                    source=case.source,
                    repeat_index=(repeat_row["latest_repeat"] or 0) + 1,
                    condition_id=condition_id,
                    model_name=model_name,
                    model_version=model_version,
                    prompt_version=prompt_version,
                    temperature=temperature,
                    seed=seed,
                    tutor_response=tutor_response,
                    case_snapshot=case,
                    created_at=utc_now(),
                )
                connection.execute(
                    """
                    INSERT INTO tutor_runs
                        (run_id, test_id, source, condition_id, repeat_index, created_at,
                         record_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        run.run_id,
                        run.test_id,
                        run.source,
                        run.condition_id,
                        run.repeat_index,
                        run.created_at.isoformat(),
                        run.model_dump_json(),
                    ),
                )
            return run

    def save_judge_evaluation(
        self,
        case: EvaluationCase,
        result: JudgeResult,
        *,
        provider: str,
        model: str,
        run_id: str | None = None,
    ) -> JudgeEvaluationRecord:
        if result.test_id != case.test_id:
            raise ValueError("Judge result must belong to the selected test case.")
        if run_id is not None:
            run = self.get_run(run_id)
            if run is None:
                raise ValueError(f"Tutor run {run_id!r} does not exist.")
            if run.test_id != case.test_id or run.source != case.source:
                raise ValueError("Judge run must belong to the selected case and source.")
            if run.tutor_response != case.tutor_response:
                raise ValueError("Judge case response must match the selected tutor run.")

        record = JudgeEvaluationRecord(
            evaluation_id=new_record_id(),
            test_id=case.test_id,
            source=case.source,
            run_id=run_id,
            provider=provider,
            model=model,
            evaluated_at=utc_now(),
            result=result,
        )
        with closing(self._connect()) as connection:
            with connection:
                connection.execute(
                    """
                    INSERT INTO judge_evaluations
                        (evaluation_id, test_id, source, run_id, provider, model,
                         evaluated_at, record_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        record.evaluation_id,
                        record.test_id,
                        record.source,
                        record.run_id,
                        record.provider,
                        record.model,
                        record.evaluated_at.isoformat(),
                        record.model_dump_json(),
                    ),
                )
        return record

    def get_run(self, run_id: str) -> EvaluationRun | None:
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT record_json FROM tutor_runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
        return EvaluationRun.model_validate_json(row["record_json"]) if row else None

    def list_runs(
        self,
        *,
        test_id: str | None = None,
        source: str | None = None,
    ) -> list[EvaluationRun]:
        query = "SELECT record_json FROM tutor_runs"
        clauses: list[str] = []
        parameters: list[str] = []
        if test_id is not None:
            clauses.append("test_id = ?")
            parameters.append(test_id)
        if source is not None:
            clauses.append("source = ?")
            parameters.append(source)
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY created_at, repeat_index"
        with closing(self._connect()) as connection:
            rows = connection.execute(query, parameters).fetchall()
        return [EvaluationRun.model_validate_json(row["record_json"]) for row in rows]

    def list_annotations(
        self,
        *,
        test_id: str | None = None,
        source: str | None = None,
    ) -> list[HumanAnnotation]:
        query = "SELECT record_json FROM human_annotations"
        clauses: list[str] = []
        parameters: list[str] = []
        if test_id is not None:
            clauses.append("test_id = ?")
            parameters.append(test_id)
        if source is not None:
            clauses.append("source = ?")
            parameters.append(source)
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY annotated_at, annotation_version"
        with closing(self._connect()) as connection:
            rows = connection.execute(query, parameters).fetchall()
        return [HumanAnnotation.model_validate_json(row["record_json"]) for row in rows]

    def list_judge_evaluations(
        self,
        *,
        test_id: str | None = None,
        source: str | None = None,
    ) -> list[JudgeEvaluationRecord]:
        query = "SELECT record_json FROM judge_evaluations"
        clauses: list[str] = []
        parameters: list[str] = []
        if test_id is not None:
            clauses.append("test_id = ?")
            parameters.append(test_id)
        if source is not None:
            clauses.append("source = ?")
            parameters.append(source)
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY evaluated_at, evaluation_id"
        with closing(self._connect()) as connection:
            rows = connection.execute(query, parameters).fetchall()
        return [
            JudgeEvaluationRecord.model_validate_json(row["record_json"])
            for row in rows
        ]
