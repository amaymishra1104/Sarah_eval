from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.research_store import ResearchStore

PROJECT_ROOT = Path(__file__).parents[1]


def test_dashboard_renders_and_records_run_and_annotation_without_api_key(
    monkeypatch, tmp_path
):
    database_path = tmp_path / "dashboard-research.sqlite3"
    monkeypatch.setenv("SARAH_EVAL_DB_PATH", str(database_path))
    monkeypatch.delenv("SARAH_EVAL_API_KEY", raising=False)

    app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30).run()
    assert not app.exception
    assert [tab.label for tab in app.tabs] == [
        "Overview",
        "Benchmark Analysis",
        "Human vs LLM Judge",
        "Case Explorer",
        "Research Insights",
        "Annotation Workspace",
        "Dataset Management",
    ]

    next(
        widget
        for widget in app.text_area
        if widget.label == "Captured tutor response"
    ).set_value("A captured synthetic tutor response.")
    next(
        widget
        for widget in app.button
        if widget.label == "Record response run"
    ).click().run()
    assert not app.exception

    store = ResearchStore(database_path)
    [run] = store.list_runs()
    assert run.repeat_index == 1
    response_selector = next(
        widget for widget in app.selectbox if widget.label == "Response to annotate"
    )
    response_selector.set_value(run.run_id)
    app.run()

    app.text_input(key="annotation-evaluator-id").set_value("rater-ui-test")
    next(widget for widget in app.text_area if widget.label == "Supporting evidence").set_value(
        "A short evidence excerpt."
    )
    next(widget for widget in app.button if widget.label == "Save annotation").click().run()
    assert not app.exception

    [annotation] = store.list_annotations()
    assert annotation.evaluator_id == "rater-ui-test"
    assert annotation.run_id == run.run_id
    assert annotation.annotation_version == 1
