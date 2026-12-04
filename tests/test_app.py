"""Streamlit navigation, validation, and degraded-state coverage."""

import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from app import EXAMPLES, MAX_BATCH_SIZE, parse_batch
from src import app_reports, predict


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def open_app():
    app = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    assert not app.exception
    return app


def test_startup_and_navigation():
    app = open_app()
    assert app.title[0].value == "SpamGuard AI"
    assert app.header[0].value == "Message scanner"
    for name, heading in (("Batch scanner", "Batch scanner"), ("Performance", "Model performance"),
                          ("About", "About and methodology"), ("Message scanner", "Message scanner")):
        app.radio(key="section").set_value(name).run()
        assert not app.exception
        assert app.header[0].value == heading


def test_example_selection_and_reset():
    app = open_app()
    app.selectbox(key="example").set_value("Meeting reminder").run()
    assert not app.exception
    assert app.text_area(key="sms_text").value == EXAMPLES["Meeting reminder"]
    next(button for button in app.button if button.label == "Clear message").click().run()
    assert not app.exception
    assert app.text_area(key="sms_text").value == ""
    assert app.selectbox(key="example").value is None


@pytest.mark.parametrize(("payload", "expected"), [
    (" \n\t", "nonblank"),
    ("sms\n" * (MAX_BATCH_SIZE + 1), "at most 50"),
    ("short\n\n" + "a" * (predict.MAX_MESSAGE_LENGTH + 1), "Line 3"),
])
def test_invalid_batches(payload, expected):
    with pytest.raises(ValueError, match=expected):
        parse_batch(payload)


def test_batch_ignores_whitespace_and_preserves_original_line_numbers():
    assert parse_batch(" first \r\n\t \r\nlast") == [(1, " first "), (3, "last")]


@pytest.mark.parametrize("file_exists", [False, True])
def test_missing_or_unreadable_model_shows_setup_instruction(tmp_path, monkeypatch, file_exists):
    path = tmp_path / "artifact.joblib"
    if file_exists:
        path.write_bytes(b"invalid local fixture")
    monkeypatch.setattr(predict, "MODEL_PATH", path)
    app = open_app()
    assert app.button[0].disabled
    assert any("python -m src.serialize_model" in error.value for error in app.error)


def test_missing_invalid_reports_do_not_crash(tmp_path, monkeypatch):
    monkeypatch.setattr(app_reports, "REPORTS_ROOT", tmp_path)
    monkeypatch.setattr(app_reports, "METADATA_PATH", tmp_path / "missing_metadata.json")
    evaluation = tmp_path / "evaluation"
    evaluation.mkdir()
    (evaluation / "evaluation_summary.json").write_text("{invalid json", encoding="utf-8")
    (evaluation / "roc_curves.png").write_bytes(b"broken figure")
    app = open_app()
    app.radio(key="section").set_value("Performance").run()
    assert not app.exception
    assert not app.metric
    assert any("Held-out metrics unavailable" in warning.value for warning in app.warning)
    assert any("Held-out ROC curves figure unavailable" in caption.value for caption in app.caption)
    app.radio(key="section").set_value("About").run()
    assert not app.exception
    assert any("Dataset counts are unavailable" in row.value for row in app.markdown)


def test_invalid_evaluation_can_use_saved_metadata(tmp_path, monkeypatch):
    metadata = json.loads(app_reports.METADATA_PATH.read_bytes())
    monkeypatch.setattr(app_reports, "REPORTS_ROOT", tmp_path)
    app = open_app()
    app.radio(key="section").set_value("Performance").run()
    assert not app.exception
    scores = {metric.label: metric.value for metric in app.metric}
    assert scores["Spam F1"] == f"{metadata['reference_held_out_metrics']['spam_f1']:.2%}"
    assert any("local model metadata" in caption.value for caption in app.caption)
