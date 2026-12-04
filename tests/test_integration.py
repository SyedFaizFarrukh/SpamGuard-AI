"""End-to-end AppTest coverage against the real, locally serialized pipeline."""

import json
from pathlib import Path

import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from streamlit.testing.v1 import AppTest

from app import EXAMPLES, LABELS
from src import app_reports, predict


ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(
    not predict.MODEL_PATH.is_file(), reason="Generate the local production artifact for end-to-end tests.",
)


def launch():
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()


def button(app, label):
    return next(item for item in app.button if item.label == label)


def test_scans_examples_with_the_real_model_and_never_fits(monkeypatch):
    model = predict.load_model()

    def forbidden_fit(*args, **kwargs):
        pytest.fail("Inference tried to fit model or vectorizer.")

    monkeypatch.setattr(Pipeline, "fit", forbidden_fit)
    monkeypatch.setattr(TfidfVectorizer, "fit", forbidden_fit)
    monkeypatch.setattr(TfidfVectorizer, "fit_transform", forbidden_fit)
    app = launch()
    for example in ("Meeting reminder", "Unexpected prize"):
        app.selectbox(key="example").set_value(example).run()
        button(app, "Analyse Message").click().run()
        assert not app.exception
        expected = predict.predict_message(model, EXAMPLES[example])
        banners = [item.value for item in [*app.success, *app.warning]]
        assert LABELS[expected["label"]] in banners
        margin = next(row.value for row in app.markdown if "Signed SVM margin" in row.value)
        assert margin.endswith(f"{expected['decision_score']:+.4f}")
        assert "%" not in margin
        assert any("Margins are uncalibrated" in row.value for row in app.caption)


@pytest.mark.parametrize(("message", "error"), [
    ("   ", "cannot be blank"), ("A" * (predict.MAX_MESSAGE_LENGTH + 1), "at most 4,096"),
])
def test_single_input_validation(message, error):
    app = launch()
    app.text_area(key="sms_text").set_value(message)
    button(app, "Analyse Message").click().run()
    assert not app.exception
    assert any(error in row.value for row in app.error)


def test_batch_predictions_reset_and_do_not_persist_message_text(tmp_path, monkeypatch, capsys):
    messages = ["Please move the practice session to Monday. zinnia-orbit", EXAMPLES["Unexpected prize"]]
    expected = predict.predict_batch(predict.load_model(), messages)
    monkeypatch.chdir(tmp_path)
    app = launch()
    app.radio(key="section").set_value("Batch scanner").run()
    app.text_area(key="batch_text").set_value("\n\n".join(messages))
    button(app, "Analyse Batch").click().run()
    assert not app.exception
    metrics = {metric.label: metric.value for metric in app.metric}
    assert metrics["Valid messages"] == "2"
    assert int(metrics["Predicted ham"]) + int(metrics["Predicted spam"]) == 2
    table = app.table[0].value
    assert table["Input line"].tolist() == [1, 3]
    assert table["Classification"].tolist() == [LABELS[item["label"]] for item in expected]
    assert table["Signed SVM margin"].tolist() == [f"{item['decision_score']:+.4f}" for item in expected]
    assert messages[0] not in table.to_string()
    assert not list(tmp_path.iterdir())
    assert "zinnia-orbit" not in "".join(capsys.readouterr())
    button(app, "Clear batch").click().run()
    assert app.text_area(key="batch_text").value == ""
    assert not app.table
    app.text_area(key="batch_text").set_value(messages[0]).run()
    app.radio(key="section").set_value("About").run()
    app.radio(key="section").set_value("Batch scanner").run()
    assert app.text_area(key="batch_text").value == ""
    assert launch().text_area(key="sms_text").value == ""


def test_batch_validation_reaches_ui():
    app = launch()
    app.radio(key="section").set_value("Batch scanner").run()
    app.text_area(key="batch_text").set_value("first message\n\n" + "a" * 4097)
    button(app, "Analyse Batch").click().run()
    assert not app.exception
    assert any("Line 3" in error.value for error in app.error)


def test_performance_renders_saved_results_and_comparisons():
    evaluation = json.loads((app_reports.REPORTS_ROOT / "evaluation" / "evaluation_summary.json").read_bytes())
    actual = next(row for row in evaluation["test_metrics"] if row["model_id"] == evaluation["selected_model_id"])
    app = launch()
    app.radio(key="section").set_value("Performance").run()
    assert not app.exception
    assert {metric.label: metric.value for metric in app.metric} == {
        label: f"{actual[key]:.2%}" for key, label in app_reports.METRICS.items()
    }
    assert app.table[0].value["Predicted ham"].tolist() == [str(actual["tn"]), str(actual["fn"])]
    assert len(app.table[1].value) == len(app.table[2].value) == 4
    assert any("Multinomial NB had the highest" in row.value for row in app.caption)
    assert any("Illustrative multilingual challenge" in row.value for row in app.markdown)
    assert any("Template overlap" in row.value for row in app.markdown)
