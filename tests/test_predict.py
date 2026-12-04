"""Validation, local artifact loading, and signed-score prediction tests."""

import joblib
import pytest

from src.models import build_pipelines
from src.predict import MAX_MESSAGE_LENGTH, load_model, predict_batch, predict_message, validate_message


@pytest.fixture
def model():
    return build_pipelines()["linear_svc"].fit(
        ["office meeting", "family dinner", "office update", "free prize", "free cash"],
        [0, 0, 0, 1, 1],
    )


def test_single_batch_and_trusted_reload_preserve_signed_scores(model, tmp_path):
    artifact = tmp_path / "fixture.joblib"
    joblib.dump(model, artifact)
    loaded = load_model(artifact)
    messages = ["office meeting", "free prize"]
    predictions = predict_batch(loaded, messages)
    assert predictions == [predict_message(model, message) for message in messages]
    assert [prediction["label"] for prediction in predictions] == ["ham", "spam"]
    assert predictions[0]["decision_score"] < 0 < predictions[1]["decision_score"]
    assert [prediction["decision_score"] for prediction in predictions] == list(model.decision_function(messages))
    assert predict_batch(model, []) == []


@pytest.mark.parametrize("message", ["", " \t\n", "\u2003"])
def test_blank_input_is_rejected(message):
    with pytest.raises(ValueError, match="blank"):
        validate_message(message)


@pytest.mark.parametrize("message", [None, 7, b"text", ["text"]])
def test_non_text_is_rejected(message):
    with pytest.raises(TypeError, match="must be text"):
        validate_message(message)


def test_batch_rejects_a_single_string(model):
    with pytest.raises(TypeError, match="iterable"):
        predict_batch(model, "one string")


def test_character_limit_and_text_preservation():
    assert validate_message("  Café!  ") == "  Café!  "
    assert len(validate_message("a" * MAX_MESSAGE_LENGTH)) == MAX_MESSAGE_LENGTH
    with pytest.raises(ValueError, match="at most 4,096"):
        validate_message("a" * (MAX_MESSAGE_LENGTH + 1))


def test_missing_artifact_names_generation_command(tmp_path):
    with pytest.raises(FileNotFoundError, match=r"python -m src\.serialize_model"):
        load_model(tmp_path / "missing.joblib")
