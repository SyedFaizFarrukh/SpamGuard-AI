"""Local inference helpers for the trusted SpamGuard pipeline."""

from collections.abc import Iterable
from pathlib import Path

import joblib


MODEL_PATH = Path(__file__).resolve().parents[1] / "artifacts" / "spamguard_model.joblib"
MAX_MESSAGE_LENGTH = 4096
LABEL_NAMES = {0: "ham", 1: "spam"}


def load_model(path=MODEL_PATH):
    """Load a Joblib pipeline only from a trusted local source."""
    try:
        return joblib.load(path)
    except FileNotFoundError as error:
        raise FileNotFoundError(
            "Model artifact missing. Run python -m src.serialize_model to generate it locally."
        ) from error


def validate_message(message):
    """Validate SMS text and preserve exactly what was supplied."""
    if not isinstance(message, str):
        raise TypeError("An SMS message must be text.")
    if not message.strip():
        raise ValueError("An SMS message cannot be blank.")
    if len(message) > MAX_MESSAGE_LENGTH:
        raise ValueError(f"An SMS message must contain at most {MAX_MESSAGE_LENGTH:,} characters.")
    return message


def predict_batch(model, messages):
    """Return labels and signed SVM margins in input order."""
    if isinstance(messages, (str, bytes)) or not isinstance(messages, Iterable):
        raise TypeError("Batch prediction requires an iterable of SMS strings.")
    messages = [validate_message(message) for message in messages]
    if not messages:
        return []
    labels = model.predict(messages)
    scores = model.decision_function(messages)
    return [
        {"label": LABEL_NAMES[int(label)], "decision_score": float(score)}
        for label, score in zip(labels, scores, strict=True)
    ]


def predict_message(model, message):
    """Return the label and signed SVM margin for one SMS."""
    return predict_batch(model, [message])[0]
