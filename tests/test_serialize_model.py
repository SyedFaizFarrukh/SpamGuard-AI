"""Frozen configuration, isolated fitting, and artifact provenance checks."""

import json
from hashlib import sha256
from pathlib import Path

import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from src import serialize_model
from src.predict import load_model
from src.train import describe_pipeline
from src.tune import build_selected_pipeline


@pytest.fixture
def local_inputs(tmp_path, monkeypatch):
    training = pd.DataFrame({
        "label": ["ham", "ham", "ham", "spam", "spam", "spam"],
        "message": ["office meeting", "family dinner", "office lunch", "free prize", "free cash", "free offer"],
        "target": [0, 0, 0, 1, 1, 1],
    })
    train_path = tmp_path / "train.csv"
    training.to_csv(train_path, index=False)
    (tmp_path / "test.csv").write_text("held-out sentinel", encoding="utf-8")
    settings = {
        "model_id": "linear_svc",
        "parameters": {
            "tfidf__ngram_range": [1, 2], "tfidf__min_df": 1, "tfidf__sublinear_tf": False,
            "classifier__C": 1.0, "classifier__class_weight": "balanced",
        },
        "training_csv_sha256": sha256(train_path.read_bytes()).hexdigest(),
        "selection_metric": "spam_f1", "mean_spam_f1": 0.9,
    }
    settings["effective_pipeline_parameters"] = describe_pipeline(build_selected_pipeline(settings))
    config_path = tmp_path / "selected.json"
    config_path.write_text(json.dumps(settings), encoding="utf-8")
    evaluation_path = tmp_path / "evaluation.json"
    evaluation_path.write_text(json.dumps({
        "selected_model_id": "linear_svc",
        "model_parameters": {"linear_svc": settings["effective_pipeline_parameters"]},
        "partition_sha256": {"train.csv": settings["training_csv_sha256"]},
        "selection_criterion": {"metric": "spam_f1", "mean_spam_f1": 0.9},
        "test_metrics": [{"model_id": "linear_svc", "accuracy": 0.95}],
    }), encoding="utf-8")
    for attr, path in {
        "TRAIN_CSV_PATH": train_path, "CONFIG_PATH": config_path, "EVALUATION_PATH": evaluation_path,
        "MODEL_PATH": tmp_path / "model.joblib", "METADATA_PATH": tmp_path / "metadata.json",
    }.items():
        monkeypatch.setattr(serialize_model, attr, path)
    return training, settings


def test_serialization_fits_train_only_and_preserves_effective_settings(local_inputs, monkeypatch):
    training, settings = local_inputs
    real_fit = Pipeline.fit
    real_open = Path.open
    fitted = []

    def guarded_fit(pipeline, messages, targets):
        assert list(messages) == training["message"].tolist()
        assert list(targets) == training["target"].tolist()
        fitted.append(pipeline)
        return real_fit(pipeline, messages, targets)

    def guarded_open(path, *args, **kwargs):
        assert path.name != "test.csv"
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(Pipeline, "fit", guarded_fit)
    monkeypatch.setattr(Path, "open", guarded_open)
    metadata = serialize_model.run_serialization()
    assert len(fitted) == 1
    restored = load_model(serialize_model.MODEL_PATH)
    assert describe_pipeline(restored) == settings["effective_pipeline_parameters"]
    messages = training["message"]
    assert restored.predict(messages).tolist() == fitted[0].predict(messages).tolist()
    assert restored.decision_function(messages).tolist() == fitted[0].decision_function(messages).tolist()
    assert metadata == json.loads(serialize_model.METADATA_PATH.read_bytes())
    assert metadata["model_artifact_sha256"] == sha256(serialize_model.MODEL_PATH.read_bytes()).hexdigest()
    assert metadata["frozen_configuration_sha256"] == sha256(serialize_model.CONFIG_PATH.read_bytes()).hexdigest()
    assert metadata["training"]["class_counts"] == {"ham": 3, "spam": 3}
    assert metadata["feature_vocabulary_size"] == len(restored.named_steps["tfidf"].vocabulary_)
    assert metadata["reference_held_out_metrics"]["accuracy"] == 0.95


def test_frozen_training_checksum_mismatch_is_rejected(local_inputs):
    with serialize_model.TRAIN_CSV_PATH.open("ab") as stream:
        stream.write(b"\n")
    with pytest.raises(ValueError, match="checksum"):
        serialize_model.fit_frozen_model()
