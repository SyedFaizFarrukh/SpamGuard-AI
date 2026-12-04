"""Metrics, score extraction, frozen selection, and output tests."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src import evaluate
from src.models import build_pipelines


def test_binary_metrics_and_explicit_confusion_order():
    metrics, matrix, report = evaluate.classification_metrics(
        [0, 0, 0, 1, 1], [0, 0, 1, 0, 1], [0.1, 0.2, 0.8, 0.4, 0.9],
    )
    assert matrix == [[2, 1], [1, 1]]
    assert [metrics[key] for key in ("tn", "fp", "fn", "tp")] == [2, 1, 1, 1]
    assert metrics["accuracy"] == pytest.approx(3 / 5)
    assert metrics["spam_precision"] == metrics["spam_recall"] == metrics["spam_f1"] == 0.5
    assert metrics["ham_recall"] == pytest.approx(2 / 3)
    assert metrics["balanced_accuracy"] == pytest.approx((2 / 3 + 0.5) / 2)
    assert report["ham"]["support"] == 3 and report["spam"]["support"] == 2
    assert metrics["roc_auc"] == pytest.approx(5 / 6)
    assert metrics["average_precision"] == pytest.approx(5 / 6)


def test_majority_only_zero_division_and_no_skill_scores():
    metrics, matrix, report = evaluate.classification_metrics([0, 0, 1], [0, 0, 0], [0.0] * 3)
    assert matrix == [[2, 0], [1, 0]]
    assert metrics["spam_precision"] == metrics["spam_recall"] == metrics["spam_f1"] == 0
    assert metrics["roc_auc"] == metrics["balanced_accuracy"] == 0.5
    assert metrics["average_precision"] == pytest.approx(1 / 3)
    assert report["spam"]["precision"] == 0


@pytest.mark.parametrize("model_id", evaluate.DISPLAY_NAMES)
def test_positive_scores_use_probabilities_or_margins(model_id):
    messages = ["office meeting", "family dinner", "office update", "free prize", "free cash"]
    pipeline = build_pipelines()[model_id].fit(messages, [0, 0, 0, 1, 1])
    scores, method = evaluate.positive_scores(pipeline, messages)
    if model_id == "linear_svc":
        assert method == "decision_function"
        np.testing.assert_allclose(scores, pipeline.decision_function(messages))
        assert min(scores) < 0 < max(scores)
    else:
        assert method == "predict_proba"
        np.testing.assert_allclose(scores, pipeline.predict_proba(messages)[:, 1])
    if model_id != evaluate.DUMMY:
        assert len(set(scores)) > 2


@pytest.fixture
def saved_configurations():
    settings = {"tfidf__ngram_range": [1, 1], "tfidf__min_df": 1, "tfidf__sublinear_tf": False}
    tuned = [{"model_id": model, "parameters": {**settings}, "tuned_spam_f1_mean": 0.9}
             for model in evaluate.MODEL_NAMES]
    tuned[0]["parameters"]["classifier__alpha"] = 0.5
    selected = {
        "model_id": "linear_svc", "parameters": {**settings},
        "selection_metric": "spam_f1", "mean_spam_f1": 0.9,
    }
    selected["effective_pipeline_parameters"] = evaluate.describe_pipeline(
        evaluate.build_selected_pipeline(selected)
    )
    initial = [{"model_id": evaluate.DUMMY, "spam_f1_mean": 0.0}]
    return selected, tuned, initial


def test_reconstructs_frozen_models_and_detects_parameter_drift(saved_configurations):
    selected, tuned, initial = saved_configurations
    pipelines, scores = evaluate.reconstruct_pipelines(selected, tuned, initial)
    assert pipelines["multinomial_nb"].get_params()["classifier__alpha"] == 0.5
    assert pipelines[evaluate.DUMMY].get_params()["classifier__strategy"] == "most_frequent"
    assert evaluate.describe_pipeline(pipelines["linear_svc"]) == selected["effective_pipeline_parameters"]
    assert scores == {"dummy_most_frequent": 0.0, "multinomial_nb": 0.9,
                      "logistic_regression": 0.9, "linear_svc": 0.9}
    selected["parameters"]["tfidf__min_df"] = 2
    with pytest.raises(ValueError, match="selected parameters differ"):
        evaluate.reconstruct_pipelines(selected, tuned, initial)


def test_run_fits_only_training_and_retains_selection_despite_test_ranking(
    monkeypatch, tmp_path, saved_configurations,
):
    training = pd.DataFrame({
        "label": ["ham", "ham", "ham", "spam", "spam"],
        "message": ["office meeting", "office updates", "family dinner", "free cash", "free prize"],
        "target": [0, 0, 0, 1, 1],
    })
    test = pd.DataFrame({
        "label": ["ham", "ham", "spam", "spam"],
        "message": ["office reminder", "family party", "free reward", "free gift"],
        "target": [0, 0, 1, 1],
    })
    partition_paths = [tmp_path / "train.csv", tmp_path / "test.csv"]
    hashes = {}
    for path, frame in zip(partition_paths, (training, test), strict=True):
        frame.to_csv(path, index=False)
        hashes[path.name] = sha256(path.read_bytes()).hexdigest()

    def write_json(filename, content):
        path = tmp_path / filename
        path.write_text(json.dumps(content), encoding="utf-8")
        return path

    selected, tuned, initial = saved_configurations
    checksum = hashes["train.csv"]
    selected["training_csv_sha256"] = checksum
    write_json("selected_model_config.json", selected)
    write_json("tuning_summary.json", {
        "training_csv_sha256": checksum, "selected_model_id": selected["model_id"],
        "selection_metric": "spam_f1", "best_model_comparison": tuned, "cross_validation": {"n_splits": 5},
    })
    initial_path = write_json("baseline.json", {"training_csv_sha256": checksum, "model_results": initial})
    split = write_json("split.json", {"processed_csv_sha256": hashes})
    output = tmp_path / "reports"
    for key, value in {
        "TRAIN_CSV_PATH": partition_paths[0], "TEST_CSV_PATH": partition_paths[1],
        "SUMMARY_PATH": split, "TUNING_DIRECTORY": tmp_path,
        "INITIAL_SUMMARY_PATH": initial_path, "OUTPUT_DIRECTORY": output,
    }.items():
        monkeypatch.setattr(evaluate, key, value)

    fitted = []
    actual_fit, actual_predict = Pipeline.fit, Pipeline.predict

    def track_fit(self, messages, targets):
        assert list(messages) == training["message"].tolist()
        assert list(targets) == training["target"].tolist()
        fitted.append(self)
        return actual_fit(self, messages, targets)

    def lower_selected_predictions(self, messages):
        if isinstance(self.named_steps["classifier"], LinearSVC):
            return np.zeros(len(messages), dtype=int)
        return actual_predict(self, messages)

    monkeypatch.setattr(Pipeline, "fit", track_fit)
    monkeypatch.setattr(Pipeline, "predict", lower_selected_predictions)
    summary = evaluate.run_evaluation()
    assert len(fitted) == 4
    results = {row["model_id"]: row for row in summary["test_metrics"]}
    assert results["multinomial_nb"]["spam_f1"] > results["linear_svc"]["spam_f1"]
    assert summary["selected_model_id"] == "linear_svc"
    assert summary["partition_sha256"] == hashes
    assert set(path.name for path in output.iterdir()) == {
        "test_metrics.csv", "confusion_matrices.json", "classification_reports.json", "evaluation_summary.json",
        "confusion_matrices.png", "model_metric_comparison.png", "roc_curves.png",
        "precision_recall_curves.png", "cv_vs_test_comparison.png",
    }
    stored_confusion = json.loads((output / "confusion_matrices.json").read_bytes())
    assert stored_confusion["label_order"] == [0, 1]
    assert stored_confusion["matrices"]["linear_svc"] == [[2, 0], [2, 0]]
    for path in output.glob("*.png"):
        with Image.open(path) as image:
            assert image.format == "PNG" and min(image.info["dpi"]) >= 240
