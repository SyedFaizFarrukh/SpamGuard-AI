"""Initial training metrics, shared fold boundaries, and report tests."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.tree import DecisionTreeClassifier

from src import train


@pytest.fixture
def training_rows():
    return pd.DataFrame({
        "label": ["ham"] * 15 + ["spam"] * 10,
        "message": [
            f"{'friendly meeting' if row < 15 else 'free offer'} sampleword{row}"
            for row in range(25)
        ],
        "target": [0] * 15 + [1] * 10,
    })


def test_metrics_use_spam_as_positive_class():
    features = [[0], [0], [0], [0], [1], [0]]
    targets = [0, 0, 0, 1, 1, 1]
    classifier = DecisionTreeClassifier(random_state=42).fit([[0], [1]], [0, 1])
    assert train.SCORING["spam_precision"](classifier, features, targets) == 1.0
    assert train.SCORING["spam_recall"](classifier, features, targets) == pytest.approx(1 / 3)
    assert train.SCORING["spam_f1"](classifier, features, targets) == pytest.approx(0.5)

    majority_only = DummyClassifier(strategy="most_frequent").fit(features, [0, 0, 0, 0, 1, 1])
    for metric in ("spam_precision", "spam_recall", "spam_f1"):
        assert train.SCORING[metric](majority_only, features, targets) == 0.0


def test_cv_is_stratified_and_reproducible(training_rows):
    targets = training_rows["target"]
    splits = train.make_cv_splits(targets)
    repeated = train.make_cv_splits(targets)

    assert len(splits) == 5
    np.testing.assert_array_equal(
        np.sort(np.concatenate([validation for _, validation in splits])), np.arange(len(targets)),
    )
    for (fit, validation), (repeat_fit, repeat_validation) in zip(splits, repeated, strict=True):
        np.testing.assert_array_equal(fit, repeat_fit)
        np.testing.assert_array_equal(validation, repeat_validation)
        assert set(fit).isdisjoint(validation)
        assert targets.iloc[fit].value_counts().to_dict() == {0: 12, 1: 8}
        assert targets.iloc[validation].value_counts().to_dict() == {0: 3, 1: 2}


def test_pipelines_receive_same_splits_and_fit_training_fold_vocabulary(monkeypatch, training_rows):
    real_cross_validate = train.cross_validate
    cv_arguments = []

    def inspect_cv(estimator, messages, targets, *, cv, **kwargs):
        cv_arguments.append(cv)
        result = real_cross_validate(estimator, messages, targets, cv=cv, return_estimator=True, **kwargs)
        for pipeline, (fit, validation) in zip(result["estimator"], cv, strict=True):
            vocabulary = pipeline.named_steps["tfidf"].vocabulary_
            assert all(f"sampleword{position}" in vocabulary for position in fit)
            assert all(f"sampleword{position}" not in vocabulary for position in validation)
        return result

    monkeypatch.setattr(train, "cross_validate", inspect_cv)
    train.compare_models(training_rows["message"], training_rows["target"])

    assert len(cv_arguments) == 4
    assert all(splits is cv_arguments[0] for splits in cv_arguments)


def test_run_generates_aggregate_reports_without_opening_test_csv(monkeypatch, tmp_path, training_rows):
    train_path = tmp_path / "train.csv"
    training_rows.to_csv(train_path, index=False)
    test_path = tmp_path / "test.csv"
    test_path.write_text("held-out sentinel", encoding="utf-8")
    output_directory = tmp_path / "reports"
    monkeypatch.setattr(train, "TRAIN_CSV_PATH", train_path)
    monkeypatch.setattr(train, "OUTPUT_DIRECTORY", output_directory)
    original_open = Path.open

    def guarded_open(path, *args, **kwargs):
        assert path.name != "test.csv", "Training accessed the held-out CSV."
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)
    summary = train.run_initial_comparison()

    assert summary == json.loads((output_directory / "baseline_cv_summary.json").read_text())
    assert summary["training_csv_sha256"] == sha256(train_path.read_bytes()).hexdigest()
    assert summary["training"]["class_counts"] == {"ham": 15, "spam": 10}
    assert len(summary["starting_parameters"]) == 4
    assert len(summary["fold_definitions"]) == 5

    results = pd.read_csv(output_directory / "baseline_cv_results.csv")
    folds = pd.read_csv(output_directory / "baseline_cv_folds.csv")
    assert results.shape == (4, 11)
    assert folds.shape == (20, 7)
    assert folds.groupby("model_id")["fold"].apply(list).tolist() == [list(range(1, 6))] * 4
    for row in results.itertuples(index=False):
        model_folds = folds.loc[folds["model_id"].eq(row.model_id)]
        for metric in train.SCORING:
            assert model_folds[metric].between(0, 1).all()
            assert getattr(row, f"{metric}_mean") == pytest.approx(model_folds[metric].mean())
            assert getattr(row, f"{metric}_std") == pytest.approx(model_folds[metric].std(ddof=0))
