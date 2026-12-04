"""Grid, selection, configuration, and training-only tuning tests."""

import json
from hashlib import sha256
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image
from sklearn.model_selection import ParameterGrid

from src import train, tune
from src.models import build_pipelines


@pytest.mark.parametrize(
    ("model_id", "count", "classifier_grid"),
    [
        ("multinomial_nb", 32, {"classifier__alpha": [0.01, 0.1, 0.5, 1.0]}),
        ("logistic_regression", 48, {"classifier__C": [0.1, 1.0, 10.0],
                                     "classifier__class_weight": [None, "balanced"]}),
        ("linear_svc", 48, {"classifier__C": [0.1, 1.0, 10.0],
                           "classifier__class_weight": [None, "balanced"]}),
    ],
)
def test_parameter_grid_matches_pipeline(model_id, count, classifier_grid):
    grid = tune.build_parameter_grids()[model_id]
    assert grid == {
        "tfidf__ngram_range": [(1, 1), (1, 2)], "tfidf__min_df": [1, 2],
        "tfidf__sublinear_tf": [False, True], **classifier_grid,
    }
    candidates = ParameterGrid(grid)
    assert len(candidates) == count
    pipeline = build_pipelines()[model_id]
    for parameters in candidates:
        pipeline.set_params(**parameters)
        assert all(pipeline.get_params()[key] == value for key, value in parameters.items())
    assert sum(len(ParameterGrid(grid)) for grid in tune.build_parameter_grids().values()) == 128


def candidate(model_id, score, *, ngram=(1, 1), min_df=2, sublinear=False, accuracy=0.8):
    return {
        "model_id": model_id, "spam_f1_mean": score, "accuracy_mean": accuracy,
        "parameters": {
            "tfidf__ngram_range": ngram,
            "tfidf__min_df": min_df,
            "tfidf__sublinear_tf": sublinear,
        },
    }


def test_selection_uses_highest_spam_f1_even_with_lower_accuracy_and_more_features():
    simpler = candidate("linear_svc", 0.8, accuracy=0.99)
    higher_f1 = candidate("multinomial_nb", 0.85, ngram=(1, 2), accuracy=0.96)
    assert tune.SELECTION_METRIC == "spam_f1"
    assert tune.SCORING[tune.SELECTION_METRIC] is train.SCORING["spam_f1"]
    assert tune.rank_candidates([simpler, higher_f1]) == [higher_f1, simpler]


def test_exact_ties_prefer_simpler_features_and_preserve_candidate_order():
    bigrams = candidate("bigrams", 0.8, ngram=(1, 2))
    min_df_one = candidate("min_df_one", 0.8, min_df=1)
    sublinear = candidate("sublinear", 0.8, sublinear=True)
    first_tie = candidate("first_tie", 0.8)
    second_tie = candidate("second_tie", 0.8, accuracy=0.99)
    assert tune.rank_candidates([bigrams, second_tie, min_df_one, first_tie, sublinear]) == [
        second_tie, first_tie, sublinear, min_df_one, bigrams,
    ]


def test_selected_configuration_reconstructs_pipeline_from_json():
    configuration = {
        "model_id": "logistic_regression",
        "parameters": {
            "tfidf__ngram_range": (1, 2), "tfidf__min_df": 2, "tfidf__sublinear_tf": True,
            "classifier__C": 10.0, "classifier__class_weight": "balanced",
        },
    }
    original = configuration["parameters"].copy()
    from_json = json.loads(json.dumps(configuration))
    pipeline = tune.build_selected_pipeline(from_json)
    assert all(pipeline.get_params()[key] == value for key, value in original.items())
    assert pipeline.get_params()["classifier__random_state"] == 42
    assert from_json["parameters"]["tfidf__ngram_range"] == [1, 2]
    json.dumps(train.describe_pipeline(pipeline), allow_nan=False)


def test_reduced_search_uses_only_training_and_writes_all_reports(monkeypatch, tmp_path):
    train_path = tmp_path / "train.csv"
    records = pd.DataFrame({
        "label": ["ham"] * 12 + ["spam"] * 8,
        "message": [f"family meeting token{index}" for index in range(12)]
        + [f"free offer token{index}" for index in range(8)],
        "target": [0] * 12 + [1] * 8,
    })
    records.to_csv(train_path, index=False)
    (tmp_path / "test.csv").write_text("held-out sentinel", encoding="utf-8")
    initial = train.compare_models(records["message"], records["target"])
    initial_path = tmp_path / "initial.json"
    initial["training_csv_sha256"] = sha256(train_path.read_bytes()).hexdigest()
    initial["cross_validation"] = {"method": "StratifiedKFold", **train.CV_OPTIONS}
    initial_path.write_text(json.dumps(initial), encoding="utf-8")
    reduced_grids = {
        model_id: {parameter: values[:1] for parameter, values in grid.items()}
        for model_id, grid in tune.build_parameter_grids().items()
    }
    reduced_grids["multinomial_nb"]["classifier__alpha"] = [0.5, 1.0]
    output = tmp_path / "reports"
    monkeypatch.setattr(tune, "TRAIN_CSV_PATH", train_path)
    monkeypatch.setattr(tune, "INITIAL_SUMMARY_PATH", initial_path)
    monkeypatch.setattr(tune, "OUTPUT_DIRECTORY", output)
    monkeypatch.setattr(tune, "build_parameter_grids", lambda: reduced_grids)
    original_open = Path.open
    real_search = tune.GridSearchCV
    seen_splits = []

    def guarded_open(path, *args, **kwargs):
        assert path.name != "test.csv", "Tuning opened the held-out CSV."
        return original_open(path, *args, **kwargs)

    def inspect_search(estimator, grid, **kwargs):
        assert kwargs["scoring"] is train.SCORING
        assert kwargs["refit"] is False and kwargs["error_score"] == "raise"
        seen_splits.append(kwargs["cv"])
        return real_search(estimator, grid, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)
    monkeypatch.setattr(tune, "GridSearchCV", inspect_search)
    summary = tune.run_tuning()
    assert len(seen_splits) == 3 and all(splits is seen_splits[0] for splits in seen_splits)
    assert summary["candidate_count"] == 4 and summary["cv_fit_count"] == 20
    assert summary["fold_definitions"] == initial["fold_definitions"]
    assert set(path.name for path in output.iterdir()) == {
        "grid_search_results.csv", "best_model_comparison.csv", "tuning_summary.json",
        "selected_model_config.json", "tuning_comparison.png",
    }
    saved_summary = json.loads((output / "tuning_summary.json").read_bytes())
    config = json.loads((output / "selected_model_config.json").read_bytes())
    candidates = pd.read_csv(output / "grid_search_results.csv")
    comparison = pd.read_csv(output / "best_model_comparison.csv")
    assert len(candidates) == 4 and len(comparison) == 3
    assert config["model_id"] == saved_summary["selected_model_id"]
    assert config["mean_spam_f1"] == pytest.approx(candidates["spam_f1_mean"].max())
    assert train.describe_pipeline(tune.build_selected_pipeline(config)) == config["effective_pipeline_parameters"]
    with Image.open(output / "tuning_comparison.png") as picture:
        assert picture.format == "PNG" and min(picture.info["dpi"]) >= 200
