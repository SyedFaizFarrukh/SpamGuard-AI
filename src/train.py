"""Compare initial SMS classifiers using cross-validation on the training partition."""

import json
import sys
from hashlib import sha256
from io import BytesIO

import numpy as np
import pandas as pd
from sklearn import __version__ as sklearn_version
from sklearn.metrics import f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_validate

from .models import RANDOM_STATE, build_pipelines
from .preprocessing import (
    LABEL_ENCODING, PROCESSED_DIRECTORY, PROJECT_ROOT, TEXT_COLUMNS, _class_distribution, _write_bytes,
)


TRAIN_CSV_PATH = PROCESSED_DIRECTORY / "train.csv"
OUTPUT_DIRECTORY = PROJECT_ROOT / "outputs" / "training"
CV_OPTIONS = {"n_splits": 5, "shuffle": True, "random_state": RANDOM_STATE}
SPAM_TARGET = LABEL_ENCODING["spam"]
SCORING = {
    "accuracy": "accuracy",
    "spam_precision": make_scorer(precision_score, pos_label=SPAM_TARGET, zero_division=0),
    "spam_recall": make_scorer(recall_score, pos_label=SPAM_TARGET, zero_division=0),
    "spam_f1": make_scorer(f1_score, pos_label=SPAM_TARGET, zero_division=0),
    "balanced_accuracy": "balanced_accuracy",
}


def load_training_data(path):
    """Read the training CSV once and verify its columns, labels, and messages."""
    try:
        content = path.read_bytes()
    except FileNotFoundError as error:
        raise FileNotFoundError("Training CSV missing. Run python -m src.preprocessing first.") from error

    records = pd.read_csv(
        BytesIO(content), keep_default_na=False,
        dtype={"label": "string", "message": "string", "target": "int64"},
    )
    if records.columns.tolist() != [*TEXT_COLUMNS, "target"]:
        raise ValueError("Training CSV must contain label, message, and target columns in that order.")
    if not records["label"].map(LABEL_ENCODING).eq(records["target"]).all():
        raise ValueError("Training labels must be ham or spam and must match their binary targets.")
    if records["message"].str.strip().eq("").any() or records["message"].duplicated().any():
        raise ValueError("Training CSV must contain unique, nonblank messages.")
    return records, sha256(content).hexdigest()


def make_cv_splits(targets):
    """Materialize one set of stratified splits to share across all estimators."""
    counts = targets.value_counts()
    if set(counts.index) != set(LABEL_ENCODING.values()) or counts.min() < CV_OPTIONS["n_splits"]:
        raise ValueError("Cross-validation requires at least five training records of each class.")
    splitter = StratifiedKFold(**CV_OPTIONS)
    return tuple(splitter.split(np.zeros(len(targets)), targets))


def describe_cv_splits(splits):
    """Record fold sizes and fingerprints without publishing record positions."""
    fold_definitions = []
    for fold, (fit_indices, validation_indices) in enumerate(splits, start=1):
        # Positions are relative to train.csv. Store a fingerprint, without row-level output.
        positions = json.dumps([fit_indices.tolist(), validation_indices.tolist()]).encode("utf-8")
        fold_definitions.append({
            "fold": fold,
            "fit_record_count": len(fit_indices),
            "validation_record_count": len(validation_indices),
            "indices_sha256": sha256(positions).hexdigest(),
        })
    return fold_definitions


def describe_pipeline(pipeline):
    """Return JSON-compatible vectorizer and classifier settings."""
    vectorizer = pipeline.named_steps["tfidf"]
    classifier = pipeline.named_steps["classifier"]
    vectorizer_parameters = vectorizer.get_params(deep=False)
    vectorizer_parameters["dtype"] = np.dtype(vectorizer_parameters["dtype"]).name
    vectorizer_parameters["ngram_range"] = list(vectorizer_parameters["ngram_range"])
    return {
        "tfidf": vectorizer_parameters,
        "classifier": classifier.__class__.__name__,
        "classifier_parameters": classifier.get_params(deep=False),
    }


def compare_models(messages, targets):
    """Return starting parameters, shared folds, per-fold metrics, and aggregate metrics."""
    splits = make_cv_splits(targets)

    parameters = {}
    fold_rows = []
    result_rows = []
    for model_id, pipeline in build_pipelines().items():
        parameters[model_id] = describe_pipeline(pipeline)
        # cross_validate clones and fits the entire pipeline inside each fit fold.
        scores = cross_validate(pipeline, messages, targets, cv=splits, scoring=SCORING, error_score="raise")
        metric_values = {metric: scores[f"test_{metric}"] for metric in SCORING}
        for fold in range(1, len(splits) + 1):
            fold_rows.append({
                "model_id": model_id, "fold": fold,
                **{metric: float(values[fold - 1]) for metric, values in metric_values.items()},
            })
        result_row = {"model_id": model_id}
        for metric, values in metric_values.items():
            result_row[f"{metric}_mean"] = float(values.mean())
            result_row[f"{metric}_std"] = float(values.std(ddof=0))
        result_rows.append(result_row)

    return {
        "starting_parameters": parameters,
        "fold_definitions": describe_cv_splits(splits),
        "fold_results": fold_rows,
        "model_results": result_rows,
    }


def run_initial_comparison():
    """Run the training-only comparison and write aggregate reports."""
    records, training_checksum = load_training_data(TRAIN_CSV_PATH)
    comparison = compare_models(records["message"], records["target"])
    summary = {
        "training_csv_sha256": training_checksum,
        "training": _class_distribution(records),
        "cross_validation": {"method": "StratifiedKFold", **CV_OPTIONS},
        "spam_positive_label": SPAM_TARGET,
        "zero_division": 0,
        "standard_deviation_ddof": 0,
        "scikit_learn_version": sklearn_version,
        **comparison,
    }
    # Validate JSON before publishing any reports. NaN and infinity are invalid scores.
    summary_bytes = (json.dumps(summary, indent=2, allow_nan=False) + "\n").encode("utf-8")
    for filename, rows in (
        ("baseline_cv_results.csv", comparison["model_results"]),
        ("baseline_cv_folds.csv", comparison["fold_results"]),
    ):
        csv_content = pd.DataFrame(rows).to_csv(index=False, lineterminator="\n").encode("utf-8")
        _write_bytes(OUTPUT_DIRECTORY / filename, csv_content)
    _write_bytes(OUTPUT_DIRECTORY / "baseline_cv_summary.json", summary_bytes)
    return summary


def main():
    try:
        summary = run_initial_comparison()
    except (OSError, ValueError) as error:
        print(f"Initial comparison failed: {error}", file=sys.stderr)
        return 1

    print(
        f"Compared {len(summary['model_results'])} pipelines across {CV_OPTIONS['n_splits']} folds "
        f"using {summary['training']['record_count']:,} training records."
    )
    print("Wrote aggregate metrics to outputs/training/.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
