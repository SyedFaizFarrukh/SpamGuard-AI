"""Tune the three learned text classifiers using only the training partition."""

import json
import sys
from collections import Counter
from io import BytesIO

import pandas as pd
from matplotlib.figure import Figure
from sklearn import __version__ as sklearn_version
from sklearn.model_selection import GridSearchCV

from .models import build_pipelines
from .preprocessing import PROJECT_ROOT, _class_distribution, _write_bytes
from .train import (
    CV_OPTIONS, SCORING, SPAM_TARGET, TRAIN_CSV_PATH, describe_cv_splits,
    describe_pipeline, load_training_data, make_cv_splits,
)


INITIAL_SUMMARY_PATH = PROJECT_ROOT / "outputs" / "training" / "baseline_cv_summary.json"
OUTPUT_DIRECTORY = PROJECT_ROOT / "outputs" / "tuning"
SELECTION_METRIC = "spam_f1"
TIE_BREAK_RULE = (
    "Highest mean spam F1, then smaller maximum n-gram size, higher min_df, "
    "sublinear_tf=False, and stable model and grid order."
)
MODEL_NAMES = {
    "multinomial_nb": "Multinomial NB",
    "logistic_regression": "Logistic Regression",
    "linear_svc": "Linear SVM",
}


def build_parameter_grids():
    """Return the starting pipeline grids in a stable model order."""
    grids = {}
    for model_id in MODEL_NAMES:
        grid = {
            "tfidf__ngram_range": [(1, 1), (1, 2)],
            "tfidf__min_df": [1, 2],
            "tfidf__sublinear_tf": [False, True],
        }
        if model_id == "multinomial_nb":
            grid["classifier__alpha"] = [0.01, 0.1, 0.5, 1.0]
        else:
            grid["classifier__C"] = [0.1, 1.0, 10.0]
            grid["classifier__class_weight"] = [None, "balanced"]
        grids[model_id] = grid
    return grids


def rank_candidates(candidates):
    """Order candidates by spam F1, breaking exact ties by feature simplicity."""
    def rank_key(candidate):
        params = candidate["parameters"]
        return (
            -candidate[f"{SELECTION_METRIC}_mean"],
            params["tfidf__ngram_range"][1],
            -params["tfidf__min_df"],
            params["tfidf__sublinear_tf"],
        )

    # Python's stable sort preserves model and GridSearchCV order for remaining ties.
    return sorted(candidates, key=rank_key)


def build_selected_pipeline(configuration):
    """Reconstruct the unfitted pipeline from a selected_model_config JSON object."""
    parameters = configuration["parameters"].copy()
    parameters["tfidf__ngram_range"] = tuple(parameters["tfidf__ngram_range"])
    return build_pipelines()[configuration["model_id"]].set_params(**parameters)


def search_candidates(messages, targets, splits, grids):
    """Fit only within CV folds and return aggregate scores for every candidate."""
    candidates = []
    pipelines = build_pipelines()
    for model_id, grid in grids.items():
        print(f"Searching {MODEL_NAMES[model_id]}...", flush=True)
        # Disable refitting so the explicit tie-break rule determines the configuration.
        search = GridSearchCV(
            pipelines[model_id], grid, cv=splits, scoring=SCORING,
            refit=False, n_jobs=1, error_score="raise",
        )
        search.fit(messages, targets)
        results = search.cv_results_
        model_candidates = []
        for index, parameters in enumerate(results["params"]):
            candidate = {"model_id": model_id, "candidate": index + 1, "parameters": parameters}
            for metric in SCORING:
                for statistic in ("mean", "std"):
                    score = float(results[f"{statistic}_test_{metric}"][index])
                    if not 0 <= score <= 1:
                        raise ValueError(f"Invalid {metric} {statistic} for {model_id} candidate {index + 1}.")
                    candidate[f"{metric}_{statistic}"] = score
            model_candidates.append(candidate)

        for rank, candidate in enumerate(rank_candidates(model_candidates), start=1):
            candidate["rank_within_model"] = rank
        candidates.extend(model_candidates)

    for rank, candidate in enumerate(rank_candidates(candidates), start=1):
        candidate["overall_rank"] = rank
    return candidates


def compare_with_initial(candidates, initial_results):
    """Compare each model's best candidate with its stored initial configuration."""
    initial_by_model = {row["model_id"]: row for row in initial_results}
    comparison = []
    for candidate in candidates:
        if candidate["rank_within_model"] != 1:
            continue
        model_id = candidate["model_id"]
        initial = initial_by_model[model_id]
        row = {
            "model_id": model_id,
            "candidate": candidate["candidate"],
            "overall_rank": candidate["overall_rank"],
            "parameters": candidate["parameters"],
        }
        for metric in SCORING:
            for statistic in ("mean", "std"):
                field = f"{metric}_{statistic}"
                row[f"initial_{field}"] = initial[field]
                row[f"tuned_{field}"] = candidate[field]
        row["spam_f1_change_percentage_points"] = 100 * (
            candidate[f"{SELECTION_METRIC}_mean"] - initial[f"{SELECTION_METRIC}_mean"]
        )
        comparison.append(row)
    return comparison


def comparison_plot(comparison):
    """Render the mean spam F1 comparison as a 240 DPI PNG."""
    figure = Figure(figsize=(8.6, 4.8), layout="constrained")
    ax = figure.subplots()
    positions = list(range(len(comparison)))
    for description, offset, color in (
        ("Initial", -0.19, "#58738A"), ("Tuned", 0.19, "#147D72"),
    ):
        values = [100 * row[f"{description.lower()}_spam_f1_mean"] for row in comparison]
        bars = ax.bar([x + offset for x in positions], values, 0.36, color=color, label=description)
        ax.bar_label(bars, fmt="%.2f%%", padding=4)
    ax.set_xticks(positions, [MODEL_NAMES[row["model_id"]] for row in comparison])
    ax.set(ylabel="Mean spam F1 (%)", ylim=(0, 112), title="Initial and tuned training cross-validation")
    ax.set_yticks(range(0, 101, 20))
    ax.grid(axis="y", color="#DFE5E9")
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", ncols=2, frameon=False, borderaxespad=0.35)
    image = BytesIO()
    figure.savefig(image, format="png", dpi=240, facecolor="white")
    return image.getvalue()


def run_tuning():
    """Verify the original fold setup, run the grid, and save selection reports."""
    records, checksum = load_training_data(TRAIN_CSV_PATH)
    splits = make_cv_splits(records["target"])
    fold_definitions = describe_cv_splits(splits)
    cv_configuration = {"method": "StratifiedKFold", **CV_OPTIONS}
    initial = json.loads(INITIAL_SUMMARY_PATH.read_bytes())
    if (
        initial["training_csv_sha256"] != checksum
        or initial["cross_validation"] != cv_configuration
        or initial["fold_definitions"] != fold_definitions
    ):
        raise ValueError("The initial comparison must use the same training CSV and CV folds.")

    grids = build_parameter_grids()
    candidates = search_candidates(records["message"], records["target"], splits, grids)
    comparison = compare_with_initial(candidates, initial["model_results"])
    selected = min(candidates, key=lambda candidate: candidate["overall_rank"])
    configuration = {
        "model_id": selected["model_id"],
        "parameters": selected["parameters"],
        "training_csv_sha256": checksum,
        "selection_metric": SELECTION_METRIC,
        "mean_spam_f1": selected["spam_f1_mean"],
        "scikit_learn_version": sklearn_version,
    }
    configuration["effective_pipeline_parameters"] = describe_pipeline(build_selected_pipeline(configuration))
    summary = {
        "training_csv_sha256": checksum,
        "training": _class_distribution(records),
        "cross_validation": cv_configuration,
        "fold_definitions": fold_definitions,
        "selection_metric": SELECTION_METRIC,
        "tie_break_rule": TIE_BREAK_RULE,
        "spam_positive_label": SPAM_TARGET,
        "zero_division": 0,
        "standard_deviation_ddof": 0,
        "n_jobs": 1,
        "candidate_counts": dict(Counter(row["model_id"] for row in candidates)),
        "candidate_count": len(candidates),
        "cv_fit_count": len(candidates) * len(splits),
        "scikit_learn_version": sklearn_version,
        "parameter_grids": grids,
        "best_model_comparison": comparison,
        "selected_model_id": selected["model_id"],
        "selection_limitation": "Scores from the folds used to select parameters can be optimistic.",
    }
    reports = {
        "tuning_summary.json": (json.dumps(summary, indent=2, allow_nan=False) + "\n").encode(),
        "selected_model_config.json": (json.dumps(configuration, indent=2, allow_nan=False) + "\n").encode(),
        "tuning_comparison.png": comparison_plot(comparison),
    }
    for filename, rows in (
        ("grid_search_results.csv", candidates), ("best_model_comparison.csv", comparison),
    ):
        table = pd.DataFrame([{**row, "parameters": json.dumps(row["parameters"], sort_keys=True)} for row in rows])
        reports[filename] = table.to_csv(index=False, lineterminator="\n").encode()
    for filename, content in reports.items():
        _write_bytes(OUTPUT_DIRECTORY / filename, content)
    return summary


def main():
    try:
        summary = run_tuning()
    except (OSError, ValueError) as error:
        print(f"Tuning failed: {error}", file=sys.stderr)
        return 1
    print(f"Completed {summary['candidate_count']} candidates and {summary['cv_fit_count']} CV fits.")
    print(f"Selected {summary['selected_model_id']} by mean spam F1. Reports are in outputs/tuning/.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
