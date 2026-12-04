"""Fit frozen pipelines on training data and report held-out performance."""

import json
import sys
from io import BytesIO

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    classification_report, confusion_matrix, f1_score, precision_recall_curve,
    precision_score, recall_score, roc_auc_score, roc_curve,
)

from .models import build_pipelines
from .preprocessing import (
    LABEL_ENCODING, PROCESSED_DIRECTORY, PROJECT_ROOT, SUMMARY_PATH,
    _class_distribution, _overlapping_messages, _write_bytes,
)
from .train import TRAIN_CSV_PATH, describe_pipeline, load_training_data
from .tune import INITIAL_SUMMARY_PATH, MODEL_NAMES, OUTPUT_DIRECTORY as TUNING_DIRECTORY, build_selected_pipeline


TEST_CSV_PATH = PROCESSED_DIRECTORY / "test.csv"
OUTPUT_DIRECTORY = PROJECT_ROOT / "outputs" / "evaluation"
LABELS = [LABEL_ENCODING["ham"], LABEL_ENCODING["spam"]]
HAM, SPAM = LABELS
DUMMY = "dummy_most_frequent"
DISPLAY_NAMES = {DUMMY: "Majority dummy", **MODEL_NAMES}
COLORS = {
    DUMMY: "#68737D", "multinomial_nb": "#156D8C",
    "logistic_regression": "#9C491A", "linear_svc": "#286953",
}


def reconstruct_pipelines(selected, tuned_rows, initial_rows):
    """Load the tuned settings without using any held-out scores."""
    tuned_by_model = {row["model_id"]: row for row in tuned_rows}
    selected_id = selected["model_id"]
    if selected["parameters"] != tuned_by_model[selected_id]["parameters"]:
        raise ValueError("The selected parameters differ from the saved tuning comparison.")
    pipelines = {DUMMY: build_pipelines()[DUMMY]}
    for model_id in MODEL_NAMES:
        config = selected if model_id == selected_id else tuned_by_model[model_id]
        pipelines[model_id] = build_selected_pipeline(config)
    if describe_pipeline(pipelines[selected_id]) != selected["effective_pipeline_parameters"]:
        raise ValueError("The selected pipeline differs from its frozen effective settings.")
    initial_dummy = next(row for row in initial_rows if row["model_id"] == DUMMY)
    cv_f1 = {DUMMY: initial_dummy["spam_f1_mean"]}
    cv_f1.update({model: row["tuned_spam_f1_mean"] for model, row in tuned_by_model.items()})
    return pipelines, cv_f1


def positive_scores(pipeline, messages):
    """Return scores oriented toward spam and a description of their source."""
    spam_index = list(pipeline.classes_).index(SPAM)
    if hasattr(pipeline, "predict_proba"):
        return pipeline.predict_proba(messages)[:, spam_index], "predict_proba"
    scores = pipeline.decision_function(messages)
    # Binary decision scores are oriented toward the second fitted class.
    return scores if spam_index == 1 else -scores, "decision_function"


def classification_metrics(targets, predictions, scores):
    """Compute scores for spam and a confusion matrix ordered as [ham, spam]."""
    matrix = confusion_matrix(targets, predictions, labels=LABELS)
    tn, fp, fn, tp = (int(value) for value in matrix.ravel())
    metrics = {
        "accuracy": accuracy_score(targets, predictions),
        "spam_precision": precision_score(targets, predictions, pos_label=SPAM, zero_division=0),
        "spam_recall": recall_score(targets, predictions, pos_label=SPAM, zero_division=0),
        "spam_f1": f1_score(targets, predictions, pos_label=SPAM, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(targets, predictions),
        "ham_recall": recall_score(targets, predictions, pos_label=HAM, zero_division=0),
        "roc_auc": roc_auc_score(targets, scores),
        "average_precision": average_precision_score(targets, scores, pos_label=SPAM),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }
    report = classification_report(
        targets, predictions, labels=LABELS, target_names=list(LABEL_ENCODING),
        output_dict=True, zero_division=0,
    )
    return metrics, matrix.tolist(), report


def evaluate_pipelines(pipelines, training, test):
    """Fit on the train partition, then predict and score the test partition."""
    results = []
    matrices, reports, curves = {}, {}, {}
    targets = test["target"]
    for model_id, pipeline in pipelines.items():
        pipeline.fit(training["message"], training["target"])
        predictions = pipeline.predict(test["message"])
        scores, score_method = positive_scores(pipeline, test["message"])
        metrics, matrices[model_id], reports[model_id] = classification_metrics(targets, predictions, scores)
        results.append({"model_id": model_id, "score_method": score_method, **metrics})

        # Only aggregate curves reach the plots. Predictions and scores stay in memory.
        fpr, tpr, _ = roc_curve(targets, scores, pos_label=SPAM)
        precision, recall, _ = precision_recall_curve(targets, scores, pos_label=SPAM)
        curves[model_id] = {"roc": (fpr, tpr), "pr": (recall, precision)}
    return results, matrices, reports, curves


def confusion_plot(matrices):
    figure = Figure(figsize=(8.6, 7.1), layout="constrained")
    figure.suptitle("Held-out test confusion matrices")
    common_max = max(max(row) for matrix in matrices.values() for row in matrix)
    for ax, (model, matrix) in zip(figure.subplots(2, 2).flat, matrices.items(), strict=True):
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=common_max)
        for row, values in enumerate(matrix):
            for column, count in enumerate(values):
                ax.text(column, row, f"{count:,}", ha="center", va="center", fontsize=14,
                        color="white" if count > common_max * 0.55 else "#152638")
        ax.set_title(DISPLAY_NAMES[model], color=COLORS[model])
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Ham", "Spam"], yticklabels=["Ham", "Spam"],
               xlabel="Predicted label", ylabel="Actual label")
    return figure


def grouped_plot(groups, series, title, ylabel):
    """Render percentage bars on a common scale starting at zero."""
    figure = Figure(figsize=(10, 4.8), layout="constrained")
    ax = figure.subplots()
    positions = np.arange(len(groups))
    width = 0.82 / len(series)
    for index, (name, color, values) in enumerate(series):
        offset = (index - (len(series) - 1) / 2) * width
        bars = ax.bar(positions + offset, np.asarray(values) * 100, width * 0.92, color=color, label=name)
        ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=3)
    ax.set(xticks=positions, xticklabels=groups, ylim=(0, 112), title=title, ylabel=ylabel)
    ax.set_yticks(range(0, 101, 20))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncols=len(series), frameon=False)
    ax.grid(axis="y", color="#DCE3EA")
    ax.set_axisbelow(True)
    return figure


def curve_plot(curves, results, *, roc, spam_share):
    figure = Figure(figsize=(7.6, 5.2), layout="constrained")
    ax = figure.subplots()
    if roc:
        ax.plot([0, 1], [0, 1], "--", color="#929AA3", label="No skill (AUC 0.500)")
    else:
        ax.axhline(spam_share, linestyle="--", color="#929AA3", label=f"Spam prevalence ({spam_share:.3f})")
    for row in results:
        model = row["model_id"]
        x, y = curves[model]["roc" if roc else "pr"]
        score = row["roc_auc" if roc else "average_precision"]
        # Draw the dummy separately as a dotted line when it overlaps the reference.
        ax.plot(x, y, color=COLORS[model], linestyle=":" if model == DUMMY else "-",
                drawstyle="default" if roc else "steps-post", linewidth=2,
                label=f"{DISPLAY_NAMES[model]} ({score:.3f})")
    ax.set(xlim=(0, 1), ylim=(0, 1.02))
    if roc:
        ax.set(title="Held-out ROC curves (AUC)", xlabel="False positive rate", ylabel="Spam recall")
    else:
        ax.set(title="Held-out precision–recall curves (average precision)",
               xlabel="Spam recall", ylabel="Spam precision")
    ax.legend(loc="lower right" if roc else "lower left", framealpha=0.95)
    ax.grid(color="#DFE6EC", alpha=0.7)
    return figure


def save_evaluation(summary, results, matrices, reports, curves):
    """Publish aggregate data and metrics-only performance figures."""
    json_reports = {
        "evaluation_summary.json": summary,
        "confusion_matrices.json": {
            "label_order": LABELS, "label_names": list(LABEL_ENCODING), "matrices": matrices,
        },
        "classification_reports.json": reports,
    }
    files = {name: (json.dumps(report, indent=2, allow_nan=False) + "\n").encode()
             for name, report in json_reports.items()}
    files["test_metrics.csv"] = pd.DataFrame(results).to_csv(index=False, lineterminator="\n").encode()
    cv_rows = summary["cv_vs_test_spam_f1"]
    cv_plot = grouped_plot(
        [DISPLAY_NAMES[row["model_id"]] for row in cv_rows],
        [("Training CV", "#526C84", [row["training_cv_f1"] for row in cv_rows]),
         ("Held-out test", "#267962", [row["test_f1"] for row in cv_rows])],
        "Training cross-validation and held-out spam F1", "Spam F1 (%)",
    )
    metric_plot = grouped_plot(
        ["Accuracy", "Spam precision", "Spam recall", "Spam F1"],
        [(DISPLAY_NAMES[row["model_id"]], COLORS[row["model_id"]],
          [row[key] for key in ("accuracy", "spam_precision", "spam_recall", "spam_f1")])
         for row in results],
        "Held-out classification metrics", "Score (%)",
    )
    spam_share = summary["test"]["class_percentages"]["spam"] / 100
    figures = {
        "confusion_matrices.png": confusion_plot(matrices),
        "model_metric_comparison.png": metric_plot,
        "roc_curves.png": curve_plot(curves, results, roc=True, spam_share=spam_share),
        "precision_recall_curves.png": curve_plot(curves, results, roc=False, spam_share=spam_share),
        "cv_vs_test_comparison.png": cv_plot,
    }
    for filename, figure in figures.items():
        image = BytesIO()
        figure.savefig(image, format="png", dpi=240, facecolor="white")
        files[filename] = image.getvalue()
    for filename, content in files.items():
        _write_bytes(OUTPUT_DIRECTORY / filename, content)


def run_evaluation():
    selected = json.loads((TUNING_DIRECTORY / "selected_model_config.json").read_bytes())
    tuning = json.loads((TUNING_DIRECTORY / "tuning_summary.json").read_bytes())
    initial = json.loads(INITIAL_SUMMARY_PATH.read_bytes())
    split = json.loads(SUMMARY_PATH.read_bytes())
    training, training_hash = load_training_data(TRAIN_CSV_PATH)
    if not TEST_CSV_PATH.is_file():
        raise FileNotFoundError("Held-out test CSV missing. Run python -m src.preprocessing first.")
    test, test_hash = load_training_data(TEST_CSV_PATH)
    hashes = {"train.csv": training_hash, "test.csv": test_hash}
    if any(digest != split["processed_csv_sha256"][name] for name, digest in hashes.items()):
        raise ValueError("The partition checksums differ from the saved preprocessing split.")
    if any(stage["training_csv_sha256"] != training_hash for stage in (initial, tuning, selected)):
        raise ValueError("The training file differs from the one used for model selection.")
    if tuning["selected_model_id"] != selected["model_id"] or tuning["selection_metric"] != selected["selection_metric"]:
        raise ValueError("The evaluation selection differs from the frozen tuning result.")
    if _overlapping_messages(training, test) or any(set(partition["target"]) != set(LABELS)
                                                   for partition in (training, test)):
        raise ValueError("The partitions must have no overlapping messages and both must contain both classes.")

    pipelines, cv_f1 = reconstruct_pipelines(selected, tuning["best_model_comparison"], initial["model_results"])
    parameters = {model: describe_pipeline(pipeline) for model, pipeline in pipelines.items()}
    results, matrices, reports, curves = evaluate_pipelines(pipelines, training, test)
    summary = {
        "selected_model_id": selected["model_id"],
        "selection_criterion": {"metric": selected["selection_metric"], "source": "training_cross_validation",
                                "mean_spam_f1": selected["mean_spam_f1"]},
        "training_cv_configuration": tuning["cross_validation"],
        "partition_sha256": hashes,
        "training": _class_distribution(training),
        "test": _class_distribution(test),
        "label_encoding": LABEL_ENCODING,
        "model_parameters": parameters,
        "test_metrics": results,
        "cv_vs_test_spam_f1": [
            {"model_id": row["model_id"], "training_cv_f1": cv_f1[row["model_id"]],
             "test_f1": row["spam_f1"],
             "test_minus_cv_percentage_points": 100 * (row["spam_f1"] - cv_f1[row["model_id"]])}
            for row in results
        ],
    }
    save_evaluation(summary, results, matrices, reports, curves)
    return summary


def main():
    try:
        summary = run_evaluation()
    except (OSError, ValueError) as error:
        print(f"Evaluation failed: {error}", file=sys.stderr)
        return 1
    print(f"Evaluated {len(summary['test_metrics'])} pipelines on {summary['test']['record_count']:,} test records.")
    print(f"Frozen selection: {summary['selected_model_id']}. Reports are in outputs/evaluation/.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
