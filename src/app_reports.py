"""Display saved aggregate results and methodology in Streamlit."""

import json
from pathlib import Path

import streamlit as st
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
REPORTS_ROOT = ROOT / "outputs"
METADATA_PATH = ROOT / "artifacts" / "model_metadata.json"
DATASET_URL = "https://archive.ics.uci.edu/dataset/228/sms+spam+collection"
MODEL_NAMES = {
    "dummy_most_frequent": "Majority baseline",
    "multinomial_nb": "Multinomial NB",
    "logistic_regression": "Logistic Regression",
    "linear_svc": "Linear SVM",
}
METRICS = {
    "accuracy": "Accuracy",
    "spam_precision": "Spam precision",
    "spam_recall": "Spam recall",
    "spam_f1": "Spam F1",
    "balanced_accuracy": "Balanced accuracy",
    "ham_recall": "Ham recall",
    "roc_auc": "ROC-AUC",
    "average_precision": "Average precision",
}
CONDITIONS = {
    "original": "Original",
    "uppercase": "Uppercase",
    "extra_whitespace": "Extra whitespace",
    "extra_punctuation": "Extra punctuation",
    "misspelling": "Misspelling",
    "substitution": "Character substitution",
}


def read_report(path):
    try:
        report = json.loads(path.read_bytes())
    except (OSError, ValueError):
        return {}
    return report if isinstance(report, dict) else {}


def format_count(value):
    if type(value) is not int or value < 0:
        raise ValueError("Invalid count.")
    return f"{value:,}"


def format_rate(value):
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError("Invalid metric.")
    return f"{value:.2%}"


def display_figure(path, description):
    try:
        with Image.open(path) as image:
            image.verify()
    except (OSError, ValueError, SyntaxError):
        st.caption(f"{description} figure unavailable.")
    else:
        st.image(str(path), caption=description, alt=description, width="stretch")


def headline_metrics(row):
    values = [format_rate(row[key]) for key in METRICS]
    for offset in range(0, len(values), 4):
        for column, label, value in zip(
            st.columns(4), list(METRICS.values())[offset:offset + 4], values[offset:offset + 4], strict=True,
        ):
            column.metric(label, value, border=True)


def render_held_out(evaluation, metadata):
    results = {}
    try:
        results = {row["model_id"]: row for row in evaluation["test_metrics"]}
        frozen = evaluation["selected_model_id"]
        selected = results[frozen]
        test_size = format_count(evaluation["test"]["record_count"])
        headline_metrics(selected)
    except (KeyError, TypeError, ValueError):
        try:
            selected = metadata["reference_held_out_metrics"]
            frozen = metadata["model_id"]
            test_size = format_count(sum(selected[key] for key in ("tn", "fp", "fn", "tp")))
            headline_metrics(selected)
        except (KeyError, TypeError, ValueError):
            st.warning("Held-out metrics unavailable. Restore the saved evaluation report or model metadata.")
            return
        st.caption("Headline metrics from the local model metadata.")

    st.caption(f"**{MODEL_NAMES.get(frozen, 'Frozen model')}** · Frozen production choice · {test_size} held-out messages")
    try:
        matrix = [
            {"Actual": "Ham", "Predicted ham": format_count(selected["tn"]), "Predicted spam": format_count(selected["fp"])},
            {"Actual": "Spam", "Predicted ham": format_count(selected["fn"]), "Predicted spam": format_count(selected["tp"])},
        ]
    except (KeyError, TypeError, ValueError):
        st.caption("Confusion matrix unavailable.")
    else:
        st.subheader("Frozen model confusion matrix")
        st.table(matrix, hide_index=True)

    try:
        rows = [{
            "Classifier": name,
            **{METRICS[key]: format_rate(results[model_id][key])
               for key in ("accuracy", "spam_precision", "spam_recall", "spam_f1")},
        } for model_id, name in MODEL_NAMES.items()]
    except (KeyError, TypeError, ValueError):
        st.caption("Four-model comparison unavailable.")
    else:
        st.subheader("Compare classifiers on the held-out set")
        st.table(rows, hide_index=True)
        if results["multinomial_nb"]["spam_f1"] > selected["spam_f1"] and frozen == "linear_svc":
            st.caption("Multinomial NB had the highest held-out spam F1. Linear SVM remains the production "
                       "model because selection was finalized on training cross-validation.")


def render_validation(evaluation):
    try:
        rows = [{
            "Classifier": MODEL_NAMES[row["model_id"]],
            "Training CV F1": format_rate(row["training_cv_f1"]),
            "Held-out F1": format_rate(row["test_f1"]),
        } for row in evaluation["cv_vs_test_spam_f1"]]
        if not rows:
            raise ValueError("Empty comparison.")
    except (KeyError, TypeError, ValueError):
        st.warning("Cross-validation comparison unavailable.")
    else:
        st.table(rows, hide_index=True)
        st.caption("Training CV used the tuned settings for the three learned models and the initial majority baseline.")
    directory = REPORTS_ROOT / "evaluation"
    display_figure(directory / "cv_vs_test_comparison.png", "Training cross-validation and held-out spam F1")
    display_figure(directory / "roc_curves.png", "Held-out ROC curves")
    display_figure(directory / "precision_recall_curves.png", "Held-out precision–recall curves")


def render_robustness():
    directory = REPORTS_ROOT / "robustness"
    robustness = read_report(directory / "robustness_summary.json")
    overlap = read_report(directory / "near_duplicate_summary.json")
    st.caption("Separate diagnostic experiments on the frozen model. Text changes can alter meaning.")
    try:
        rows = [{
            "Condition": CONDITIONS[row["condition"]],
            "Modified": format_count(row["modified_count"]),
            "All-message F1": format_rate(row["spam_f1"]),
            "Modified-only F1": "—" if row["modified_spam_f1"] is None else format_rate(row["modified_spam_f1"]),
            "Prediction flips": format_rate(row["prediction_flip_rate"]),
        } for row in robustness["results"]]
        if not rows:
            raise ValueError("Empty robustness results.")
    except (KeyError, TypeError, ValueError):
        st.warning("Robustness metrics unavailable.")
    else:
        st.table(rows, hide_index=True)
        st.caption("The original row gives the unchanged baseline. Modified-only F1 uses messages changed by each condition.")
    display_figure(directory / "robustness_comparison.png", "Controlled changes versus the original messages")

    try:
        challenge = robustness["challenge"]
        correct, total = format_count(challenge["correct"]), format_count(challenge["count"])
        st.write(f"**Illustrative multilingual challenge.** {correct} of {total} authored examples were correct. "
                 "The Roman Urdu and mixed-language examples illustrate language limitations in a small synthetic set.")
    except (KeyError, TypeError, ValueError):
        st.caption("Illustrative challenge results unavailable.")
    try:
        signatures = format_count(overlap["shared_normalized_signatures"])
        test = format_count(overlap["test_messages_with_shared_signature"])
        exact = format_count(overlap["exact_shared_messages"])
        st.write(f"**Template overlap.** {signatures} normalized signatures covered {test} test messages, "
                 f"with {exact} exact matches. The heuristic ignores case, whitespace variation, and digit values.")
    except (KeyError, TypeError, ValueError):
        st.caption("Template overlap diagnostic unavailable.")


def render_performance():
    st.header("Model performance")
    evaluation = read_report(REPORTS_ROOT / "evaluation" / "evaluation_summary.json")
    metadata = read_report(METADATA_PATH)
    held_out, validation, diagnostic = st.tabs(["Held-out results", "CV & curves", "Robustness"])
    with held_out:
        render_held_out(evaluation, metadata)
    with validation:
        render_validation(evaluation)
    with diagnostic:
        render_robustness()


def render_about():
    st.header("About and methodology")
    st.write("**Intelligent SMS Spam Detection Using Machine Learning and NLP**")
    report = read_report(REPORTS_ROOT / "preprocessing" / "split_summary.json")
    try:
        original = format_count(report["original"]["record_count"])
        cleaned = format_count(report["cleaned"]["record_count"])
        removed = format_count(report["duplicates_removed"]["total"])
        train = format_count(report["train"]["record_count"])
        test = format_count(report["test"]["record_count"])
        st.write(f"The UCI SMS Spam Collection had {original} messages. Removing {removed} exact label-message "
                 f"duplicates left {cleaned}. A stratified split allocated {train} to training and {test} to testing.")
    except (KeyError, TypeError, ValueError):
        st.write("Exact label-message duplicates were removed before a stratified train/test split. "
                 "Dataset counts are unavailable.")
    st.write(f"Almeida, T. and Hidalgo, J. (2011). [UCI SMS Spam Collection]({DATASET_URL}), CC BY 4.0.")
    st.write(
        "TF-IDF learns word and phrase weights inside each training fold. The majority baseline, Multinomial "
        "Naive Bayes, Logistic Regression, and Linear SVM were compared on five stratified folds. A parameter "
        "grid tuned the three learned models. Highest mean spam F1 in training CV selected the frozen Linear SVM."
    )
    with st.container(border=True):
        st.subheader("Responsible use and privacy")
        st.write("False positives and missed spam are possible. Language and vocabulary variation and overlapping "
                 "templates limit generalization. Treat a prediction as one signal and use your own judgment.")
        st.write("Signed SVM margins indicate direction. Probability estimates would require calibration.")
        st.write("Inference runs locally and offline. Submitted messages stay in session memory and are cleared "
                 "when you reset the scanner or leave it. The app does not log or persist submitted messages.")
