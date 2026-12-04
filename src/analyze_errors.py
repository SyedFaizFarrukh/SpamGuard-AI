"""Describe errors and controlled perturbations for the frozen SpamGuard model."""

import json
import random
import re
import sys
import unicodedata
from io import BytesIO
from math import isclose

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from .evaluate import TEST_CSV_PATH, classification_metrics, positive_scores
from .models import RANDOM_STATE
from .preprocessing import LABEL_ENCODING, PROJECT_ROOT, _write_bytes
from .serialize_model import fit_frozen_model, load_reference_evaluation
from .train import load_training_data


OUTPUT_DIRECTORY = PROJECT_ROOT / "outputs" / "robustness"
SPAM = LABEL_ENCODING["spam"]
URL = re.compile(r"(?:\b(?:https?://|www\.)\S+|\b[\w.-]+\.(?:com|org|net|co\.uk)\b)", re.I)
WORD = re.compile(r"\b[A-Za-z]{5,}\b")
SUBSTITUTIONS = {"a": "@", "e": "3", "i": "1", "o": "0", "s": "5"}
CONDITIONS = {
    "original": "Original",
    "uppercase": "Uppercase",
    "extra_whitespace": "Extra whitespace",
    "extra_punctuation": "Extra punctuation",
    "misspelling": "Misspelling",
    "substitution": "Substitution",
}
ERROR_CATEGORIES = {
    (0, 0): "true_negative", (0, 1): "false_positive",
    (1, 0): "false_negative", (1, 1): "true_positive",
}

# Manually authored diagnostics. No source messages are copied into this set.
CHALLENGE = [
    ("ham_with_spam_terms", "ham", "Please check whether the library free prize display needs a new label."),
    ("ham_with_spam_terms", "ham", "The rehearsal offer includes free tea for our volunteers."),
    ("unusual_spam_vocabulary", "spam", "Release a velvet parcel of unexpected riches by sending a handling payment."),
    ("unusual_spam_vocabulary", "spam", "Your moonstone stipend awaits. Open the private cabinet and submit a service fee."),
    ("roman_urdu", "ham", "Kal shaam chai pe milna hai, ghar se nikal kar bata dena."),
    ("roman_urdu", "spam", "Aap ka inaam tayyar hai, raqam lene ke liye abhi jawab bhejein."),
    ("mixed_language", "ham", "Team meeting kal subah hai, please apni notes saath lana."),
    ("mixed_language", "spam", "Aap ka voucher is ready. Send a processing fee to unlock it."),
]


def perturb_message(message, condition, rng):
    """Change text without consulting any label, score, or prediction."""
    if condition == "original":
        return message
    if condition == "uppercase":
        return message.upper()
    if condition == "extra_whitespace":
        return "  " + re.sub(r"\s+", "   ", message) + "  "
    if condition == "extra_punctuation":
        return message + " !!!"
    if condition not in {"misspelling", "substitution"}:
        raise ValueError(f"Unknown perturbation: {condition}")

    url_spans = [match.span() for match in URL.finditer(message)]
    eligible = []
    for word in WORD.finditer(message):
        if any(word.start() < end and word.end() > start for start, end in url_spans):
            continue
        text = word.group()
        if condition == "misspelling":
            positions = [i for i in range(1, len(text) - 2) if text[i].lower() != text[i + 1].lower()]
        else:
            positions = [i for i, character in enumerate(text) if character.lower() in SUBSTITUTIONS]
        if positions:
            eligible.append((word, positions))
    if not eligible:
        return message
    word, positions = rng.choice(eligible)
    text = word.group()
    i = rng.choice(positions)
    if condition == "misspelling":
        replacement = text[:i] + text[i + 1] + text[i] + text[i + 2:]
    else:
        replacement = text[:i] + SUBSTITUTIONS[text[i].lower()] + text[i + 1:]
    return message[:word.start()] + replacement + message[word.end():]


def classification_scores(targets, predictions):
    return {
        "accuracy": accuracy_score(targets, predictions),
        "spam_precision": precision_score(targets, predictions, pos_label=SPAM, zero_division=0),
        "spam_recall": recall_score(targets, predictions, pos_label=SPAM, zero_division=0),
        "spam_f1": f1_score(targets, predictions, pos_label=SPAM, zero_division=0),
    }


def robustness_row(condition, targets, original, changed, modified):
    """Compare overall metrics and metrics on the same actually modified rows."""
    targets, original, changed, modified = map(np.asarray, (targets, original, changed, modified))
    changed_labels = changed != original
    modified_count = int(modified.sum())
    baseline = classification_scores(targets, original)
    metrics = classification_scores(targets, changed)
    subset_before = classification_scores(targets[modified], original[modified]) if modified_count else {}
    subset_after = classification_scores(targets[modified], changed[modified]) if modified_count else {}
    return {
        "condition": condition,
        "record_count": len(targets),
        "modified_count": modified_count,
        "modified_percentage": 100 * modified_count / len(targets),
        "modified_spam_count": int((targets[modified] == SPAM).sum()),
        "prediction_agreement": float((~changed_labels).mean()),
        "prediction_flip_rate": float(changed_labels.mean()),
        "modified_prediction_flip_rate": float(changed_labels[modified].mean()) if modified_count else None,
        **metrics,
        **{f"{metric}_delta_pp": 100 * (value - baseline[metric]) for metric, value in metrics.items()},
        **{f"modified_{metric}": subset_after.get(metric) for metric in metrics},
        **{f"modified_{metric}_delta_pp": 100 * (subset_after[metric] - subset_before[metric])
           if modified_count else None for metric in metrics},
    }


def run_perturbations(pipeline, messages, targets, original):
    rows = []
    for condition in CONDITIONS:
        rng = random.Random(RANDOM_STATE)
        transformed = [perturb_message(message, condition, rng) for message in messages]
        modified = np.array([before != after for before, after in zip(messages, transformed, strict=True)])
        predictions = original if condition == "original" else pipeline.predict(transformed)
        rows.append(robustness_row(condition, targets, original, predictions, modified))
    return rows


def error_characteristics(vectorizer, messages, targets, predictions, margins):
    """Aggregate lexical characteristics and decision scores by confusion category."""
    analyzer = vectorizer.build_analyzer()
    vocabulary = vectorizer.vocabulary_
    records = []
    for message, target, prediction, margin in zip(messages, targets, predictions, margins, strict=True):
        features = analyzer(message)
        punctuation = sum(unicodedata.category(character).startswith("P") for character in message)
        records.append({
            "category": ERROR_CATEGORIES[target, prediction],
            "characters": len(message),
            "words": len(message.split()),
            "has_digit": any(character.isdigit() for character in message),
            "has_url": bool(URL.search(message)),
            "has_currency": any(unicodedata.category(character) == "Sc" for character in message),
            "punctuation_per_100_chars": 100 * punctuation / len(message),
            "margin": margin,
            "out_of_vocabulary_share": sum(feature not in vocabulary for feature in features) / len(features)
            if features else None,
        })
    frame = pd.DataFrame(records)
    rows = []
    for name in ERROR_CATEGORIES.values():
        group = frame.loc[frame["category"].eq(name)]
        row = {"category": name, "count": len(group)}
        for column in ("characters", "words", "punctuation_per_100_chars", "margin", "out_of_vocabulary_share"):
            values = group[column].dropna()
            row[f"{column}_mean"] = float(values.mean()) if len(values) else None
            row[f"{column}_median"] = float(values.median()) if len(values) else None
        row["messages_with_analyzed_features"] = int(group["out_of_vocabulary_share"].count())
        for column in ("has_digit", "has_url", "has_currency"):
            row[f"{column}_count"] = int(group[column].sum())
            row[f"{column}_percentage"] = 100 * int(group[column].sum()) / len(group) if len(group) else None
        rows.append(row)
    return rows, frame


def normalize_template(message):
    """Collapse case, whitespace and runs of digits for a lightweight overlap check."""
    return " ".join(re.sub(r"\d+", "{digits}", message.casefold()).split())


def near_duplicate_counts(training, test):
    train_text = set(training)
    test_text = set(test)
    train_keys = {normalize_template(message) for message in training}
    test_keys = {normalize_template(message) for message in test}
    shared = train_keys & test_keys
    return {
        "method": "Unicode casefold; replace each digit run with {digits}; collapse whitespace.",
        "exact_shared_messages": len(train_text & test_text),
        "shared_normalized_signatures": len(shared),
        "training_messages_with_shared_signature": sum(normalize_template(message) in shared for message in training),
        "test_messages_with_shared_signature": sum(normalize_template(message) in shared for message in test),
        "test_messages_with_nonexact_normalized_match": sum(
            normalize_template(message) in shared and message not in train_text for message in test
        ),
        "limitation": "Matches can be coincidental and the heuristic misses other near duplicates.",
    }


def evaluate_challenge(pipeline):
    messages = [message for _, _, message in CHALLENGE]
    predictions = pipeline.predict(messages)
    margins, _ = positive_scores(pipeline, messages)
    names = {target: name for name, target in LABEL_ENCODING.items()}
    return [
        {"example_type": "illustrative_synthetic", "category": category, "message": message,
         "expected_label": expected, "predicted_label": names[prediction], "decision_margin": float(margin)}
        for (category, expected, message), prediction, margin in zip(CHALLENGE, predictions, margins, strict=True)
    ]


def robustness_plot(rows):
    figure = Figure(figsize=(10, 6.2), layout="constrained")
    f1_ax, flip_ax = figure.subplots(2, 1, sharex=True)
    x = np.arange(len(rows))
    for ax, field, ylabel, color in (
        (f1_ax, "spam_f1", "Spam F1 (%)", "#187873"),
        (flip_ax, "prediction_flip_rate", "Prediction flips (%)", "#9A4A28"),
    ):
        values = [100 * row[field] for row in rows]
        bars = ax.bar(x, values, color=color, width=0.62)
        ax.bar_label(bars, fmt="%.2f", padding=3)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
    f1_ax.set(ylim=(0, 111), yticks=range(0, 101, 25))
    flip_ax.set_ylim(0, max(1, max(row["prediction_flip_rate"] for row in rows) * 120))
    f1_ax.set_title("Controlled perturbations of the UCI held-out messages")
    flip_ax.set_xticks(x, [CONDITIONS[row["condition"]] for row in rows])
    return figure


def margin_plot(frame):
    figure = Figure(figsize=(9, 6.4), layout="constrained")
    figure.suptitle("Signed Linear SVM margins by confusion category")
    extent = max(frame["margin"].abs().max(), 0.1)
    bins = np.linspace(-extent, extent, 25)
    bins[len(bins) // 2] = 0
    for ax, category in zip(figure.subplots(2, 2, sharex=True).flat, ERROR_CATEGORIES.values(), strict=True):
        values = frame.loc[frame["category"].eq(category), "margin"]
        ax.hist(values, bins=bins, color="#9A4A28" if category.startswith("false") else "#187873")
        ax.axvline(0, color="#526173", linestyle="--", linewidth=1)
        ax.set(title=f"{category.replace('_', ' ').title()} (n={len(values)})",
               xlabel="Signed margin toward spam", ylabel="Messages")
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
    return figure


def run_analysis():
    pipeline, training, configuration, config_hash = fit_frozen_model()
    evaluation = load_reference_evaluation(configuration)
    test, test_hash = load_training_data(TEST_CSV_PATH)
    if test_hash != evaluation["partition_sha256"]["test.csv"]:
        raise ValueError("Held-out CSV checksum differs from the reference evaluation.")
    messages, targets = test["message"].tolist(), test["target"].to_numpy()
    predictions = pipeline.predict(messages)
    margins, score_method = positive_scores(pipeline, messages)
    metrics, matrix, _ = classification_metrics(targets, predictions, margins)
    model_id = configuration["model_id"]
    reference = next(row for row in evaluation["test_metrics"] if row["model_id"] == model_id)
    if score_method != reference["score_method"] or any(
        not isclose(value, reference[key], abs_tol=1e-12, rel_tol=0) for key, value in metrics.items()
    ):
        raise ValueError("The rebuilt model did not reproduce its official held-out metrics.")

    characteristics, frame = error_characteristics(
        pipeline.named_steps["tfidf"], messages, targets, predictions, margins,
    )
    robustness = run_perturbations(pipeline, messages, targets, predictions)
    challenge = evaluate_challenge(pipeline)
    near_duplicates = near_duplicate_counts(training["message"].tolist(), messages)
    error_summary = {
        "model_id": model_id, "frozen_configuration_sha256": config_hash,
        "partition_sha256": evaluation["partition_sha256"],
        "official_metrics_reproduced": True, "held_out_metrics": metrics,
        "confusion_label_order": [0, 1], "confusion_matrix": matrix, "characteristics": characteristics,
        "limitation": "Descriptive associations do not establish causes of individual errors.",
    }
    robustness_summary = {
        "model_id": model_id, "random_seed": RANDOM_STATE, "test_csv_sha256": test_hash,
        "results": robustness,
        "challenge": {
            "type": "illustrative_synthetic",
            "count": len(challenge),
            "correct": sum(row["expected_label"] == row["predicted_label"] for row in challenge),
        },
        "limitation": "Perturbations can change meaning. The challenge examples are illustrative.",
    }
    files = {}
    for filename, report in (
        ("error_analysis.json", error_summary), ("robustness_summary.json", robustness_summary),
        ("near_duplicate_summary.json", near_duplicates),
    ):
        files[filename] = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode()
    for filename, rows in (
        ("error_characteristics.csv", characteristics), ("robustness_results.csv", robustness),
        ("challenge_results.csv", challenge),
    ):
        files[filename] = pd.DataFrame(rows).to_csv(index=False, lineterminator="\n").encode()
    for filename, figure in (
        ("robustness_comparison.png", robustness_plot(robustness)),
        ("error_margin_distribution.png", margin_plot(frame)),
    ):
        image = BytesIO()
        figure.savefig(image, format="png", dpi=240, facecolor="white")
        files[filename] = image.getvalue()
    for filename, content in files.items():
        _write_bytes(OUTPUT_DIRECTORY / filename, content)
    return error_summary, robustness_summary


def main():
    try:
        errors, robustness = run_analysis()
    except (OSError, ValueError) as error:
        print(f"Analysis failed: {error}", file=sys.stderr)
        return 1
    print(f"Reproduced {errors['model_id']} held-out metrics and ran {len(robustness['results'])} conditions.")
    print("Wrote aggregate results and synthetic challenge outputs in outputs/robustness/.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
