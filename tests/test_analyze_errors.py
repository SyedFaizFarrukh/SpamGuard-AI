"""Controlled perturbation, descriptive analysis, and output privacy tests."""

from random import Random

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src import analyze_errors as analysis
from src.models import build_pipelines


@pytest.mark.parametrize("condition", analysis.CONDITIONS)
def test_perturbations_are_reproducible(condition):
    message = "Alphabet exercise starts now"
    first = analysis.perturb_message(message, condition, Random(42))
    assert first == analysis.perturb_message(message, condition, Random(42))
    assert (first == message) == (condition == "original")
    if condition == "uppercase":
        assert first == message.upper()


@pytest.mark.parametrize("condition", ["misspelling", "substitution"])
def test_word_edits_skip_urls_and_short_words(condition):
    text = "Go to https://example.invalid/alphabet"
    assert analysis.perturb_message(text, condition, Random(42)) == text


def test_robustness_counts_overall_and_modified_subset_flips():
    row = analysis.robustness_row("example", [0, 0, 1, 1], [0, 0, 1, 0], [0, 1, 1, 1],
                                 [False, True, False, True])
    assert row["modified_count"] == 2
    assert row["modified_percentage"] == 50
    assert row["prediction_agreement"] == row["prediction_flip_rate"] == 0.5
    assert row["modified_prediction_flip_rate"] == 1.0
    assert row["spam_recall_delta_pp"] == 50
    assert row["modified_spam_recall_delta_pp"] == 100


def test_template_diagnostic_distinguishes_exact_and_normalized_overlap():
    assert analysis.normalize_template("  RéPLY\t555  NOW!") == "réply {digits} now!"
    result = analysis.near_duplicate_counts(["Claim 42 now", "same"], ["claim 91 NOW", "same", "other"])
    assert result["exact_shared_messages"] == 1
    assert result["shared_normalized_signatures"] == 2
    assert result["test_messages_with_nonexact_normalized_match"] == 1


def test_counts_and_oov_are_aggregated_by_confusion_category():
    model = build_pipelines()["linear_svc"].fit(["team meeting", "free prize"], [0, 1])
    rows, _ = analysis.error_characteristics(
        model.named_steps["tfidf"], ["team meeting", "UNKNOWN £5!", "rare", "free prize"],
        [0, 0, 1, 1], [0, 1, 0, 1], [-1.0, 0.5, -0.5, 1.0],
    )
    counts = {row["category"]: row for row in rows}
    assert {name: row["count"] for name, row in counts.items()} == dict.fromkeys(analysis.ERROR_CATEGORIES.values(), 1)
    assert counts["false_positive"]["has_currency_count"] == counts["false_positive"]["has_digit_count"] == 1
    assert counts["false_negative"]["out_of_vocabulary_share_mean"] == 1.0
    assert counts["true_positive"]["out_of_vocabulary_share_mean"] == 0.0


def test_analysis_saves_aggregates_without_private_source_text(tmp_path, monkeypatch):
    train = pd.DataFrame({
        "message": ["office meeting noumenon", "family dinner", "free prize zirconium", "free offer cerulean"],
        "target": [0, 0, 1, 1],
    })
    test = pd.DataFrame({
        "message": ["private sentinel not for publication", "free cash example"], "target": [0, 1],
    })
    model = build_pipelines()["linear_svc"].fit(train["message"], train["target"])
    predictions = model.predict(test["message"])
    scores = model.decision_function(test["message"])
    reference, _, _ = analysis.classification_metrics(test["target"], predictions, scores)
    model_id = "linear_svc"
    reference.update({"model_id": model_id, "score_method": "decision_function"})
    monkeypatch.setattr(analysis, "fit_frozen_model", lambda: (model, train, {"model_id": model_id}, "config"))
    monkeypatch.setattr(analysis, "load_training_data", lambda path: (test, "checksum"))
    monkeypatch.setattr(analysis, "load_reference_evaluation", lambda settings: {
        "partition_sha256": {"test.csv": "checksum"}, "test_metrics": [reference],
    })
    monkeypatch.setattr(analysis, "OUTPUT_DIRECTORY", tmp_path)
    _, result = analysis.run_analysis()
    assert len(result["results"]) == len(analysis.CONDITIONS)
    assert set(path.name for path in tmp_path.iterdir()) == {
        "error_analysis.json", "error_characteristics.csv", "robustness_results.csv", "robustness_summary.json",
        "challenge_results.csv", "near_duplicate_summary.json", "robustness_comparison.png",
        "error_margin_distribution.png",
    }
    for path in tmp_path.iterdir():
        if path.suffix == ".png":
            with Image.open(path) as image:
                assert min(image.info["dpi"]) >= 240
        else:
            body = path.read_text(encoding="utf-8")
            assert all(message not in body for message in np.r_[train["message"], test["message"]])
    assert pd.read_csv(tmp_path / "challenge_results.csv")["example_type"].eq("illustrative_synthetic").all()
