"""Pipeline construction and binary prediction tests."""

import pytest
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.models import build_pipelines


CLASSIFIERS = {
    "dummy_most_frequent": DummyClassifier,
    "multinomial_nb": MultinomialNB,
    "logistic_regression": LogisticRegression,
    "linear_svc": LinearSVC,
}


@pytest.mark.parametrize("model_id", CLASSIFIERS)
def test_pipeline_construction_and_binary_prediction(model_id):
    pipelines = build_pipelines()
    assert set(pipelines) == set(CLASSIFIERS)
    pipeline = pipelines[model_id]
    assert isinstance(pipeline, Pipeline)
    assert list(pipeline.named_steps) == ["tfidf", "classifier"]
    vectorizer = pipeline.named_steps["tfidf"]
    classifier = pipeline.named_steps["classifier"]
    assert isinstance(vectorizer, TfidfVectorizer)
    assert isinstance(classifier, CLASSIFIERS[model_id])
    assert vectorizer.lowercase and vectorizer.smooth_idf
    assert vectorizer.ngram_range == (1, 1)
    assert vectorizer.min_df == 1 and vectorizer.norm == "l2"
    assert len({id(item.named_steps["tfidf"]) for item in pipelines.values()}) == 4

    messages = ["meeting today", "meeting tomorrow", "family dinner", "free offer", "free prize"]
    pipeline.fit(messages, [0, 0, 0, 1, 1])
    assert pipeline.classes_.tolist() == [0, 1]
    predictions = pipeline.predict(["meeting today", "free prize"])
    expected = [0, 0] if model_id == "dummy_most_frequent" else [0, 1]
    assert predictions.tolist() == expected
