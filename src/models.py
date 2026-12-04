"""Text classification pipelines for the initial training comparison."""

from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


RANDOM_STATE = 42


def build_text_pipeline(classifier):
    """Give each classifier a fresh vectorizer with the shared starting settings."""
    vectorizer = TfidfVectorizer(
        lowercase=True, ngram_range=(1, 1), min_df=1, smooth_idf=True, norm="l2",
    )
    return Pipeline([("tfidf", vectorizer), ("classifier", classifier)])


def build_pipelines():
    """Return the four unfitted pipelines in reporting order."""
    classifiers = {
        "dummy_most_frequent": DummyClassifier(strategy="most_frequent"),
        "multinomial_nb": MultinomialNB(),
        # Liblinear supports sparse binary classification and uses the fixed seed.
        "logistic_regression": LogisticRegression(
            solver="liblinear", random_state=RANDOM_STATE, max_iter=2000,
        ),
        "linear_svc": LinearSVC(dual="auto", random_state=RANDOM_STATE, max_iter=5000),
    }
    return {name: build_text_pipeline(classifier) for name, classifier in classifiers.items()}
