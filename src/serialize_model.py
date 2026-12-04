"""Fit and serialize the frozen SpamGuard pipeline using training data only."""

import json
import platform
import sys
from hashlib import sha256
from io import BytesIO

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn

from .predict import MODEL_PATH
from .preprocessing import LABEL_ENCODING, PROJECT_ROOT, _class_distribution, _write_bytes
from .train import TRAIN_CSV_PATH, describe_pipeline, load_training_data
from .tune import OUTPUT_DIRECTORY as TUNING_DIRECTORY, build_selected_pipeline


CONFIG_PATH = TUNING_DIRECTORY / "selected_model_config.json"
EVALUATION_PATH = PROJECT_ROOT / "outputs" / "evaluation" / "evaluation_summary.json"
METADATA_PATH = MODEL_PATH.with_name("model_metadata.json")


def fit_frozen_model():
    """Rebuild the recorded pipeline and fit it on the matching train.csv."""
    config_bytes = CONFIG_PATH.read_bytes()
    configuration = json.loads(config_bytes)
    training, checksum = load_training_data(TRAIN_CSV_PATH)
    if checksum != configuration["training_csv_sha256"]:
        raise ValueError("Training CSV checksum differs from the frozen model configuration.")
    pipeline = build_selected_pipeline(configuration)
    if describe_pipeline(pipeline) != configuration["effective_pipeline_parameters"]:
        raise ValueError("Rebuilt pipeline parameters differ from the frozen configuration.")
    pipeline.fit(training["message"], training["target"])
    return pipeline, training, configuration, sha256(config_bytes).hexdigest()


def load_reference_evaluation(configuration):
    evaluation = json.loads(EVALUATION_PATH.read_bytes())
    model_id = configuration["model_id"]
    if (
        evaluation["selected_model_id"] != model_id
        or evaluation["model_parameters"][model_id] != configuration["effective_pipeline_parameters"]
        or evaluation["partition_sha256"]["train.csv"] != configuration["training_csv_sha256"]
        or evaluation["selection_criterion"]["metric"] != configuration["selection_metric"]
        or evaluation["selection_criterion"]["mean_spam_f1"] != configuration["mean_spam_f1"]
    ):
        raise ValueError("The reference evaluation does not match the frozen model.")
    return evaluation


def run_serialization():
    """Write a verified Joblib artifact and aggregate training metadata."""
    pipeline, training, config, config_hash = fit_frozen_model()
    evaluation = load_reference_evaluation(config)
    model_bytes = BytesIO()
    joblib.dump(pipeline, model_bytes, compress=3)
    content = model_bytes.getvalue()
    # Deserialize only the bytes just generated locally and check the full training partition.
    restored = joblib.load(BytesIO(content))
    messages = training["message"]
    if not (
        np.array_equal(pipeline.predict(messages), restored.predict(messages))
        and np.array_equal(pipeline.decision_function(messages), restored.decision_function(messages))
    ):
        raise ValueError("The serialized pipeline did not reproduce predictions and margins exactly.")

    model_id = config["model_id"]
    metadata = {
        "model_id": model_id,
        "selected_parameter_overrides": config["parameters"],
        "effective_pipeline_parameters": describe_pipeline(pipeline),
        "label_encoding": LABEL_ENCODING,
        "training": _class_distribution(training),
        "training_csv_sha256": config["training_csv_sha256"],
        "frozen_configuration_sha256": config_hash,
        "model_artifact_sha256": sha256(content).hexdigest(),
        "feature_vocabulary_size": len(pipeline.named_steps["tfidf"].vocabulary_),
        "versions": {
            "python": platform.python_version(), "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__, "numpy": np.__version__,
            "scipy": scipy.__version__, "pandas": pd.__version__,
        },
        "selection_criterion": evaluation["selection_criterion"],
        "reference_held_out_metrics": next(
            row for row in evaluation["test_metrics"] if row["model_id"] == model_id
        ),
    }
    metadata_bytes = (json.dumps(metadata, indent=2, allow_nan=False) + "\n").encode()
    _write_bytes(MODEL_PATH, content)
    _write_bytes(METADATA_PATH, metadata_bytes)
    return metadata


def main():
    try:
        metadata = run_serialization()
    except (OSError, ValueError) as error:
        print(f"Serialization failed: {error}", file=sys.stderr)
        return 1
    print(f"Saved {metadata['model_id']} with {metadata['feature_vocabulary_size']:,} features in artifacts/.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
