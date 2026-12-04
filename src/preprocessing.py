"""Validate, deduplicate, and split the local UCI SMS Spam Collection."""

import json
import sys
from hashlib import sha256
from io import StringIO
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
from sklearn.model_selection import train_test_split

from .download_data import DATASET_NAME, RAW_DIRECTORY, verify_file


PROJECT_ROOT = RAW_DIRECTORY.parents[1]
RAW_DATASET_PATH = RAW_DIRECTORY / DATASET_NAME
PROCESSED_DIRECTORY = PROJECT_ROOT / "data" / "processed"
SUMMARY_PATH = PROJECT_ROOT / "outputs" / "preprocessing" / "split_summary.json"
LABEL_ENCODING = {"ham": 0, "spam": 1}
TEXT_COLUMNS = ["label", "message"]
SPLIT_OPTIONS = {"test_size": 0.20, "random_state": 42, "shuffle": True}


def load_dataset(path=RAW_DATASET_PATH):
    """Return validated label/message rows and the SHA-256 of the input bytes."""
    path = Path(path)
    try:
        content = path.read_bytes()
    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"Dataset file missing: {path}. See data/README.md for acquisition instructions."
        ) from error

    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError("The dataset must be valid UTF-8.") from error

    records = []
    first_message_labels = {}
    # Normalize line endings only. Preserve every character within the message.
    for line_number, line in enumerate(StringIO(text, newline=None), start=1):
        label, tab, message = line.removesuffix("\n").partition("\t")
        if not tab:
            raise ValueError(f"Line {line_number}: malformed record (missing tab separator).")
        if not label.strip():
            raise ValueError(f"Line {line_number}: missing or blank label.")
        if label not in LABEL_ENCODING:
            raise ValueError(f"Line {line_number}: invalid label (expected ham or spam).")
        if not message.strip():
            raise ValueError(f"Line {line_number}: missing or blank message.")
        first_label, first_line = first_message_labels.setdefault(message, (label, line_number))
        if label != first_label:
            raise ValueError(
                f"Lines {first_line} and {line_number}: identical message has conflicting labels."
            )
        records.append((label, message))

    if not records:
        raise ValueError("The dataset contains no records.")
    if path.resolve() == RAW_DATASET_PATH:
        verify_file(DATASET_NAME, content)
    return pd.DataFrame(records, columns=TEXT_COLUMNS, dtype="string"), sha256(content).hexdigest()


def clean_dataset(records):
    """Keep the first exact pair, reset the index, and add integer targets."""
    cleaned = records.drop_duplicates(subset=TEXT_COLUMNS, keep="first", ignore_index=True)
    return cleaned.assign(target=cleaned["label"].map(LABEL_ENCODING).astype(int))


def split_dataset(cleaned):
    """Return reproducible train and held-out test DataFrames from unique rows."""
    if cleaned["message"].duplicated().any():
        raise ValueError("Splitting requires unique messages. Validate and deduplicate the data first.")
    targets = set(LABEL_ENCODING.values())
    if set(cleaned["target"]) != targets:
        raise ValueError("Splitting requires both binary target classes.")

    train, test = train_test_split(cleaned, **SPLIT_OPTIONS, stratify=cleaned["target"])
    if set(train["target"]) != targets or set(test["target"]) != targets:
        raise ValueError("The stratified split must contain both classes in each partition.")
    if _overlapping_messages(train, test):
        raise ValueError("Identical messages occur in both partitions.")
    return train.reset_index(drop=True), test.reset_index(drop=True)


def _overlapping_messages(train, test):
    return len(set(train["message"]).intersection(test["message"]))


def _class_distribution(records):
    counts = records["label"].value_counts()
    class_counts = {label: int(counts.get(label, 0)) for label in LABEL_ENCODING}
    return {
        "record_count": len(records),
        "class_counts": class_counts,
        "class_percentages": {
            label: 100 * count / len(records) for label, count in class_counts.items()
        },
    }


def _write_bytes(path, content):
    # Stage each file beside its destination so replacement publishes complete bytes.
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        temporary_path.write_bytes(content)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def run_preprocessing():
    """Write the three local CSVs and return their aggregate verification summary."""
    records, raw_checksum = load_dataset()
    cleaned = clean_dataset(records)
    train, test = split_dataset(cleaned)

    original_distribution = _class_distribution(records)
    cleaned_distribution = _class_distribution(cleaned)
    duplicate_counts = {
        label: original_distribution["class_counts"][label] - cleaned_distribution["class_counts"][label]
        for label in LABEL_ENCODING
    }
    csv_checksums = {}
    for filename, partition in (("cleaned.csv", cleaned), ("train.csv", train), ("test.csv", test)):
        content = partition.to_csv(index=False, lineterminator="\n").encode("utf-8")
        _write_bytes(PROCESSED_DIRECTORY / filename, content)
        csv_checksums[filename] = sha256(content).hexdigest()

    summary = {
        "raw_dataset_sha256": raw_checksum,
        "original": original_distribution,
        "duplicates_removed": {"total": sum(duplicate_counts.values()), "by_class": duplicate_counts},
        "cleaned": cleaned_distribution,
        "label_encoding": LABEL_ENCODING,
        "split_configuration": {**SPLIT_OPTIONS, "stratify": "target"},
        "train": _class_distribution(train),
        "test": _class_distribution(test),
        "overlapping_messages": _overlapping_messages(train, test),
        "processed_csv_sha256": csv_checksums,
    }
    summary_bytes = (json.dumps(summary, indent=2, allow_nan=False) + "\n").encode("utf-8")
    _write_bytes(SUMMARY_PATH, summary_bytes)
    return summary


def main():
    try:
        summary = run_preprocessing()
    except (OSError, ValueError) as error:
        print(f"Preprocessing failed: {error}", file=sys.stderr)
        return 1

    original = summary["original"]["record_count"]
    removed = summary["duplicates_removed"]["total"]
    train = summary["train"]["record_count"]
    test = summary["test"]["record_count"]
    print(f"Original: {original:,}. Exact duplicates removed: {removed:,}. Train: {train:,}. Test: {test:,}.")
    print("Wrote local CSVs in data/processed/ and aggregate statistics in outputs/preprocessing/.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
