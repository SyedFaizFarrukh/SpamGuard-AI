"""Unit and UCI integration tests for data validation, cleaning, and splitting."""

from collections import Counter
from hashlib import sha256

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from src.preprocessing import RAW_DATASET_PATH, clean_dataset, load_dataset, split_dataset


@pytest.fixture
def local_dataset(tmp_path):
    def write(content):
        path = tmp_path / "messages.tsv"
        path.write_bytes(content)
        return path

    return write


def test_load_valid_dataset(local_dataset):
    content = "ham\tCafé is open.\r\nspam\tCall 01234!\r\n".encode("utf-8")
    records, checksum = load_dataset(local_dataset(content))

    assert records.columns.tolist() == ["label", "message"]
    assert list(records.itertuples(index=False, name=None)) == [
        ("ham", "Café is open."),
        ("spam", "Call 01234!"),
    ]
    assert checksum == sha256(content).hexdigest()


def test_only_first_tab_is_a_separator(local_dataset):
    path = local_dataset(b"ham\t  Read\thttps://example.org/a?x=2!\t \n")

    records, _ = load_dataset(path)

    assert records.loc[0, "message"] == "  Read\thttps://example.org/a?x=2!\t "


@pytest.mark.parametrize(
    ("content", "error_message"),
    [
        (b"other\tSample\n", "invalid label"),
        (b" ham\tSample\n", "invalid label"),
        (b"\tSample\n", "missing or blank label"),
        (b"ham\t\n", "missing or blank message"),
        (b"ham\t \t \n", "missing or blank message"),
        (b"ham\n", "malformed record"),
        (b"ham\tSample\n\n", "malformed record"),
        (b"ham\tSample\nspam\tSample\n", "conflicting labels"),
        (b"ham\t\xff\n", "valid UTF-8"),
        (b"", "no records"),
    ],
)
def test_invalid_dataset_is_rejected(local_dataset, content, error_message):
    with pytest.raises(ValueError, match=error_message):
        load_dataset(local_dataset(content))


def test_missing_dataset_has_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Dataset file missing"):
        load_dataset(tmp_path / "missing.tsv")


def test_cleaning_keeps_first_occurrence_and_preserves_source(local_dataset):
    content = (
        b'spam\tVisit "https://example.org/42"!\n'
        b"ham\t  Keep the spaces  \n"
        b'spam\tVisit "https://example.org/42"!\n'
        b"ham\tKeep the spaces\n"
    )
    path = local_dataset(content)
    records, _ = load_dataset(path)
    original = records.copy(deep=True)

    cleaned = clean_dataset(records)

    assert list(cleaned.itertuples(index=False, name=None)) == [
        ("spam", 'Visit "https://example.org/42"!', 1),
        ("ham", "  Keep the spaces  ", 0),
        ("ham", "Keep the spaces", 0),
    ]
    assert cleaned.index.tolist() == [0, 1, 2]
    assert pd.api.types.is_integer_dtype(cleaned["target"])
    assert_frame_equal(records, original)
    assert path.read_bytes() == content


@pytest.fixture
def split_candidates(local_dataset):
    content = "".join(
        f"{label}\tExample {label} {number}\n"
        for label, count in (("ham", 40), ("spam", 10))
        for number in range(count)
    ).encode("utf-8")
    records, _ = load_dataset(local_dataset(content))
    return clean_dataset(records)


def test_split_repeats_identical_rows_in_identical_order(split_candidates):
    train, test = split_dataset(split_candidates)
    repeated_train, repeated_test = split_dataset(split_candidates)

    assert_frame_equal(train, repeated_train)
    assert_frame_equal(test, repeated_test)


def test_split_is_stratified_disjoint_and_preserves_alignment(split_candidates):
    train, test = split_dataset(split_candidates)

    assert train["target"].value_counts().to_dict() == {0: 32, 1: 8}
    assert test["target"].value_counts().to_dict() == {0: 8, 1: 2}
    assert set(train["message"]).isdisjoint(test["message"])
    combined = pd.concat([train, test]).sort_values("message").reset_index(drop=True)
    expected = split_candidates.sort_values("message").reset_index(drop=True)
    assert_frame_equal(combined, expected)


def test_split_rejects_duplicate_messages(split_candidates):
    with_duplicate = pd.concat([split_candidates, split_candidates.iloc[:1]], ignore_index=True)

    with pytest.raises(ValueError, match="requires unique messages"):
        split_dataset(with_duplicate)


def test_split_rejects_single_class(split_candidates):
    with pytest.raises(ValueError, match="requires both binary target classes"):
        split_dataset(split_candidates.loc[split_candidates["target"].eq(0)])


@pytest.mark.skipif(not RAW_DATASET_PATH.is_file(), reason="Acquire the UCI dataset to run this test.")
def test_real_uci_dataset_cleaning_and_split():
    raw = RAW_DATASET_PATH.read_bytes()
    source_pairs = Counter(tuple(line.split("\t", 1)) for line in raw.decode("utf-8").splitlines())
    original, checksum = load_dataset()
    cleaned = clean_dataset(original)
    train, test = split_dataset(cleaned)

    assert checksum == sha256(raw).hexdigest()
    assert len(original) == source_pairs.total()
    assert list(cleaned[["label", "message"]].itertuples(index=False, name=None)) == list(source_pairs)
    assert len(train) + len(test) == len(source_pairs)
    assert cleaned["message"].is_unique
    assert set(train["target"]) == set(test["target"]) == {0, 1}
    assert set(train["message"]).isdisjoint(test["message"])
    for label in ("ham", "spam"):
        clean_class_count = cleaned["label"].eq(label).sum()
        test_class_count = test["label"].eq(label).sum()
        assert abs(test_class_count - 0.20 * clean_class_count) <= 1
    assert RAW_DATASET_PATH.read_bytes() == raw
