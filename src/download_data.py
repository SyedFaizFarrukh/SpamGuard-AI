"""Download and verify the original UCI SMS Spam Collection."""

import sys
from collections import Counter, defaultdict
from hashlib import sha256
from http.client import HTTPException
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile
from zlib import error as ZlibError


DOWNLOAD_URL = "https://archive.ics.uci.edu/static/public/228/sms%2Bspam%2Bcollection.zip"
RAW_DIRECTORY = Path(__file__).resolve().parents[1] / "data" / "raw"
DATASET_NAME = "SMSSpamCollection"
EXPECTED_LABELS = ("ham", "spam")
MAX_ARCHIVE_BYTES = 1_000_000

# Sizes and SHA-256 hashes measured from the members of UCI's official ZIP.
EXPECTED_FILES = {
    DATASET_NAME: (
        477907,
        "7d039a24a6083ed9ef0f806ebad56bbb976e3aeb8de05669173bfdc4996c239d",
    ),
    "readme": (
        5868,
        "8753cd2d3cab68f80c8257851b8c2037778c267f55accb6fd1b5a2e32d36a84e",
    ),
}


def verify_file(name, content):
    expected_size, expected_hash = EXPECTED_FILES[name]
    if len(content) != expected_size or sha256(content).hexdigest() != expected_hash:
        raise ValueError(f"{name} does not match the verified UCI file (size or SHA-256).")


def download_archive():
    print(f"Downloading {DOWNLOAD_URL}", flush=True)
    try:
        with urlopen(DOWNLOAD_URL, timeout=30) as response:
            archive_bytes = response.read(MAX_ARCHIVE_BYTES + 1)
    except (OSError, HTTPException) as error:
        raise ValueError(f"Could not download the UCI archive: {error}") from error

    if len(archive_bytes) > MAX_ARCHIVE_BYTES:
        raise ValueError("The UCI archive exceeds the expected download size limit.")

    with ZipFile(BytesIO(archive_bytes)) as archive:
        # Allow only the two known root-level members. Never extract ZIP paths.
        if sorted(archive.namelist()) != sorted(EXPECTED_FILES):
            raise ValueError("The ZIP must contain exactly SMSSpamCollection and readme.")

        files = {}
        for name, (expected_size, _) in EXPECTED_FILES.items():
            if archive.getinfo(name).file_size != expected_size:
                raise ValueError(f"Unexpected uncompressed size for {name}.")
            with archive.open(name) as member:
                content = member.read(expected_size + 1)
            verify_file(name, content)
            files[name] = content
    return files


def acquire_dataset():
    missing_files = []
    local_files = {}
    for name in EXPECTED_FILES:
        path = RAW_DIRECTORY / name
        try:
            content = path.read_bytes()
        except FileNotFoundError:
            missing_files.append(name)
            continue
        try:
            verify_file(name, content)
        except ValueError as error:
            raise ValueError(f"{error} Move {path} aside and rerun to restore it.") from error
        local_files[name] = content

    if not missing_files:
        print("Verified existing UCI dataset and documentation. No download needed.")
        return local_files[DATASET_NAME]

    files = download_archive()
    RAW_DIRECTORY.mkdir(parents=True, exist_ok=True)
    # Temporary files in data/raw inherit its permissions on Windows.
    for name in missing_files:
        with NamedTemporaryFile(dir=RAW_DIRECTORY, delete=False) as staging_file:
            staging_path = Path(staging_file.name)
        try:
            staging_path.write_bytes(files[name])
            staging_path.replace(RAW_DIRECTORY / name)
        finally:
            staging_path.unlink(missing_ok=True)
    print(f"Downloaded and verified UCI files in {RAW_DIRECTORY}.")
    return files[DATASET_NAME]


def report_statistics(content):
    labels = Counter()
    records = Counter()
    labels_by_message = defaultdict(set)
    blank = Counter()
    missing = Counter()
    malformed = 0

    # Remove only the line ending. Preserve spaces and any further tabs in the SMS.
    for line in StringIO(content.decode("utf-8"), newline=None):
        label, separator, message = line.removesuffix("\n").partition("\t")
        if not separator:
            malformed += 1
            missing["label"] += not label
            missing["message"] += 1
            continue
        blank["label"] += not label.strip()
        blank["message"] += not message.strip()
        labels[label] += 1
        records[label, message] += 1
        labels_by_message[message].add(label)

    record_count = labels.total()
    unexpected = {label: count for label, count in labels.items() if label not in EXPECTED_LABELS}
    duplicate_groups = sum(count > 1 for count in records.values())
    conflicts = sum(len(message_labels) > 1 for message_labels in labels_by_message.values())

    print(f"Physical lines: {record_count + malformed}")
    print(f"Records: {record_count}")
    print("Columns: label, message")
    for label in EXPECTED_LABELS:
        percentage = 100 * labels[label] / record_count if record_count else 0
        print(f"{label}: {labels[label]} ({percentage:.2f}%)")
    print(f"Missing fields: label={missing['label']}, message={missing['message']}")
    print(f"Blank fields: label={blank['label']}, message={blank['message']}")
    print(f"Unexpected labels (counts): {unexpected}")
    print(f"Exact duplicate records beyond the first occurrence: {record_count - len(records)}")
    print(f"Distinct records that occur more than once: {duplicate_groups}")
    print(f"Distinct messages with conflicting labels: {conflicts}")
    print(f"Malformed records (no tab separator): {malformed}")
    print(f"Dataset file size: {len(content)} bytes")
    print(f"Dataset SHA-256: {sha256(content).hexdigest()}")


def main():
    try:
        report_statistics(acquire_dataset())
    except (OSError, ValueError, BadZipFile, EOFError, RuntimeError, NotImplementedError, ZlibError) as error:
        print(f"Dataset acquisition or verification failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
