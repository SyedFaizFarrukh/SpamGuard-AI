"""Quick-start dependency, order, and integrity checks."""

import subprocess
import sys
from pathlib import Path

import pytest

from scripts import setup_project as setup


def test_quick_start_uses_active_interpreter_and_no_experiments(tmp_path, monkeypatch, capsys):
    events = []
    monkeypatch.setattr(setup, "check_runtime", lambda path: events.append(("dependencies", path)))

    def run(command, *, cwd, check):
        assert command[:2] == [sys.executable, "-m"] and check
        events.append((command[-1], cwd))

    def verify(path):
        events.append(("verify", path))
        return {"model_id": "linear_svc", "feature_vocabulary_size": 10}

    monkeypatch.setattr(setup.subprocess, "run", run)
    monkeypatch.setattr(setup, "verify_artifact", verify)
    setup.run_setup(tmp_path)
    assert events == [(step, tmp_path) for step in (
        "dependencies", "src.download_data", "src.preprocessing", "src.serialize_model", "verify",
    )]
    assert "python -m streamlit run app.py" in capsys.readouterr().out


def test_dependency_failure_provides_install_command(monkeypatch):
    def missing(package):
        raise setup.metadata.PackageNotFoundError(package)

    monkeypatch.setattr(setup.metadata, "version", missing)
    with pytest.raises(ValueError, match=r"pip install -r requirements\.txt"):
        setup.check_runtime(setup.PROJECT_ROOT)


def test_failed_step_stops_before_recommending_launch(monkeypatch, capsys):
    def fail():
        raise subprocess.CalledProcessError(1, [sys.executable, "-m", "src.download_data"])

    monkeypatch.setattr(setup, "run_setup", fail)
    assert setup.main() == 1
    captured = capsys.readouterr()
    assert "Setup stopped at src.download_data" in captured.err
    assert "streamlit run" not in captured.out


def test_artifact_verification_rejects_a_mismatched_digest(tmp_path):
    artifacts = tmp_path / "artifacts"
    tuning = tmp_path / "outputs" / "tuning"
    processed = tmp_path / "data" / "processed"
    for directory in (artifacts, tuning, processed):
        directory.mkdir(parents=True)
    (artifacts / "spamguard_model.joblib").write_bytes(b"synthetic invalid artifact")
    (artifacts / "model_metadata.json").write_text("{}", encoding="utf-8")
    (tuning / "selected_model_config.json").write_text(
        '{"model_id": "linear_svc", "parameters": {}, "effective_pipeline_parameters": {}}',
        encoding="utf-8",
    )
    (processed / "train.csv").write_text("label,message,target\n", encoding="utf-8")
    with pytest.raises(ValueError, match="does not match"):
        setup.verify_artifact(tmp_path)


def test_verified_application_setup_matches_real_generated_artifact():
    artifact = Path(setup.PROJECT_ROOT, "artifacts", "spamguard_model.joblib")
    if not artifact.is_file():
        pytest.skip("Generate the local model to verify the installed artifact.")
    report = setup.verify_artifact(setup.PROJECT_ROOT)
    assert report["model_id"] == "linear_svc"
    assert report["feature_vocabulary_size"] > 0
