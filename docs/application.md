# SpamGuard AI application

Maryam is assigned the application and system-testing stages. ChatGPT and Codex provided AI coding assistance with implementation, tests, and verification.

## Setup and launch

Use the project virtual environment and run the app from the repository root in PowerShell.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open [SpamGuard AI locally](http://127.0.0.1:8501). The default configuration binds to loopback and disables Streamlit usage telemetry.

If the trained artifact is missing, acquire and prepare the official dataset first, following the [dataset instructions](../data/README.md) and the project's preprocessing steps. Generate the saved production pipeline explicitly.

```powershell
.\.venv\Scripts\python.exe -m src.serialize_model
```

The app loads the resulting local Joblib pipeline through `src.predict`. Only load an artifact from a trusted source. Joblib deserialization can execute code. A damaged artifact or an incompatible environment can prevent loading. Verify the pinned environment and regenerate the local artifact if needed.

## Sections

- **Message scanner** accepts one SMS, shows its character count, and offers authored examples. Analyse displays a classification and signed SVM margin. Clear removes the text and result.
- **Batch scanner** accepts up to 50 nonblank messages, one per line. Blank lines are skipped, and the results refer to the original line numbers. Each invalid line must be corrected before the batch is analysed. Both scanners accept at most 4,096 characters per message. The batch validator also caps total input at 204,900 characters.
- **Performance** reads the project's saved aggregate evaluation and robustness reports and uses their existing figures. If an evaluation report is missing, headline metrics can come from the saved model metadata. Missing optional data and figures show an availability notice.
- **About** covers the UCI dataset, training workflow, responsible use, and privacy.

A positive decision margin favors spam and a negative margin favors ham. The score is uncalibrated. Predictions can be wrong, particularly for unfamiliar vocabulary or languages. Treat them as one input to human judgment.

## Privacy and tests

The app keeps submitted text in the current Streamlit session. Clear removes it, and navigating away also clears the scanner. Batch results show input line numbers, classes, and margins. The app has no message export, persistent history, message logging, or remote inference. The resource cache contains the pipeline only. Training is a separate command.

```powershell
.\.venv\Scripts\python.exe -m pytest
```

AppTest covers navigation, validation, missing files, saved metrics, and real-artifact single and batch inference. Real-artifact tests require generating the artifact first.
