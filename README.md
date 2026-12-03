# Intelligent SMS Spam Detection Using Machine Learning and NLP

SpamGuard AI is a university semester project. The UCI dataset downloader and verification script are ready to run.

## Planned functionality

- Explore and clean the UCI SMS Spam Collection, remove duplicates, and create a reproducible stratified train/test split.
- Compare a baseline, Multinomial Naive Bayes, Logistic Regression, and Linear SVM using training-only cross-validation and hyperparameter tuning. Fit TF-IDF inside the text classifier pipelines.
- Evaluate the selected pipeline on the held-out test set using accuracy, precision, recall, F1-score, and confusion matrices. Examine classification errors and robustness.
- Save the trained pipeline with joblib and use it in a Streamlit app. Add automated tests and reproducible run instructions as those components are implemented.

## Environment setup

Use Python 3.12.10 and run these commands in PowerShell from the project root. For a fresh setup, create the virtual environment and install the pinned dependencies.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

For the existing environment, verify the interpreter and installed dependencies directly.

```powershell
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip check
```

## Dataset acquisition

From the project root, run the downloader in PowerShell.

```powershell
.\.venv\Scripts\python.exe .\src\download_data.py
```

The script retrieves the original UCI dataset and documentation into `data/raw/` and prints verification statistics. Rerunning the script checks the files locally when both match the verified UCI originals. See [dataset documentation](data/README.md) for the citation, license, and manual download steps.

## AI coding assistance

ChatGPT and OpenAI Codex provided AI coding assistance during project planning and development. Codex helped verify the Python environment, prepare the initial structure and documentation, and implement and verify the dataset downloader. The group members are responsible for reviewing and understanding the implementation, making their own genuine GitHub contributions, and reporting results from actual experiments.
