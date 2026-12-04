# Intelligent SMS Spam Detection Using Machine Learning and NLP

SpamGuard AI is a university semester project. Dataset acquisition, verification, exploratory analysis, preprocessing, and the initial training-only model comparison are implemented.

## Planned functionality

- Tune model and TF-IDF hyperparameters using training-only cross-validation and select the final pipeline by spam-class F1.
- Evaluate the selected pipeline on the held-out test set using accuracy, precision, recall, F1-score, and confusion matrices. Examine classification errors and robustness.
- Save the trained pipeline with joblib and use it in a Streamlit app.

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

## Exploratory data analysis

See the [EDA notebook instructions](notebooks/README.md) for how to run the descriptive analysis and regenerate its outputs.

## Preprocessing and tests

After acquiring the original dataset, run these commands in PowerShell from the project root.

```powershell
.\.venv\Scripts\python.exe -m src.preprocessing
.\.venv\Scripts\python.exe -m pytest
```

Preprocessing validates the local UCI file, keeps the first occurrence of each exact label/message pair, and encodes ham as `0` and spam as `1` in the `target` column. It writes `cleaned.csv`, `train.csv`, and `test.csv` under `data/processed/`. The CSVs contain original SMS text and are ignored by Git. The aggregate summary and checksums are in `outputs/preprocessing/split_summary.json`.

The split is stratified on `target`, with shuffling, a 20% test share, and seed 42. Reserve `test.csv` for final evaluation. Use `train.csv` for feature selection, tuning, and model selection. The pytest suite includes an integration check that runs when the official dataset is available locally.

## Initial training comparison

After preprocessing, run the comparison in PowerShell from the project root.

```powershell
.\.venv\Scripts\python.exe -m src.train
```

The comparison reads `data/processed/train.csv` and uses the same five stratified folds for all models, with shuffling and seed 42. The majority-class dummy provides a reference for class imbalance. Multinomial Naive Bayes uses nonnegative term weights, logistic regression learns a linear decision boundary with probability estimates, and Linear SVM learns a margin-based linear boundary.

Every pipeline fits its own TF-IDF vectorizer on the fit portion of each fold. The shared initial settings are lowercase word unigrams, `min_df=1`, smoothed IDF, and L2 normalization. The default word tokenizer keeps runs of at least two Unicode word characters, including digits and underscores. It treats punctuation as a separator, drops one-character tokens, and may split URLs and contractions. The original message text is passed directly to the pipeline.

The three files under `outputs/training/` record per-fold metrics, means, population standard deviations, initial parameters, shared fold fingerprints, and the input CSV checksum. This comparison uses fixed starting parameters. Hyperparameter tuning and model selection follow in a later stage, with held-out test evaluation after selection.

## AI coding assistance

ChatGPT and OpenAI Codex provided AI coding assistance during project planning and development. Codex helped verify the Python environment, prepare the initial structure and documentation, and implement and verify the dataset downloader. The group members are responsible for reviewing and understanding the implementation, making their own genuine GitHub contributions, and reporting results from actual experiments.

Codex also assisted the project lead with the preprocessing code, tests, and verification.

Codex assisted the project lead with the initial training pipelines, cross-validation, tests, and verification.
