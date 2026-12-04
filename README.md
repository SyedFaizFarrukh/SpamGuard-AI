# SpamGuard AI
## Intelligent SMS Spam Detection Using Machine Learning and NLP

SpamGuard AI is a local university project that classifies SMS messages with a frozen TF-IDF and Linear SVM pipeline. The Streamlit app supports single-message and batch scanning with signed decision margins, a performance dashboard, and diagnostics for text perturbations and overlapping templates.

## Quick start

Use Python 3.12.10 and run from the repository root. Dependency installation and the first official dataset download require internet access. Subsequent setup can reuse the verified local dataset, and inference runs offline.

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m scripts.setup_project
.\.venv\Scripts\python.exe -m streamlit run app.py
```

**Linux or macOS**

Use an installed Python 3.12 interpreter with venv support.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m scripts.setup_project
.venv/bin/python -m streamlit run app.py
```

Open [http://127.0.0.1:8501](http://127.0.0.1:8501). The setup command checks installed runtime dependencies, acquires or verifies the UCI data, rebuilds the existing split, and generates and checks the frozen model artifact. It uses the current interpreter for each step. Hyperparameter search and the Streamlit launch are separate commands.

## Architecture and stack

| Layer | Implementation |
| --- | --- |
| Dataset and preprocessing | Standard-library acquisition and SHA-256 verification, then pandas validation and exact deduplication |
| Experiments | scikit-learn pipelines, stratified cross-validation, GridSearchCV, and held-out evaluation |
| Analysis | Jupyter, Matplotlib, and Seaborn for EDA and generated figures |
| Inference | A locally generated Joblib pipeline, reusable functions in `src/predict.py`, and a Streamlit interface |
| Verification | pytest and Streamlit AppTest, including tests against the real local artifact |

```text
Official UCI files -> validated data -> frozen train/test split
  train.csv -> TF-IDF + classifier selection -> frozen config -> local Joblib -> Streamlit
  test.csv -> final metrics and diagnostics -> aggregate files -> Streamlit dashboard
```

## Dataset and experiments

The SMS Spam Collection is UCI dataset 228. Cite Almeida, T., and Hidalgo, J. (2011), *SMS Spam Collection*, UCI Machine Learning Repository, licensed under CC BY 4.0. [UCI dataset](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) | [DOI 10.24432/C5CC84](https://doi.org/10.24432/C5CC84) | [License](https://creativecommons.org/licenses/by/4.0/) | [Dataset instructions](data/README.md)

The loader splits each record at its first tab and preserves the original message text. Removing 403 exact label-message duplicate copies from 5,574 records left 5,171 messages. The stratified 80/20 split (seed 42) produced 4,136 training and 1,035 test records.

The initial comparison used a most-frequent dummy, Multinomial Naive Bayes, Logistic Regression, and Linear SVM. Each pipeline fits its TF-IDF vocabulary and weights within its training fold. The three learned classifiers were tuned in 128 configurations across five shuffled stratified folds, for 640 grid-search fits. The comparison ranked candidates by mean spam F1. Exact ties preferred fewer n-gram orders, higher `min_df`, disabled sublinear TF, then stable candidate order. [Grid settings and candidates](outputs/tuning/tuning_summary.json) | [Initial CV results](outputs/training/baseline_cv_results.csv)

### Final results

| Classifier | Training CV spam F1 | Held-out accuracy | Held-out spam precision | Held-out spam recall | Held-out spam F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Majority baseline | 0.00% | 87.34% | 0.00% | 0.00% | 0.00% |
| Multinomial Naive Bayes | 94.36% | 98.74% | 96.83% | 93.13% | 94.94% |
| Logistic Regression | 95.07% | 98.16% | 93.75% | 91.60% | 92.66% |
| **Linear SVM** | **95.23%** | **98.45%** | **96.75%** | **90.84%** | **93.70%** |

Training CV uses tuned settings for the learned classifiers and the initial majority baseline. Linear SVM had the highest training CV spam F1 and was frozen before test evaluation. Multinomial Naive Bayes achieved the highest held-out F1. The selected model uses unigrams and bigrams, `min_df=2`, `C=1.0`, and balanced class weights, with 10,164 fitted features. On the held-out set it caught 119 of 131 spam messages and flagged 4 of 904 ham messages. [Frozen configuration](outputs/tuning/selected_model_config.json) | [All held-out metrics](outputs/evaluation/test_metrics.csv) | [Evaluation documentation](outputs/evaluation/README.md)

![Training cross-validation and held-out spam F1 by classifier](outputs/evaluation/cv_vs_test_comparison.png)

## Full experimental reproduction

After installing the requirements, use the project environment's Python from the repository root. The commands below use an activated environment. Alternatively, replace `python` with the appropriate virtual-environment executable from Quick start.

```text
python -m src.download_data
python -m nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
python -m src.preprocessing
python -m src.train
python -m src.tune
python -m src.evaluate
python -m src.analyze_errors
python -m src.serialize_model
python -m pytest
python -m pip check
python -m streamlit run app.py
```

These commands regenerate notebook outputs, experiment reports, and the local model. Keep the original split and use training data for feature selection and tuning. EDA and the final diagnostic experiments are descriptive. [EDA instructions](notebooks/README.md) | [Robustness documentation](outputs/robustness/README.md) | [App instructions and tests](docs/application.md)

To regenerate the model from the existing processed train split and frozen configuration, run `python -m src.serialize_model`. It writes the ignored `artifacts/spamguard_model.joblib` and checksummed `artifacts/model_metadata.json`. Load only locally generated or otherwise trusted Joblib artifacts because deserialization can execute code. The full tests exercise the official dataset and real artifact when both are present.

## Limitations and privacy

A positive margin favors spam and a negative margin favors ham. Probability estimates would require calibration. Use predictions to support human judgment. Legitimate messages with promotional or financial terms may be flagged, and spam phrased with unfamiliar vocabulary or in other languages may be missed. The multilingual challenge is a small illustrative set. The template check found 12 normalized signatures shared by the training and test sets with zero exact overlaps. That heuristic and the small diagnostic samples limit what these results establish about new messages.

The app binds to loopback by default and performs inference locally. Scanner text stays in session memory and clears on reset or navigation. The app has no message logging, persistent history, remote inference, or message exports. The public repository includes aggregate results and authored synthetic examples. The raw dataset, processed CSVs, and generated Joblib binary are excluded.

## Repository structure

| Path | Contents |
| --- | --- |
| `app.py`, `.streamlit/` | Local Streamlit app and configuration |
| `src/`, `scripts/` | Pipeline, experiments, prediction, and quick setup |
| `notebooks/`, `outputs/` | EDA notebook and saved aggregate results |
| `data/`, `artifacts/` | Dataset instructions and model metadata, plus ignored local generated files |
| `tests/`, `docs/` | Automated tests and technical guides |
| `requirements.txt` | Dependency pins |

[Submission packaging instructions](docs/submission.md)

## Contributors and AI assistance

| Contributor | Work recorded in the repository |
| --- | --- |
| SyedFaizFarrukh (project lead) | Foundation and acquisition, preprocessing, training and tuning, robustness, serialization, and prediction interface |
| Aleeza Khan | Exploratory data analysis notebook and visualizations |
| Maryam Anjum | Held-out evaluation and performance plots, Streamlit application, and system tests |

ChatGPT and Codex provided coding assistance with planning, source code, tests, documentation, and verification, including the final integration. Group members are responsible for reviewing and explaining the implementation and reporting results from actual experiments.
