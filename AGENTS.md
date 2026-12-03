# SpamGuard AI development instructions

The official project title is **Intelligent SMS Spam Detection Using Machine Learning and NLP**. This university semester project is due 7 December 2026.

## Scope and academic requirements

- Work exclusively in the SpamGuard-AI workspace. Leave LifeShift and unrelated projects untouched.
- Wait for explicit instructions before starting each subsequent development stage. During the foundation stage, create only the agreed structure and documentation and verify the existing environment. Dataset downloads and model implementation belong to later stages.
- Wait for explicit authorization before initializing Git, creating commits, pushing changes, or creating a remote repository.
- Disclose AI coding assistance in README.md. Do not generate, rewrite, or paraphrase the academic report.
- All three group members must make genuine GitHub contributions and understand their implementation. Never fabricate experimental results or contribution histories.

## Planned architecture

| Location | Responsibility |
| --- | --- |
| `data/raw/` | Local copy of the original UCI SMS Spam Collection |
| `notebooks/` | Exploratory data analysis and documented observations |
| `src/` | Reusable data loading, cleaning, training, evaluation, and prediction logic |
| `artifacts/` | Selected trained scikit-learn pipeline serialized with joblib |
| `outputs/` | Generated metrics, plots, confusion matrices, and analysis outputs |
| `tests/` | Automated tests for data handling and prediction behavior |

Build a simple, professional Streamlit interface that uses the saved pipeline for prediction. Keep reusable logic in `src/` and call it from notebooks, tests, and the app as needed.

## Data and evaluation

1. Use the real UCI SMS Spam Collection. Explore message lengths, class balance, and data quality. Document the cleaning and duplicate handling rules and remove duplicates before splitting.
2. Make a reproducible stratified train/test split with a documented random seed. Use training data for model development and reserve the test set for final evaluation.
3. Compare a baseline classifier, Multinomial Naive Bayes, Logistic Regression, and Linear SVM. Put TF-IDF and each text classifier in a scikit-learn pipeline so the vectorizer learns only from the training portion of each fit.
4. Use stratified cross-validation on the training data for model comparison and hyperparameter tuning. Select the best model by cross-validated spam-class F1 before consulting test results. Refit the selected pipeline on the full training split for final evaluation.
5. Report accuracy, precision, recall, F1-score, and confusion matrices. Treat spam as the positive class. Analyze false positives, false negatives, and robustness to realistic message variations. Keep the model choice fixed during final test evaluation and analysis.

## Development practices

- Use Python 3.12.10 and the project virtual environment. Invoke Python through `.venv\Scripts\python.exe` in PowerShell. Keep the existing dependency pins unless a dependency change is explicitly authorized.
- Keep the code modular and straightforward to explain in a viva. Use descriptive names and comments that explain decisions. Prefer simple code and reuse existing logic where practical.
- Use project-relative paths, document random settings and execution steps, and provide automated tests. Report results only from actual runs.
- Keep local environments, caches, credentials, raw datasets, and generated model binaries out of version control.
