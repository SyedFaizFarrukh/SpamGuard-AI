# SpamGuard AI exploratory data analysis

`01_eda.ipynb` describes the original UCI SMS Spam Collection and checks its structure, class balance, message lengths, and duplicate records. Aleeza is assigned this stage, with AI coding assistance from ChatGPT and Codex.

## Run the notebook

The notebook uses the existing project virtual environment. Place the official dataset at `data/raw/SMSSpamCollection` as described in the [dataset instructions](../data/README.md). From the project root in PowerShell, start JupyterLab.

```powershell
.\.venv\Scripts\python.exe -m jupyterlab
```

Open `notebooks/01_eda.ipynb` and run all cells with the project's Python kernel. The notebook supports a kernel working directory at either the project root or `notebooks/`.

## Outputs and limitations

`outputs/eda/` contains six 240 DPI PNGs covering class distribution, character length (histogram and boxplot), word count, frequent words, and raw versus unique counts. `dataset_summary.json` contains the computed aggregate statistics and the SHA-256 of the original dataset bytes.

Exact duplicates use the original label and message together. Word counts use whitespace boundaries, and character counts include punctuation and spaces. Frequent-word counts use a fixed general-purpose vocabulary, stop-word removal, and identifier masking. They describe a limited vocabulary and can be influenced by repeated messages. The notebook publishes only aggregate results.

This full-corpus EDA is descriptive. Base all feature selection, parameter tuning, and other model-selection decisions on training data only.
