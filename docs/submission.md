# Submission source archive

Generate the archive after the final Stage 16 changes have been reviewed, committed on `main`, and pushed. Confirm that the working tree is clean and that local `main` and the fetched `origin/main` resolve to the same reviewed commit.

```text
git status --short
git fetch origin
git rev-parse main origin/main
git ls-tree -r --name-only main
```

Use the archive filename specified by your course. For example, set the variable below to that filename in PowerShell and run these commands from the project root.

```powershell
$archive = 'REPLACE_WITH_REQUIRED_FILENAME.zip'
git archive --format=zip --output $archive main
.\.venv\Scripts\python.exe -m zipfile --list $archive
```

`git archive` packages the tracked files at the selected commit. The archive should contain the app and Streamlit configuration, source and setup scripts, tests, notebook, aggregate reports and plots, metadata, requirements, and documentation. Confirm that its listing excludes `.git/`, virtual environments, `data/raw/`, `data/processed/`, the Joblib binary, credentials, logs, caches, temporary workspaces, and earlier archives.

The recipient can follow the [Quick start](../README.md#quick-start) to obtain the official data and train the frozen pipeline locally. [Dataset instructions](../data/README.md) · [Application guide](application.md)
