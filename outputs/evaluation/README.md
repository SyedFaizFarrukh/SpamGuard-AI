# Final held-out evaluation

This stage is assigned to Maryam, with AI coding assistance from ChatGPT and Codex. From the project root in PowerShell, run the evaluation and tests with the existing project environment.

```powershell
.\.venv\Scripts\python.exe -m src.evaluate
.\.venv\Scripts\python.exe -m pytest
```

The evaluation verifies the saved partition checksums and rebuilds the majority dummy and the three tuned text pipelines. It fits each TF-IDF vectorizer and classifier on all training records and evaluates using the existing test partition. The production configuration stays fixed at the model selected by training cross-validation spam F1.

| Output | Contents |
| --- | --- |
| `test_metrics.csv` | Classification metrics, score method, and confusion counts for each model |
| `confusion_matrices.json` | Matrices with actual labels on rows and predicted labels on columns, in ham then spam order |
| `classification_reports.json` | Per-class precision, recall, F1 and support, plus aggregate averages |
| `evaluation_summary.json` | Model settings, selection criterion, partition details and SHA-256 checksums, and CV versus test F1 |
| `confusion_matrices.png` | The four confusion matrices on the same count color scale |
| `model_metric_comparison.png` | Test accuracy, spam precision, spam recall, and spam F1 |
| `roc_curves.png` and `precision_recall_curves.png` | Score-based curves with ROC-AUC and average precision, respectively |
| `cv_vs_test_comparison.png` | Mean training CV F1 beside held-out test F1. The dummy uses its initial CV score |

Spam is positive (`1`) and ham is negative (`0`). Spam recall is sensitivity, ham recall is specificity, and balanced accuracy averages the two. Undefined precision, recall, or F1 uses zero. ROC-AUC evaluates how well the scores rank spam above ham. Average precision summarizes precision across recall levels, with test spam prevalence as the no-skill reference.

The dummy, Naive Bayes, and logistic regression supply spam probabilities. Linear SVM supplies signed decision margins, which are interpreted as ranking scores. Training CV results informed selection and may be optimistic. The test results measure the frozen configurations on held-out data. Outputs contain aggregate metrics and plots.
