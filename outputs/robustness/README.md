# Failure analysis and robustness diagnostics

Run `python -m src.analyze_errors` using the project's virtual environment. The command rebuilds the frozen Linear SVM, fits on the original training partition, and checks that its predictions reproduce the official held-out metrics. The official evaluation remains the reference.

| Output | Contents |
| --- | --- |
| `error_analysis.json`, `error_characteristics.csv` | Counts and aggregate features for true negatives, false positives, false negatives, and true positives |
| `robustness_results.csv`, `robustness_summary.json` | Metrics for original and perturbed messages, with metrics for the actually modified subset |
| `challenge_results.csv` | Manually authored illustrative synthetic examples and their predictions |
| `near_duplicate_summary.json` | Exact and normalized overlap counts between the existing partitions |
| `robustness_comparison.png`, `error_margin_distribution.png` | 240 DPI plots of overall robustness scores and grouped margins |

## Error characteristics

Character length counts Unicode code points, word count uses whitespace boundaries, and punctuation counts Unicode punctuation per 100 characters. Digit, URL, and currency fields measure presence. URL matching uses recognized prefixes and common suffixes. Currency symbols use the Unicode currency category. Out-of-vocabulary share counts feature occurrences from the fitted TF-IDF analyzer, including unigrams and bigrams. Messages with no analyzable features are excluded from that share and are accounted for in the reported feature coverage count. The signed margin points toward spam when positive. These are descriptive associations. Error groups are small, so individual examples can substantially affect averages.

## Controlled perturbations

Each condition starts from the original test messages. Whitespace expansion uses three spaces for internal whitespace and two spaces at each end. The punctuation condition appends exclamation marks. The misspelling condition swaps two different interior letters in one eligible word. Substitution replaces one eligible letter with a visually similar digit or symbol. Both word edits use seed 42, look for ASCII alphabetic words of at least five letters, and skip matches inside recognized URLs. Transformations do not use labels or predictions. They can change meaning.

The overall metrics use all test records. Modified-only columns use records whose text changed. Subset deltas compare the same records before and after the perturbation. A blank CSV cell or JSON null denotes an empty modified subset. Metrics and flip rates are fractions, `modified_percentage` is a percentage, and `_delta_pp` columns are changes in percentage points.

The challenge CSV contains eight illustrative synthetic examples covering ham with spam-associated terms, unusual spam vocabulary, Roman Urdu, and mixed-language inputs. It is separate from the UCI results and cannot estimate representative performance.

## Template overlap

The diagnostic casefolds text, replaces each digit run with a placeholder, and collapses whitespace. It reports shared normalized signatures and the number of records in each partition that match them, alongside exact matches. The heuristic may collide by chance and may miss near duplicates. Observed overlap limits how confidently these results generalize to unseen templates. The original split is preserved.
