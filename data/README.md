# SMS Spam Collection

The [UCI Machine Learning Repository dataset page](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) lists this dataset as ID 228. It is licensed under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/) (CC BY 4.0).

**Citation**  
Almeida, T., & Hidalgo, J. (2011). *SMS Spam Collection* [Dataset]. UCI Machine Learning Repository. [DOI 10.24432/C5CC84](https://doi.org/10.24432/C5CC84).

## Local files and format

- `data/raw/SMSSpamCollection` is the original UTF-8 text file. It has no header and contains one SMS record per line. The first tab separates the `label` (`ham` or `spam`) from the `message`. Any additional tabs belong to the message.
- `data/raw/readme` is the accompanying documentation from the same archive.

The script checks both files against sizes and SHA-256 hashes measured from the official archive. It preserves the original bytes and reports duplicate records as occurrences after the first exact `(label, message)` pair. Blank fields are present values containing only whitespace or no characters. A line without a tab is malformed and has a missing message. Label percentages use parsed records as the denominator. The root `.gitignore` excludes `data/raw/`.

## Download and verify

From the project root, run the following command in PowerShell.

```powershell
.\.venv\Scripts\python.exe .\src\download_data.py
```

If Python cannot access UCI, use a browser with internet access to download the [official UCI ZIP](https://archive.ics.uci.edu/static/public/228/sms%2Bspam%2Bcollection.zip). Extract the two files `SMSSpamCollection` and `readme` directly into `data/raw/`, retaining their original names and bytes. Then run the same command to verify them locally.
