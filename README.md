# AZ4C Campus Challenge — Level 2: Customer Complaints

A small, explainable NLP system for TiffinRocket. It classifies each review into one of the seven required themes and one of three sentiments, then reports the top three negative themes for a seven-day week.

## 1. Requirements
- Python 3.10 or newer
- Git and a GitHub account
- Internet only for the first installation of Python packages (no API key or paid model required)

## 2. Setup (Windows PowerShell)
Open this project folder in VS Code, then run:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, use `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in that terminal, then activate again. Alternatively use Command Prompt: `.venv\Scripts\activate.bat`.

## 3. Generate your own dataset
Use the exact email address that received your AZ4C invitation:

```powershell
python data/generate.py --me your.invitation@email.com
```

This creates `data/reviews.csv`. Do not edit it and do not commit it. Each email creates a deterministic personal dataset. The starter pack says it contains about 1,500 reviews across four weeks, about 600 labelled and the remainder unlabelled; a small number of labels may be noisy.

## 4. Run tests and the project

```powershell
python -m pytest -q
python scripts/evaluate.py
python scripts/run_report.py
```

The first call to `classify()` trains two local models from the labelled rows. The trained models are cached in memory for the rest of that Python process. No API key, external LLM, network request or paid service is needed.

## 5. How it works
1. Read the labelled examples from `data/reviews.csv`.
2. Normalize text (lowercase, whitespace and URL cleanup; preserve Hinglish and emojis).
3. Convert text into word TF-IDF n-grams and character TF-IDF n-grams.
4. Train two Logistic Regression classifiers: one for theme and one for sentiment.
5. Character n-grams help with typos; word n-grams capture phrases such as “payment deducted”.
6. If training data or scikit-learn is unavailable, use the transparent keyword-rule fallback.
7. For a weekly report, use valid existing labels; classify unlabelled rows; keep only negative reviews from the requested seven days; exclude `other`; sort by count descending and theme alphabetically for ties; choose the earliest example.

## 6. Required labels
Themes: `late_delivery`, `cold_food`, `wrong_item`, `rude_staff`, `price`, `app_issue`, `other`.

Sentiments: `positive`, `negative`, `neutral`.

## 7. Research and evaluation
Run `python scripts/evaluate.py`. It holds out 25% of labelled examples, stratified by theme, compares keyword rules with TF-IDF + Logistic Regression, and prints theme and sentiment accuracy plus per-class metrics. Copy the actual measured results, sample sizes, and elapsed time into `RESEARCH.md`. Do not invent or claim results you have not measured. The generator notes that some labels are intentionally noisy, so explain that limitation.

## 8. Troubleshooting
- `ModuleNotFoundError: sklearn`: activate `.venv`, then `pip install -r requirements.txt`.
- `FileNotFoundError: data/reviews.csv`: run the data-generation command first.
- `No module named reviews`: run commands from the project root, not from inside `scripts` or `reviews`.
- PowerShell activation blocked: use the process-only execution policy command above or activate through Command Prompt.
- Tests fail after editing: run `python -m pytest -q -vv` to see the first failing assertion.
- Model training feels slow: the dataset is small; let the first classification call finish. Later calls in the same process reuse the cached model.
- A strange prediction: add the review and correct expected labels to your own tests; inspect the labelled CSV for inconsistent labels. Do not alter the generated CSV.

## 9. AI use note
AI assistance was used to explain the brief, compare NLP approaches, draft and review code, and design tests. The candidate must personally run the project, verify the measured metrics, understand each function, and be able to explain the design choices in the video.

## 10. Known limitations and future work
The starter dataset is small and contains some incorrect labels. Short reviews, sarcasm, mixed Hinglish, and reviews with multiple complaints are inherently ambiguous. With more time, manually audit a separate set of examples, use active learning for uncertain predictions, calibrate confidence, and test on a fresh human-labelled set. An LLM is optional, but a local supervised model is cheaper, repeatable, and avoids depending on an external service.

## 11. Submission checklist
- [ ] `python -m pytest -q` passes.
- [ ] `python scripts/evaluate.py` metrics are copied honestly into `RESEARCH.md`.
- [ ] `python scripts/run_report.py` prints reports for the generated weeks.
- [ ] Keep the original `reviews/` package and function names.
- [ ] Commit only the Level 2 problem; do not commit generated `data/reviews.csv`, `.env`, API keys, or virtual environment.
- [ ] Push the work to the repository default branch (usually `main`).
- [ ] Record a screen-and-voice video of at most five minutes, show a report, and explain one design choice.
- [ ] Submit the public repository URL and video URL through the invitation link.
