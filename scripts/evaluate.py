"""Compare a keyword baseline with the trained classifier on held-out labelled data."""
from __future__ import annotations
import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import time
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from reviews import load_reviews, classify
from reviews.classifier import _rule_theme, _rule_sentiment, _normalise, THEMES, SENTIMENTS


def main():
    rows = [r for r in load_reviews() if r["theme"] in THEMES and r["sentiment"] in SENTIMENTS and r["text"].strip()]
    if len(rows) < 30:
        raise SystemExit("Need at least 30 labelled reviews. Generate your data first.")
    indices = list(range(len(rows)))
    train_idx, test_idx = train_test_split(indices, test_size=0.25, random_state=42, stratify=[r["theme"] for r in rows])
    # The production classifier trains on the full labelled file. For an honest holdout comparison,
    # temporarily evaluate models trained only on train_idx using the same feature recipe.
    from reviews.classifier import _build_models
    train_rows = [rows[i] for i in train_idx]
    test_rows = [rows[i] for i in test_idx]
    start = time.perf_counter()
    theme_model, sentiment_model = _build_models(train_rows)
    fit_seconds = time.perf_counter() - start
    texts = [_normalise(r["text"]) for r in test_rows]
    pred_theme = theme_model.predict(texts)
    pred_sent = sentiment_model.predict(texts)
    rule_theme = [_rule_theme(_normalise(r["text"])) for r in test_rows]
    rule_sent = [_rule_sentiment(_normalise(r["text"]), t) for r, t in zip(test_rows, rule_theme)]
    for name, pt, ps in [("TF-IDF + Logistic Regression", pred_theme, pred_sent), ("Keyword rules", rule_theme, rule_sent)]:
        print(f"\n{name}")
        print(f"Theme accuracy:     {accuracy_score([r['theme'] for r in test_rows], pt):.4f}")
        print(f"Sentiment accuracy: {accuracy_score([r['sentiment'] for r in test_rows], ps):.4f}")
        print("Theme report:")
        print(classification_report([r["theme"] for r in test_rows], pt, labels=list(THEMES), zero_division=0))
        print("Sentiment report:")
        print(classification_report([r["sentiment"] for r in test_rows], ps, labels=list(SENTIMENTS), zero_division=0))
    # Benchmark 1,000 predictions using the already-fitted model and rule baseline.
    benchmark_texts = (texts * ((1000 // len(texts)) + 1))[:1000]
    start = time.perf_counter()
    theme_model.predict(benchmark_texts)
    sentiment_model.predict(benchmark_texts)
    model_1000 = time.perf_counter() - start
    start = time.perf_counter()
    for text in benchmark_texts:
        theme = _rule_theme(text)
        _rule_sentiment(text, theme)
    rules_1000 = time.perf_counter() - start
    print(f"\nModel training time: {fit_seconds:.2f} seconds")
    print(f"Model inference for 1,000 reviews: {model_1000:.3f} seconds (local benchmark)")
    print(f"Keyword inference for 1,000 reviews: {rules_1000:.3f} seconds (local benchmark)")
    print(f"Held-out reviews: {len(test_rows)} / labelled total: {len(rows)}")
    print("Money cost: $0 with local scikit-learn; runtime cost depends on your laptop. Record your measured values in RESEARCH.md.")


if __name__ == "__main__":
    main()
