"""Theme and sentiment classification for TiffinRocket customer reviews."""
from __future__ import annotations

import csv
import re
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path
from typing import Iterable

THEMES = ("late_delivery", "cold_food", "wrong_item", "rude_staff", "price", "app_issue", "other")
SENTIMENTS = ("positive", "negative", "neutral")
DATA = Path(__file__).resolve().parents[1] / "data" / "reviews.csv"

# A practical rule-based fallback. It also handles clear sarcasm and short messages.
THEME_PATTERNS = {
    "late_delivery": [r"\blate\b", r"\bdelay(?:ed)?\b", r"\bslow delivery\b", r"\bwait(?:ed|ing)?\b", r"\bminutes?\b.*\b(delivery|late)\b", r"\btime laga\b", r"\bderi\b", r"\bnot arrived\b", r"\bstill waiting\b", r"\bkitna late\b", r"\babhi tak nahi aaya\b"],
    "cold_food": [r"\bcold\b", r"\bice[- ]cold\b", r"\bfreezing\b", r"\bthanda\b", r"\bthandi\b", r"\blukewarm\b", r"\bnot even warm\b", r"\bmicrowave\b", r"\bsoggy\b"],
    "wrong_item": [r"\bwrong (?:item|order|food|dish)\b", r"\bmissing\b", r"\bnot in (?:the )?bag\b", r"\bgot .* instead of\b", r"\bordered .* got\b", r"\bdifferent .* came\b", r"\bgalat\b", r"\bkahan hai\b", r"\bno (?:spoon|raita|coke|sauce)\b", r"\bhalf my order\b"],
    "rude_staff": [r"\brude\b", r"\bshout(?:ed|ing)?\b", r"\byell(?:ed|ing)?\b", r"\bbadtameezi\b", r"\bbad behaviour\b", r"\bbad language\b", r"\battitude\b", r"\bhung up\b", r"\bargu(?:e|ed|ing)\b", r"\bimpolite\b"],
    "price": [r"\bexpensive\b", r"\bcostly\b", r"\bmehenga\b", r"\bprice(?:y|s)?\b", r"\bcharges?\b", r"\bfees?\b", r"\boverpriced\b", r"\bnot worth\b", r"\bsurge\b", r"\btoo much money\b", r"\bvalue for money\b", r"\brs\.?\s*\d+\b"],
    "app_issue": [r"\bapp (?:crash|crashed|hang|hangs|frozen|froze|not working|slow|is slow|doesn.t open)\b", r"\bpayment\b", r"\bpaid but\b", r"\bdeducted\b", r"\bcoupon\b", r"\bpromo code\b", r"\botp\b", r"\brefund\b", r"\bcheckout\b", r"\blogged? out\b", r"\bcrash(?:ed)?\b", r"\berror 500\b", r"\bmap is stuck\b", r"\bcan't track\b"],
}

NEGATIVE_WORDS = ("worst", "pathetic", "disappointed", "angry", "unhappy", "terrible", "awful", "bekaar", "bakwas", "hate", "never again", "not ordering", "please fix", "😡", "😤", "👎", "🤬", "😞", "🙄", "🤡")
POSITIVE_WORDS = ("love", "loved", "amazing", "excellent", "great", "good", "nice", "tasty", "yummy", "superb", "perfect", "recommended", "thank you", "thanks", "will order again", "👍", "❤️", "😍", "😋", "🔥")
SARCASM_MARKERS = ("great, only", "great only", "wow super fast", "thanks for the free fridge", "love waiting", "amazing speed", "great value", "wow so cheap", "great job", "well done", "very refreshing", "nice, ice cold", "thanks for delivering")

_MODEL_CACHE: dict[str, object] = {}


def load_reviews(path: str | Path = DATA) -> list[dict]:
    """Read every generated CSV row as a dictionary of strings."""
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _normalise(text: str) -> str:
    text = str(text or "").lower().replace("’", "'")
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _rule_theme(text: str) -> str:
    scores = {}
    for theme, patterns in THEME_PATTERNS.items():
        hits = [m.start() for pattern in patterns for m in re.finditer(pattern, text)]
        if hits:
            # Earliest issue is a useful proxy for the brief's "complains about first" rule.
            scores[theme] = (min(hits), -len(hits))
    return min(scores, key=lambda t: scores[t]) if scores else "other"


def _rule_sentiment(text: str, theme: str) -> str:
    if any(marker in text for marker in SARCASM_MARKERS):
        return "negative"
    if any(x in text for x in ("not bad", "no issue", "no problem", "not a big deal", "but ok", "chalega", "fine")):
        if any(x in text for x in ("late", "cold", "missing", "rude", "expensive", "slow")):
            return "neutral"
    neg = sum(text.count(word) for word in NEGATIVE_WORDS)
    pos = sum(text.count(word) for word in POSITIVE_WORDS)
    if theme != "other" and any(x in text for x in ("too ", "not working", "failed", "missing", "wrong", "cold", "late", "rude", "crash", "deducted")):
        neg += 1
    if neg > pos:
        return "negative"
    if pos > neg:
        return "positive"
    if theme != "other":
        return "negative" if any(x in text for x in ("very", "again", "still", "forever", "ridiculous", "bilkul")) else "neutral"
    return "neutral"


def _build_models(rows: list[dict]):
    """Train independent theme and sentiment models from the labelled rows."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import FeatureUnion, Pipeline
    from sklearn.linear_model import LogisticRegression

    texts = [_normalise(r["text"]) for r in rows]
    word = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=30000, sublinear_tf=True, strip_accents="unicode", token_pattern=r"(?u)\b\w+\b")
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=1, max_features=50000, sublinear_tf=True)
    features = FeatureUnion([("word", word), ("char", char)], transformer_weights={"word": 1.0, "char": 0.8})
    theme_model = Pipeline([("features", features), ("model", LogisticRegression(C=4.0, max_iter=2000, class_weight="balanced", random_state=42))])
    # A separate feature space is intentionally fitted for sentiment.
    sent_features = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=30000, sublinear_tf=True, strip_accents="unicode", token_pattern=r"(?u)\b\w+\b")),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=1, max_features=50000, sublinear_tf=True)),
    ], transformer_weights={"word": 1.0, "char": 0.8})
    sentiment_model = Pipeline([("features", sent_features), ("model", LogisticRegression(C=3.0, max_iter=2000, class_weight="balanced", random_state=42))])
    theme_model.fit(texts, [r["theme"] for r in rows])
    sentiment_model.fit(texts, [r["sentiment"] for r in rows])
    return theme_model, sentiment_model


def _get_models():
    path = DATA
    if not path.exists():
        return None
    stat = path.stat()
    cache_key = f"{path}:{stat.st_mtime_ns}:{stat.st_size}"
    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]
    try:
        rows = [r for r in load_reviews(path) if r.get("text") and r.get("theme") in THEMES and r.get("sentiment") in SENTIMENTS]
        # Need enough examples to train meaningful multiclass models. Otherwise use transparent rules.
        if len(rows) < 21 or len({r["theme"] for r in rows}) < 2 or len({r["sentiment"] for r in rows}) < 2:
            return None
        models = _build_models(rows)
        _MODEL_CACHE.clear()
        _MODEL_CACHE[cache_key] = models
        return models
    except (ImportError, ValueError):
        # The rule-based implementation keeps the required API usable if dependencies are absent.
        return None


def classify(texts: list[str]) -> list[dict]:
    """Return one valid theme/sentiment pair per text, preserving input order."""
    if not texts:
        return []
    cleaned = [_normalise(t) for t in texts]
    models = _get_models()
    results = []
    if models is not None:
        theme_model, sentiment_model = models
        themes = theme_model.predict(cleaned)
        sentiments = sentiment_model.predict(cleaned)
        for text, theme, sentiment in zip(cleaned, themes, sentiments):
            # Clear sarcasm cues are deterministic and the brief explicitly says sarcasm is negative.
            if any(marker in text for marker in SARCASM_MARKERS):
                sentiment = "negative"
            results.append({"theme": theme if theme in THEMES else "other", "sentiment": sentiment if sentiment in SENTIMENTS else "neutral"})
    else:
        for text in cleaned:
            theme = _rule_theme(text)
            results.append({"theme": theme, "sentiment": _rule_sentiment(text, theme)})
    return results


def weekly_report(reviews: list[dict], week_start: str) -> list[dict]:
    """Return up to three most frequent negative themes in the seven-day week."""
    start = date.fromisoformat(week_start)
    end = start + timedelta(days=6)
    candidates: list[tuple[str, str, int]] = []
    missing_texts, missing_positions = [], []
    for index, review in enumerate(reviews):
        try:
            review_day = date.fromisoformat(str(review.get("date", ""))[:10])
        except ValueError:
            continue
        if not start <= review_day <= end:
            continue
        theme, sentiment = review.get("theme", ""), review.get("sentiment", "")
        if theme in THEMES and sentiment in SENTIMENTS:
            candidates.append((theme, sentiment, index))
        else:
            missing_positions.append(index)
            missing_texts.append(str(review.get("text", "")))
    predictions = classify(missing_texts)
    for index, prediction in zip(missing_positions, predictions):
        candidates.append((prediction["theme"], prediction["sentiment"], index))

    counts = Counter()
    examples: dict[str, tuple[str, int]] = {}
    for theme, sentiment, index in candidates:
        if sentiment != "negative" or theme == "other":
            continue
        counts[theme] += 1
        review_date = str(reviews[index].get("date", ""))[:10]
        current = examples.get(theme)
        if current is None or (review_date, index) < (current[0], current[1]):
            examples[theme] = (review_date, index)
    ordered = sorted(counts, key=lambda t: (-counts[t], t))[:3]
    return [{"theme": theme, "count": int(counts[theme]), "example": str(reviews[examples[theme][1]].get("text", ""))} for theme in ordered]
