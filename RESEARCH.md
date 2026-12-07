# Research note — AZ4C Level 2 Customer Complaints

> Replace every bracketed field with the actual output from `python scripts/evaluate.py` on your own generated data. Do not submit invented measurements.

## 1. What I compared

I used the 600 labelled examples supplied by the starter generator. I reserved 25% as a held-out test set using `train_test_split(random_state=42, stratify=theme)`. The remaining 75% trained the supervised models. The held-out rows were not used during fitting. The starter generator says that a small fraction of labels may be incorrect, so the measured scores include label noise.

| Approach | Theme accuracy | Sentiment accuracy | Cost per 1,000 reviews | Notes |
|---|---:|---:|---|---|
| Keyword rules | [paste measured value] | [paste measured value] | $0; [measured runtime] | Fast and transparent, but brittle with typos, Hinglish, context and mixed complaints. |
| TF-IDF word + character n-grams with Logistic Regression | [paste measured value] | [paste measured value] | $0 local inference; [measured runtime] | Learns patterns from the supplied labels; character n-grams help with misspellings. |
| OpenAI-compatible LLM (optional) | Not run | Not run | Not applicable | Not selected: depends on model availability, network/latency and provider cost; scoring environment supplies its own model settings only if this route is used. |

**Measured sample sizes:** [labelled rows] total; [training rows] train; [held-out rows] test. **Model fit time:** [seconds]. **Inference time for 1,000 reviews:** [measure with your machine if you want to report it; otherwise state not measured].

## 2. Labels and unlabelled reviews

I used the generated labelled rows for supervised training and did not modify `data/reviews.csv`. The remaining unlabelled rows were not treated as ground truth and were not used for supervised fitting. They are classified when producing weekly reports. This avoids pretending that unverified pseudo-labels are correct.

## 3. What I chose and why

I chose TF-IDF with word and character n-grams plus Logistic Regression. Compared with a pure keyword list, it can learn combinations and tolerate some spelling variation while remaining local, inexpensive, deterministic and explainable. The rule-based method remains as a fallback and as a transparent baseline. I did not make an LLM mandatory because the task can be completed without a paid or network-dependent service.

## 4. Where it goes wrong

1. Sarcasm without familiar cues (for example, a sentence whose literal words are positive but meaning is negative) can be misread.
2. Very short Hinglish messages can have too little context for either model.
3. Two complaints in one review can be difficult to order; the brief says to select the main/first complaint, but the generated labels can be ambiguous.

Replace these with two or three real examples observed in your evaluation or manual review.

## 5. One number that shows it works

On the held-out set, theme accuracy was **[value]** and sentiment accuracy was **[value]** across **[N]** reviews. These are local validation results, not a guarantee of the AZ4C hidden-test score.
