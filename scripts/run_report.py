"""Print a weekly complaints report for every week in data/reviews.csv."""
from collections import defaultdict
import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from datetime import date, timedelta
import json

from reviews import load_reviews, weekly_report


def main():
    rows = load_reviews()
    if not rows:
        raise SystemExit("No reviews found. Run: python data/generate.py --me YOUR_INVITATION_EMAIL")
    first = min(date.fromisoformat(r["date"]) for r in rows)
    last = max(date.fromisoformat(r["date"]) for r in rows)
    monday = first - timedelta(days=first.weekday())
    while monday <= last:
        report = weekly_report(rows, monday.isoformat())
        print(f"\nWEEK STARTING {monday.isoformat()}")
        print(json.dumps(report, indent=2, ensure_ascii=False))
        monday += timedelta(days=7)


if __name__ == "__main__":
    main()
