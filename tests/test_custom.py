from reviews import classify, weekly_report


def test_empty_and_batch_order():
    assert classify([]) == []
    got = classify(["food was ice cold", "rider shouted at me", "payment deducted but order not placed"])
    assert [x["theme"] for x in got] == ["cold_food", "rude_staff", "app_issue"]


def test_hinglish_and_sarcasm():
    got = classify(["khana bilkul thanda tha", "great, only 90 minutes late 👏"])
    assert got[0]["theme"] == "cold_food"
    assert got[1]["theme"] == "late_delivery"
    assert got[1]["sentiment"] == "negative"


def test_weekly_report_tie_breaks_alphabetically_and_earliest_example():
    rows = [
        {"date": "2026-10-07", "text": "late second", "theme": "late_delivery", "sentiment": "negative"},
        {"date": "2026-10-06", "text": "cold first", "theme": "cold_food", "sentiment": "negative"},
        {"date": "2026-10-05", "text": "late first", "theme": "late_delivery", "sentiment": "negative"},
        {"date": "2026-10-12", "text": "next week", "theme": "price", "sentiment": "negative"},
    ]
    assert weekly_report(rows, "2026-10-05") == [
        {"theme": "late_delivery", "count": 2, "example": "late first"},
        {"theme": "cold_food", "count": 1, "example": "cold first"},
    ]


def test_report_classifies_unlabelled_rows():
    rows = [{"date": "2026-10-05", "text": "the biryani arrived ice cold"}]
    assert weekly_report(rows, "2026-10-05")[0]["theme"] == "cold_food"
