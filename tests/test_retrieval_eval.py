import pytest

from src.evaluate.retrieval import summarise


def test_summarise():
    rows = [
        {"type": "problem", "rank": 1, "in_budget": True},
        {"type": "results", "rank": 4, "in_budget": False},
        {"type": "results", "rank": 6, "in_budget": False},
        {"type": "table", "rank": None, "in_budget": False},
    ]
    result = summarise(rows)
    assert (result["n"], result["budget_hits"], result["hit_at_5"], result["ceiling"]) == (4, 1, 2, 3)
    assert result["mrr"] == pytest.approx((1 + 1 / 4 + 1 / 6) / 4)
