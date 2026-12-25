import pytest

from src.evaluate.questions import find_problems, ready_questions

QUOTE = "one two three four five six seven eight nine ten"
PAGES = {"p1": {1: f"Start {QUOTE} end " + "word " * 50}}


def question(**changes):
    return {
        "id": "q1", "split": "dev", "type": "results", "paper_id": "p1",
        "question": "What?", "reference_answer": "Ten.",
        "evidence": [{"page": 1, "quote": QUOTE}],
        "author": "claude", "approved": False, **changes,
    }


def test_valid_questions_have_no_problems():
    unanswerable = question(id="q2", type="unanswerable", reference_answer=None, evidence=[])
    assert find_problems([question(), unanswerable], PAGES) == []


@pytest.mark.parametrize("changes", [
    {"evidence": [{"page": 1, "quote": QUOTE.replace("five", "fifty")}]},
    {"evidence": [{"page": 9, "quote": QUOTE}]},
    {"evidence": [{"page": 1, "quote": "one two three four five six seven"}]},
    {"evidence": [{"page": 1, "quote": " ".join(["word"] * 41)}]},
    {"evidence": []},
    {"type": "unanswerable", "reference_answer": None},
    {"type": "other"},
    {"split": "train"},
])
def test_bad_question_is_named(changes):
    problems = find_problems([question(**changes)], PAGES)
    assert len(problems) == 1
    assert "q1" in problems[0]


def test_duplicate_id_is_named():
    problems = find_problems([question(), question()], PAGES)
    assert len(problems) == 1
    assert "q1" in problems[0]


def test_paper_in_both_splits_is_named():
    problems = find_problems([question(), question(id="q2", split="test")], PAGES)
    assert len(problems) == 1
    assert "q2" in problems[0]


def test_scoring_needs_a_complete_approved_split():
    ready = [question(id=f"q{n}", approved=True) for n in range(15)]
    assert ready_questions(ready, "dev") == ready
    with pytest.raises(SystemExit, match="14 of 15"):
        ready_questions(ready[:14], "dev")
    with pytest.raises(SystemExit, match="q3"):
        ready_questions([{**q, "approved": q["id"] != "q3"} for q in ready], "dev")
