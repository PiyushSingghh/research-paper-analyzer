import pytest

from src.evaluate.answers import is_refusal, parse_verdict, run, summarise_answers

REFUSAL = 'I could not find a confident answer in the retrieved paper sections.'


def question(id="q1", type="results"):
    evidence = [] if type == "unanswerable" else [{"page": 1, "quote": "x"}]
    return {"id": id, "type": type, "question": "What?", "reference_answer": "Ten.", "evidence": evidence}


def never_judge(q, answer):
    raise AssertionError("the judge should not be called")


def test_rerun_continues_without_paying_twice(tmp_path):
    out = tmp_path / "answers.jsonl"
    calls = []

    def crash_on_second(q):
        calls.append(q["id"])
        if len(calls) == 2:
            raise ConnectionError("Groq stopped")
        return "Ten.", [1]

    questions = [question("q1"), question("q2")]
    judge = lambda q, answer: '{"correct": true}'
    with pytest.raises(ConnectionError):
        run(questions, crash_on_second, judge, out)
    rows = run(questions, crash_on_second, judge, out)
    assert calls == ["q1", "q2", "q2"]
    assert [row["id"] for row in rows] == ["q1", "q2"]


@pytest.mark.parametrize("answer", ["", "  ", None])
@pytest.mark.parametrize("type", ["results", "unanswerable"])
def test_empty_answer_is_incorrect_not_refused(tmp_path, answer, type):
    [row] = run([question(type=type)], lambda q: (answer, [1]), never_judge, tmp_path / "a.jsonl")
    assert (row["correct"], row["refused"]) == (False, False)


@pytest.mark.parametrize("type, correct", [("results", False), ("unanswerable", True)])
def test_refusal_is_scored_without_the_judge(tmp_path, type, correct):
    [row] = run([question(type=type)], lambda q: (REFUSAL, [1]), never_judge, tmp_path / "a.jsonl")
    assert (row["correct"], row["refused"]) == (correct, True)


def test_answering_the_unanswerable_is_incorrect(tmp_path):
    [row] = run([question(type="unanswerable")], lambda q: ("Ten.", [1]), never_judge, tmp_path / "a.jsonl")
    assert (row["correct"], row["refused"]) == (False, False)


def test_is_refusal_ignores_case():
    assert is_refusal("Answer: i COULD NOT find a confident answer.")
    assert not is_refusal("Ten.")


@pytest.mark.parametrize("text", ["It looks correct.", "{}", "[]", '{"correct": "yes"}', None])
def test_unreadable_verdict_raises(text):
    with pytest.raises(ValueError):
        parse_verdict(text)


def test_unreadable_verdict_names_the_question(tmp_path):
    out = tmp_path / "a.jsonl"
    with pytest.raises(ValueError, match="q7"):
        run([question("q7")], lambda q: ("Ten.", [1]), lambda q, a: "Looks good", out)


def test_summary_counts():
    rows = [
        {"type": "results", "correct": True, "refused": False, "cited_pages": [1, 2], "evidence_pages": [1]},
        {"type": "table", "correct": False, "refused": True, "cited_pages": [1], "evidence_pages": [7]},
        {"type": "unanswerable", "correct": True, "refused": True, "cited_pages": [1], "evidence_pages": []},
        {"type": "unanswerable", "correct": False, "refused": False, "cited_pages": [1], "evidence_pages": []},
    ]
    assert summarise_answers(rows) == {
        "answerable": 2, "correct": 1, "wrong_refusals": 1,
        "cited_pages": 2, "cited_pages_with_evidence": 1,
        "unanswerable": 2, "correct_refusals": 1,
    }
