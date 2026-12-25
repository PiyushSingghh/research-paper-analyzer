# Stage 2 Measure Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Score today's app on 50 checked questions and publish the "before" numbers.

**Architecture:** Questions live in one JSONL file. A new `src/evaluate/` package validates them, scores retrieval, then generates and judges answers. It calls the app's own functions, so it measures what users get.

**Tech Stack:** Python 3.12 in `.venv`, pytest, Groq. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-12-25-evaluation-first-rag-design.md`, Stage 2

## Global Constraints

- Do not change `src/app`, `src/parser` or `src/rag`. This stage measures; it does not improve.
- 50 questions: 40 answerable, 10 unanswerable. Development: 15 (12 + 3). Test: 35 (28 + 7).
- No paper appears in both splits. Piyush approves every question and writes at least 15.
- Hit: a chunk contains at least 80% of an evidence quote as one continuous run of words, after normalising spaces and case.
- Report counts with percentages. The baseline is built-in mode with only the retired LLM replaced.
- Judge: `openai/gpt-oss-120b`. App model: `src.config.GROQ_MODEL`.
- Tests use no network and no key. Never print a key.
- Work on branch `stage-2-measure`. Do not push without Piyush's yes.

## Papers

Drawn with `random.Random(42).sample(sorted(paper_ids), 17)`, so they were not chosen for being easy.

- **Development (5):** 2410.01912v1, 2106.11895v2, 1809.04281v3, 2207.13861v2, 2205.10102v3
- **Test (12):** 2204.07908v1, 2108.07249v1, 2106.02277v1, 2404.03663v1, 2105.13677v5, 2407.00261v2, 2305.18415v3, 2004.13542v4, 2508.10893v1, 2602.08216v2, 2203.14508v1, 2504.14092v1

## Question mix

Fixed before any scoring, so it cannot be adjusted to suit the results.

| Type | Development | Test |
|---|---|---|
| problem | 2 | 6 |
| method | 3 | 7 |
| results | 3 | 7 |
| dataset | 2 | 4 |
| table | 2 | 4 |
| unanswerable | 3 | 7 |

## Review Focus

- A fact stated in two places (abstract and results): either place counts as a hit (Task 1 test).
- A quote that does not match the paper's extracted text: validation names the question (Task 1 test).
- Groq stops halfway through: a rerun continues and pays for nothing twice (Task 4 test).
- The model returns an empty answer: counted as incorrect, not as a refusal (Task 4 test).
- The judge returns something unreadable: the run stops with the question ID instead of guessing a score (Task 4 test).

---

### Task 1: Question format and scoring rules

**Files:**
- Create: `src/evaluate/questions.py`, `src/evaluate/metrics.py`
- Test: `tests/test_questions.py`, `tests/test_metrics.py`

**Interfaces:**
- `questions.load_questions(path="eval/questions.jsonl") -> list[dict]`
- `questions.find_problems(questions: list[dict], pages: dict[str, dict[int, str]]) -> list[str]`; `pages` maps paper ID to page number to text
- `metrics.is_hit(chunk_text: str, evidence: list[dict]) -> bool`
- `metrics.first_hit_rank(chunks: list[dict], evidence: list[dict]) -> int | None`, counting from 1
- `metrics.within_budget(token_counts: list[int], rank: int | None, budget: int = 1000) -> bool`

One question per line:

```json
{"id": "q001", "split": "dev", "type": "results", "paper_id": "1809.04281v3", "question": "...", "reference_answer": "...", "evidence": [{"page": 2, "quote": "..."}], "author": "claude", "approved": false}
```

`evidence` lists every place the paper states the answer. It is `[]` for unanswerable questions, whose `reference_answer` is `null`.

- [ ] **Step 1:** Run `git switch -c stage-2-measure` and commit this plan: `docs: add stage 2 plan`.
- [ ] **Step 2: Write the failing metric tests**

```python
QUOTE = "one two three four five six seven eight nine ten"
EVIDENCE = [{"page": 1, "quote": QUOTE}]

def test_hit_ignores_case_and_spacing():
    assert is_hit("Start ONE two\nthree  four five six seven eight nine ten end", EVIDENCE)

def test_eight_of_ten_words_in_a_row_is_a_hit():
    assert is_hit("one two three four five six seven eight", EVIDENCE)

def test_seven_of_ten_words_in_a_row_is_a_miss():
    assert not is_hit("one two three four five six seven", EVIDENCE)

def test_same_words_out_of_order_are_a_miss():
    assert not is_hit("ten nine eight seven six five four three two one", EVIDENCE)

def test_partial_words_do_not_count():
    assert not is_hit("the art was", [{"page": 1, "quote": "he art wa"}])

def test_any_evidence_place_counts():
    assert is_hit("abstract wording of it", [*EVIDENCE, {"page": 1, "quote": "abstract wording of it"}])

def test_first_hit_rank():
    chunks = [{"text": "nothing"}, {"text": QUOTE}]
    assert first_hit_rank(chunks, EVIDENCE) == 2
    assert first_hit_rank(chunks[:1], EVIDENCE) is None

def test_budget_includes_the_whole_hit_chunk():
    assert within_budget([400, 600, 1], 2)
    assert not within_budget([400, 601], 2)
    assert not within_budget([400], None)
```

- [ ] **Step 3: Write the failing question tests.** Start from one valid question and page. Assert `find_problems` returns `[]` for it, and one message containing the question ID for each of these changes: a quote missing from its page; a quote under 8 or over 40 words (40 always fits in one chunk because chunks overlap by 50 words); an answerable question without evidence; an unanswerable one with evidence; a duplicate ID; a paper in both splits; an unknown type or split.
- [ ] **Step 4:** Run `.venv/Scripts/python.exe -m pytest`. Expected: import errors for both modules.
- [ ] **Step 5:** Implement both modules. Compare whole words, using the same normalisation in both. Running `python -m src.evaluate.questions` validates the real file, prints counts by split, type, author and approval, and exits with code 1 if there are problems.
- [ ] **Step 6:** Run the tests. Expected: all pass. Commit: `feat: add question format and retrieval metrics`.

### Task 2: Write and check the questions (Piyush's part)

**Files:** Create `eval/questions.jsonl`, `eval/REVIEW.md`

- [ ] **Step 1:** Claude drafts up to 35 questions from the papers, never looking at what the app retrieves. Questions use different wording from the paper. For unanswerable ones, Claude searches the full text to confirm the answer is absent.
- [ ] **Step 2:** Claude writes `eval/REVIEW.md`: for each question, the type, question, reference answer, quotes, and a link to the page (`https://arxiv.org/pdf/<paper_id>#page=<n>`). Development questions come first.
- [ ] **Step 3:** Piyush checks each one: is the question clear, is the answer right, is the quote really on that page? Piyush replies with approvals and corrections by ID.
- [ ] **Step 4:** Piyush writes at least 15 questions, including at least 3 unanswerable ones, giving paper, question, answer and page. Claude says which papers and types are still needed, finds the exact quote, and shows it to Piyush for approval.
- [ ] **Step 5:** Run `python -m src.evaluate.questions`. Expected: no problems, 50 approved, at least 15 by Piyush, and counts matching the question mix table.
- [ ] **Step 6:** Commit: `feat: add 50 checked evaluation questions`. From here the test questions are frozen. A later correction needs its own commit that gives the reason, and every version is scored again.

### Task 3: Score retrieval

**Files:**
- Create: `src/evaluate/retrieval.py`
- Test: `tests/test_retrieval_eval.py`

**Interfaces:**
- Consumes: Task 1 functions; `src.rag.rag_pipeline.retrieve_chunks(paper_id, query, max_page=2, top_k=3)`
- Produces: `summarise(rows: list[dict]) -> dict` with keys `n`, `budget_hits`, `hit_at_5`, `mrr`; each row has `type`, `rank` and `in_budget`

- [ ] **Step 1: Write the failing test**

```python
def test_summarise():
    rows = [
        {"type": "problem", "rank": 1, "in_budget": True},
        {"type": "results", "rank": 4, "in_budget": False},
        {"type": "results", "rank": 6, "in_budget": False},
        {"type": "table", "rank": None, "in_budget": False},
    ]
    result = summarise(rows)
    assert (result["n"], result["budget_hits"], result["hit_at_5"]) == (4, 1, 2)
    assert result["mrr"] == pytest.approx((1 + 1/4 + 1/6) / 4)
```

- [ ] **Step 2:** Implement `python -m src.evaluate.retrieval --split dev|test` (default `dev`). Get the full ranking by passing a very large `top_k`, leaving `max_page` at the app's default. Count tokens with the MiniLM tokenizer without truncation, and keep that tokenizer for every later version. Score answerable questions only. Refuse to run if any question in the split is unapproved.
- [ ] **Step 3:** The command prints totals and results by type, and writes `eval/results/baseline/retrieval_<split>.json` with the per-question ranks. Import `rag_pipeline` inside the main function, so tests need no key or model.
- [ ] **Step 4:** Run the tests, then both splits. Check two hits and two misses by hand against the retrieved text. Commit: `feat: score baseline retrieval`.

### Task 4: Score answers

**Files:**
- Create: `src/evaluate/answers.py`
- Test: `tests/test_answers_eval.py`

**Interfaces:**
- Consumes: `retrieve_chunks` with the app's defaults; `generate_answer(query, top_chunks)`
- Produces:
  - `is_refusal(answer: str) -> bool`: contains `could not find a confident answer`, ignoring case
  - `parse_verdict(text: str) -> bool`: reads JSON `{"correct": true}`; raises `ValueError` on anything else
  - `run(questions, answer_fn, judge_fn, out_path) -> list[dict]`: appends each finished row and skips IDs already in the file
  - `summarise_answers(rows) -> dict`

- [ ] **Step 1: Write the failing tests** with fake answer and judge functions:
  - A rerun after a crash on question 2 calls `answer_fn` once for question 1 in total.
  - An empty or `None` answer is recorded as incorrect and not refused, without calling the judge.
  - A refusal is not sent to the judge: right for unanswerable questions, wrong for answerable ones.
  - An unanswerable question that gets an answer counts as a failed refusal, without calling the judge.
  - `parse_verdict` raises on prose, on missing `correct`, and on `"correct": "yes"`; `run` adds the question ID to the error.
- [ ] **Step 2:** Implement. The judge sees only the question, reference answer and app answer. It is told that extra correct detail is fine, and that a wrong number or a contradiction is not. Use temperature 0 and JSON output. The Groq client retries up to 5 times on rate limits.
- [ ] **Step 3:** `python -m src.evaluate.answers --split dev|test` writes `eval/results/baseline/answers_<split>.jsonl` and prints: correct answers, cited pages that contain the evidence, correct refusals on unanswerable questions, and wrong refusals on answerable ones. It has the same approval check as Task 3.
- [ ] **Step 4:** Run the tests, then `dev`, then `test`. Commit: `feat: score baseline answers`.

### Task 5: Check the judge and publish

**Files:**
- Create: `eval/to_label.md`, `eval/human_labels.json`
- Modify: `README.md`

- [ ] **Step 1:** From the judged test answers, pick 20 with `random.Random(42)`. If there are fewer than 20, use all of them and add judged development answers; say in the README how many were labelled. Write them to `eval/to_label.md` without the judge's verdicts.
- [ ] **Step 2:** Piyush marks each one correct or incorrect before seeing any verdict. Save the marks in `human_labels.json`.
- [ ] **Step 3:** Report agreement as a count and list every disagreement. If the judge agrees on fewer than 85% (17 of 20), correct the judge's instructions using development answers, rerun, and report both attempts.
- [ ] **Step 4:** Add an **Evaluation** section to the README: the baseline table with counts, how the questions were made, the split, judge agreement, that one test question is worth about 3.6 points, and the two commands. Replace "Accuracy has not been measured yet" with a link to it.
- [ ] **Step 5:** Run the full test suite, then an independent review of the branch. Commit: `docs: publish baseline results`. Merging needs Piyush's yes.
