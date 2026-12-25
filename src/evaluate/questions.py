import json
import sys
from collections import Counter
from pathlib import Path

from src.evaluate.metrics import contains_words, normalise

TYPES = {"problem", "method", "results", "dataset", "table", "unanswerable"}
SPLITS = {"dev": 15, "test": 35}  # questions in each


def load_questions(path="eval/questions.jsonl"):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_pages(folder="data/processed/extracted_text"):
    pages = {}
    for path in Path(folder).glob("*.json"):
        paper = json.loads(path.read_text(encoding="utf-8"))
        pages[paper["paper_id"]] = {p["page_num"]: p["text"] for p in paper["pages"]}
    return pages


def find_problems(questions, pages):
    problems = []
    seen_ids = set()
    paper_split = {}

    for q in questions:
        def report(message):
            problems.append(f"{q['id']}: {message}")

        if q["id"] in seen_ids:
            report("duplicate ID")
        seen_ids.add(q["id"])

        if q["type"] not in TYPES:
            report(f"unknown type {q['type']!r}")
        if q["split"] not in SPLITS:
            report(f"unknown split {q['split']!r}")
        if paper_split.setdefault(q["paper_id"], q["split"]) != q["split"]:
            report(f"paper {q['paper_id']} is in both splits")

        if q["type"] == "unanswerable":
            if q["evidence"] or q["reference_answer"] is not None:
                report("unanswerable question has an answer or evidence")
            continue
        if not q["evidence"] or not q["reference_answer"]:
            report("missing answer or evidence")

        for item in q["evidence"]:
            words = normalise(item["quote"]).split()
            if not 8 <= len(words) <= 40:
                report(f"quote has {len(words)} words, needs 8 to 40")
            elif not contains_words(pages.get(q["paper_id"], {}).get(item["page"], ""), words):
                report(f"quote not found on page {item['page']}")

    return problems


def ready_questions(questions, split):
    """Return one split, or stop if it is incomplete or has unapproved questions."""
    rows = [q for q in questions if q["split"] == split]
    if len(rows) != SPLITS[split]:
        raise SystemExit(f"{split} has {len(rows)} of {SPLITS[split]} questions")
    unapproved = [q["id"] for q in rows if not q["approved"]]
    if unapproved:
        raise SystemExit(f"Not approved yet: {', '.join(unapproved)}")
    return rows


if __name__ == "__main__":
    questions = load_questions()
    print(f"{len(questions)} questions")
    for split in sorted(SPLITS):
        rows = [q for q in questions if q["split"] == split]
        print(split, len(rows), dict(Counter(q["type"] for q in rows)))
    print("authors", dict(Counter(q["author"] for q in questions)))
    print("approved", sum(q["approved"] for q in questions))

    problems = find_problems(questions, load_pages())
    print("\n".join(problems) or "No problems found")
    sys.exit(1 if problems else 0)
