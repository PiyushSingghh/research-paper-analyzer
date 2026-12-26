import argparse
import json
import time
from pathlib import Path

from src.evaluate.metrics import first_hit_rank, within_budget
from src.evaluate.questions import SPLITS, load_questions, ready_questions
from src.evaluate.versions import VERSIONS, search
from src.retrieve import count_tokens


def summarise(rows):
    return {
        "n": len(rows),
        "budget_hits": sum(row["in_budget"] for row in rows),
        "hit_at_5": sum(row["rank"] is not None and row["rank"] <= 5 for row in rows),
        "ceiling": sum(row["rank"] is not None for row in rows),
        "mrr": sum(1 / row["rank"] for row in rows if row["rank"]) / len(rows),
    }


def score(questions, version):
    rows = []
    for q in questions:
        search(version, q["paper_id"], q["question"])  # loads models and builds the index, so only search is timed
        start = time.perf_counter()
        chunks = search(version, q["paper_id"], q["question"])
        seconds = time.perf_counter() - start
        rank = first_hit_rank(chunks, q["evidence"])
        rows.append({
            "id": q["id"],
            "type": q["type"],
            "rank": rank,
            "in_budget": within_budget(count_tokens([chunk["text"] for chunk in chunks]), rank),
            "ms": round(seconds * 1000),
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description="Score how well each search version finds the evidence.")
    parser.add_argument("--split", choices=SPLITS, default="dev")
    split = parser.parse_args().split
    questions = [q for q in ready_questions(load_questions(), split) if q["type"] != "unanswerable"]

    results = {}
    print("| Version | Evidence in first 1,000 tokens | Hit@5 | MRR | Ceiling | Search time |")
    print("|---|---|---|---|---|---|")
    for version in VERSIONS:
        rows = score(questions, version)
        s = summarise(rows)
        n = s["n"]
        ms = sorted(row["ms"] for row in rows)[n // 2]
        results[version] = {"summary": {**s, "median_ms": ms}, "questions": rows}
        print(
            f"| {version} | {s['budget_hits']}/{n} ({s['budget_hits'] / n:.0%}) | {s['hit_at_5']}/{n}"
            f" | {s['mrr']:.2f} | {s['ceiling']}/{n} | {ms} ms |",
            flush=True,
        )

    out = Path(f"eval/results/retrieval_{split}.json")
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
