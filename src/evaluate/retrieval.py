import argparse
import json
from pathlib import Path

from src.evaluate.metrics import first_hit_rank, within_budget
from src.evaluate.questions import SPLITS, load_questions, ready_questions

EVERYTHING = 1_000_000


def summarise(rows):
    return {
        "n": len(rows),
        "budget_hits": sum(row["in_budget"] for row in rows),
        "hit_at_5": sum(row["rank"] is not None and row["rank"] <= 5 for row in rows),
        "mrr": sum(1 / row["rank"] for row in rows if row["rank"]) / len(rows),
    }


def score(questions, retrieve, count_tokens):
    rows = []
    for q in questions:
        chunks, _ = retrieve(q["paper_id"], q["question"], top_k=EVERYTHING)
        rank = first_hit_rank(chunks, q["evidence"])
        token_counts = [count_tokens(chunk["text"]) for chunk in chunks]
        rows.append({
            "id": q["id"],
            "type": q["type"],
            "rank": rank,
            "in_budget": within_budget(token_counts, rank),
        })
    return rows


def show(name, result):
    n = result["n"]
    print(
        f"{name:10} in first 1,000 tokens {result['budget_hits']}/{n} ({result['budget_hits'] / n:.0%})"
        f" | Hit@5 {result['hit_at_5']}/{n} ({result['hit_at_5'] / n:.0%}) | MRR {result['mrr']:.2f}"
    )


def main():
    parser = argparse.ArgumentParser(description="Score how well the app finds the evidence.")
    parser.add_argument("--split", choices=SPLITS, default="dev")
    split = parser.parse_args().split
    questions = [q for q in ready_questions(load_questions(), split) if q["type"] != "unanswerable"]

    # Imported here because it loads the model and needs an API key.
    from src.rag.rag_pipeline import embedding_model, retrieve_chunks

    def count_tokens(text):
        return len(embedding_model.tokenizer.tokenize(text))

    rows = score(questions, retrieve_chunks, count_tokens)
    show("all", summarise(rows))
    for type_ in sorted({row["type"] for row in rows}):
        show(type_, summarise([row for row in rows if row["type"] == type_]))

    out = Path(f"eval/results/baseline/retrieval_{split}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summarise(rows), "questions": rows}, indent=2), encoding="utf-8")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
