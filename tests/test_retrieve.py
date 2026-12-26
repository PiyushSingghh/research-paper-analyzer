import numpy as np

import src.retrieve as retrieve


def test_rank_chunks_returns_every_chunk_best_first(monkeypatch):
    class Reranker:
        def predict(self, pairs, **options):
            return [len(text) for _, text in pairs]

    monkeypatch.setattr(retrieve, "embed", lambda texts, model: np.array([[1.0, 0.0]]))
    monkeypatch.setattr(retrieve, "load_reranker", Reranker)
    chunks = [{"text": "short"}, {"text": "the longest"}, {"text": "longer"}]
    ranked = retrieve.rank_chunks("q", chunks, np.array([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]]))
    assert [chunk["text"] for chunk in ranked] == ["the longest", "longer", "short"]
    assert retrieve.rank_chunks("q", [], np.zeros((0, 2))) == []


def test_take_context_stops_at_the_budget_but_keeps_one(monkeypatch):
    monkeypatch.setattr(retrieve, "count_tokens", lambda texts: [600, 300, 200][:len(texts)])
    chunks = [{"text": "a"}, {"text": "b"}, {"text": "c"}]
    assert retrieve.take_context(chunks) == chunks[:2]
    assert retrieve.take_context(chunks, budget=10) == chunks[:1]


def test_rerank_only_touches_the_top(monkeypatch):
    class Reranker:
        def predict(self, pairs, **options):
            return [int(text) for _, text in pairs]

    monkeypatch.setattr(retrieve, "load_reranker", Reranker)
    assert retrieve.rerank("q", ["1", "2", "9"], [0, 1, 2], depth=2) == [1, 0, 2]
