from src import library


def test_overview_starts_with_the_opening_and_repeats_nothing(monkeypatch):
    chunks = [{"page": page, "text": f"text {page}"} for page in range(1, 6)]
    monkeypatch.setattr(library, "rank_chunks", lambda *args: [chunks[4], chunks[0], chunks[2]])
    monkeypatch.setattr(library, "take_context", lambda ranked: ranked)
    found = library.find_overview({"chunks": chunks, "embeddings": None}, "What is the method?")
    assert [chunk["page"] for chunk in found] == [1, 2, 5, 3]
