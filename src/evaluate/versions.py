"""The search versions compared in the README. The last one is what the app uses."""
from functools import lru_cache

from src.evaluate.experiments import fuse, keyword_scores, section_chunks
from src.evaluate.questions import load_pages
from src.ingest import chunk_pages
from src.retrieve import EMBEDDER, count_tokens, embed, meaning_scores, order, rank_chunks

BGE = "BAAI/bge-small-en-v1.5"
BGE_PREFIX = "Represent this sentence for searching relevant passages: "

VERSIONS = ["baseline", "whole paper", "section chunks", "bge embeddings", "hybrid search", "reranking"]

load_pages = lru_cache(load_pages)


@lru_cache(maxsize=None)
def prepare(paper_id, sections=False, model=EMBEDDER):
    pages = [{"page_num": n, "text": text} for n, text in load_pages()[paper_id].items()]
    chunks = section_chunks(pages, count_tokens) if sections else chunk_pages(pages)
    return chunks, embed([chunk["text"] for chunk in chunks], model)


def search(version, paper_id, question):
    """Return the paper's chunks, best first. Every version after "whole paper" adds one change to it."""
    model = BGE if version == "bge embeddings" else EMBEDDER
    chunks, embeddings = prepare(paper_id, version == "section chunks", model)
    if version == "reranking":
        return rank_chunks(question, chunks, embeddings)

    if version == "baseline":  # the original app only searched pages 1 and 2
        keep = [i for i, chunk in enumerate(chunks) if chunk["page"] <= 2]
        chunks, embeddings = [chunks[i] for i in keep], embeddings[keep]
    ranking = order(meaning_scores(BGE_PREFIX + question if model == BGE else question, embeddings, model))
    if version == "hybrid search":
        ranking = fuse([ranking, order(keyword_scores(question, [chunk["text"] for chunk in chunks]))])
    return [chunks[i] for i in ranking]
