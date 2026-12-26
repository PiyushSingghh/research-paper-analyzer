"""Rank the chunks of one paper against a question."""
from functools import lru_cache

import numpy as np

EMBEDDER = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER = "cross-encoder/ms-marco-MiniLM-L6-v2"
CONTEXT_TOKENS = 1000


@lru_cache
def load_embedder(name=EMBEDDER):
    # Imported here because it is slow, and the tests do not need it.
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name, device="cpu")


@lru_cache
def load_reranker():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(RERANKER, device="cpu")


def count_tokens(texts):
    """Return the token count of each text."""
    if not texts:
        return []
    tokenizer = load_embedder().tokenizer
    return [len(ids) for ids in tokenizer(texts, add_special_tokens=False, verbose=False)["input_ids"]]


def embed(texts, model=EMBEDDER):
    return load_embedder(model).encode(texts, normalize_embeddings=True)


def meaning_scores(question, embeddings, model=EMBEDDER):
    """Cosine similarity: the embeddings are normalised, so a dot product is enough."""
    return embeddings @ embed([question], model)[0]


def order(scores):
    return [int(i) for i in np.argsort(-np.asarray(scores), kind="stable")]


def rerank(question, texts, ranking, depth=20):
    """Let a slower, more accurate model reorder the best chunks by reading each with the question."""
    top = ranking[:depth]
    scores = load_reranker().predict([(question, texts[i]) for i in top], show_progress_bar=False)
    return [top[i] for i in order(scores)] + ranking[depth:]


def rank_chunks(question, chunks, embeddings):
    """Return every chunk, best first."""
    if not chunks:
        return []
    ranking = order(meaning_scores(question, embeddings))
    return [chunks[i] for i in rerank(question, [chunk["text"] for chunk in chunks], ranking)]


def take_context(ranked, budget=CONTEXT_TOKENS):
    """Return the best chunks that fit the token budget, always at least one."""
    kept, used = [], 0
    for chunk, size in zip(ranked, count_tokens([chunk["text"] for chunk in ranked])):
        if kept and used + size > budget:
            break
        kept.append(chunk)
        used += size
    return kept
