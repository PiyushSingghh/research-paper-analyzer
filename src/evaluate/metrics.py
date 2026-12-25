def normalise(text):
    return " ".join(text.lower().split())


def contains_words(text, words):
    return f" {' '.join(words)} " in f" {normalise(text)} "


def is_hit(chunk_text, evidence):
    """True if the chunk holds at least 80% of any quote as one run of words."""
    for item in evidence:
        words = normalise(item["quote"]).split()
        size = -(-len(words) * 4 // 5)  # 80%, rounded up
        if any(
            contains_words(chunk_text, words[start:start + size])
            for start in range(len(words) - size + 1)
        ):
            return True
    return False


def first_hit_rank(chunks, evidence):
    for rank, chunk in enumerate(chunks, start=1):
        if is_hit(chunk["text"], evidence):
            return rank
    return None


def within_budget(token_counts, rank, budget=1000):
    return rank is not None and sum(token_counts[:rank]) <= budget
