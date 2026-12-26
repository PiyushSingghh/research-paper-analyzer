"""Search ideas that were tested but did not clearly help, so the app does not use them.

They stay here so the README table can be reproduced.
"""
import re
from collections import Counter

import numpy as np

MAX_TOKENS = 250  # MiniLM ignores everything after 256
OVERLAP_WORDS = 50  # longer than any evidence quote, so none is cut in half
MIN_SECTION_WORDS = 50

HEADING = re.compile(
    r"^(?:(?P<number>\d{1,2}(?:\.\d{1,2}){0,2})\.?\s+[A-Z][^\n]{2,70}"  # 3.1 Training
    r"|[IVX]{1,4}\.\s+[A-Z][A-Z \-]{3,60}"  # II. RELATED WORK
    r"|(?i:abstract|introduction|conclusions?|appendix))\s*$",
    re.MULTILINE,
)
REFERENCES = re.compile(r"^\s*(?:\d{1,2}\.?\s+)?(?:references|bibliography)\s*$", re.MULTILINE | re.IGNORECASE)
YEAR = re.compile(r"\b(?:19|20)\d\d\b")


def drop_references(pages):
    """Remove the reference list but keep an appendix that follows it."""
    kept, in_references = [], False
    for page in pages:
        text = page["text"]
        # shortcut: works on whole pages, so an appendix starting on the last reference page is lost
        if in_references and len(YEAR.findall(text)) >= 8:
            continue
        in_references = False
        heading = REFERENCES.search(text)
        if heading:
            text, in_references = text[:heading.start()], True
        kept.append({**page, "text": text})
    return kept


def find_headings(text, last):
    """Return where sections start, and the last section number seen."""
    starts = set()
    for match in HEADING.finditer(text):
        if match["number"]:
            number = tuple(int(part) for part in match["number"].split("."))
            # Numbers must count up, or table rows such as "60 Desk" would look like headings.
            if number <= last or number[0] > last[0] + 1:
                continue
            last = number
        starts.add(match.start())
    return starts, last


def section_chunks(pages, count_tokens):
    """Split pages into overlapping chunks that begin at section headings where possible.

    count_tokens takes a list of words and returns the token count of each.
    """
    words, last = [], (0,)  # (word, page number, starts a section)
    for page in drop_references(pages):
        starts, last = find_headings(page["text"], last)
        words += [(m.group(), page["page_num"], m.start() in starts) for m in re.finditer(r"\S+", page["text"])]
    sizes = count_tokens([word for word, _, _ in words])

    chunks, start = [], 0
    while start < len(words):
        end, total = start, 0
        while end < len(words):
            new_section = words[end][2] and end - start >= MIN_SECTION_WORDS
            too_long = end > start and total + sizes[end] > MAX_TOKENS
            if new_section or too_long:
                break
            total += sizes[end]
            end += 1
        part = words[start:end]
        chunks.append({
            "pages": sorted({page for _, page, _ in part}),
            "text": " ".join(word for word, _, _ in part),
        })
        if end == len(words):
            break
        start = end if words[end][2] else max(end - OVERLAP_WORDS, start + 1)
    return chunks


def keyword_scores(question, texts, k1=1.5, b=0.75):
    """BM25: rare question words count more, and long chunks get no advantage."""
    documents = [Counter(re.findall(r"\w+", text.lower())) for text in texts]
    lengths = np.array([sum(doc.values()) for doc in documents])
    scores = np.zeros(len(texts))
    for word in set(re.findall(r"\w+", question.lower())):
        counts = np.array([doc[word] for doc in documents])
        containing = np.count_nonzero(counts)
        rarity = np.log(1 + (len(texts) - containing + 0.5) / (containing + 0.5))
        scores += rarity * counts * (k1 + 1) / (counts + k1 * (1 - b + b * lengths / max(lengths.mean(), 1)))
    return scores


def fuse(rankings, k=60):
    """Reciprocal rank fusion: items near the top of either ranking rise."""
    scores = Counter()
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] += 1 / (k + rank)
    return sorted(scores, key=lambda item: -scores[item])
