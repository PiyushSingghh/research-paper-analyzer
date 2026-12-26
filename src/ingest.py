"""Turn a PDF into chunks that remember which page they came from."""
import re

import fitz


def read_pdf(data):
    """Return [{"page_num", "text"}] for the bytes of a PDF."""
    with fitz.open(stream=data, filetype="pdf") as doc:
        return [{"page_num": n, "text": page.get_text()} for n, page in enumerate(doc, start=1)]


def is_bad_chunk(text):
    """Filter out fragments, captions, reference lists and number-heavy text."""
    letters = sum(c.isalpha() for c in text)
    return (
        len(text.split()) < 40
        or text.lower().startswith(("figure", "fig.", "table", "references", "appendix", "publication date"))
        or letters / len(text) < 0.5
        or (re.search(r"\[\d+\]", text) is not None and len(text.split()) < 80)
    )


def chunk_pages(pages):
    """Split each page into chunks of 200 words that overlap by 50."""
    chunks = []
    for page in pages:
        words = page["text"].split()
        texts = [" ".join(words[start:start + 200]) for start in range(0, len(words), 150)]
        chunks += [{"page": page["page_num"], "text": text} for text in texts if not is_bad_chunk(text)]
    return chunks
