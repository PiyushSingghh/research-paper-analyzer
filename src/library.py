"""Papers the app can answer questions about: 50 built in, plus uploads.

Run `python -m src.library` to rebuild the built-in index from data/processed/extracted_text.
"""
import csv
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import fitz
import numpy as np

from src.ingest import chunk_pages, read_pages
from src.retrieve import embed, rank_chunks, take_context

DATA = Path(__file__).resolve().parent.parent / "data"
CHUNKS = DATA / "index" / "chunks.json"
EMBEDDINGS = DATA / "index" / "embeddings.npz"
MAX_UPLOAD_MB = 20
MAX_UPLOAD_PAGES = 200
MAX_UPLOAD_CHUNKS = 2000  # the longest built-in paper has 269


class UploadError(Exception):
    """A problem with an uploaded file, worth showing to the user as it is."""


def built_in_papers():
    """Return {paper_id: title}."""
    with open(DATA / "raw" / "metadata" / "arxiv_transformer_papers.csv", encoding="utf-8", newline="") as f:
        return {row["paper_id"]: row["title"] for row in csv.DictReader(f)}


@lru_cache
def load_index():
    chunks = json.loads(CHUNKS.read_text(encoding="utf-8"))
    with np.load(EMBEDDINGS) as embeddings:
        return {paper_id: {"chunks": chunks[paper_id], "embeddings": embeddings[paper_id]} for paper_id in chunks}


def index_pages(pages):
    chunks = chunk_pages(pages)
    if not chunks:
        raise UploadError("No usable text was found. The PDF may be scanned or have very little text per page.")
    if len(chunks) > MAX_UPLOAD_CHUNKS:
        raise UploadError("The PDF has too much text for this app.")
    return {"chunks": chunks, "embeddings": embed([chunk["text"] for chunk in chunks])}


def index_upload(data):
    """Turn the bytes of a PDF into a searchable paper."""
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise UploadError(f"The file is larger than {MAX_UPLOAD_MB} MB.")
    try:
        with fitz.open(stream=data, filetype="pdf") as doc:
            if len(doc) > MAX_UPLOAD_PAGES:
                raise UploadError(f"The PDF has more than {MAX_UPLOAD_PAGES} pages.")
            pages = read_pages(doc)
    except (fitz.FileDataError, ValueError, RuntimeError) as error:
        raise UploadError("This file could not be read as a PDF. It may be damaged or password-protected.") from error
    return index_pages(pages)


def content_id(data):
    """Identify a file by its content, so two different files with one name never mix."""
    return hashlib.sha256(data).hexdigest()


def find_context(paper, question):
    """Return the chunks to send to the language model."""
    return take_context(rank_chunks(question, paper["chunks"], paper["embeddings"]))


def find_overview(paper, question):
    """Like find_context, but starting with the abstract and introduction.

    Broad questions ("What method does the paper propose?") resemble no single passage, so search alone
    often misses the page that answers them.
    """
    opening = paper["chunks"][:2]
    ranked = rank_chunks(question, paper["chunks"], paper["embeddings"])
    return take_context(opening + [chunk for chunk in ranked if chunk not in opening])


def build():
    papers = {}
    for path in sorted((DATA / "processed" / "extracted_text").glob("*.json")):
        source = json.loads(path.read_text(encoding="utf-8"))
        papers[source["paper_id"]] = index_pages(source["pages"])
        print(source["paper_id"], len(papers[source["paper_id"]]["chunks"]), "chunks", flush=True)
    CHUNKS.parent.mkdir(parents=True, exist_ok=True)
    CHUNKS.write_text(json.dumps({i: p["chunks"] for i, p in papers.items()}, ensure_ascii=False), encoding="utf-8")
    np.savez_compressed(EMBEDDINGS, **{i: p["embeddings"] for i, p in papers.items()})


if __name__ == "__main__":
    build()
