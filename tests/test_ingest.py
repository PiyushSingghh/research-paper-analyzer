import fitz

from src.ingest import chunk_pages, read_pages


def test_chunks_overlap_and_remember_their_page():
    text = " ".join(f"word{n}" for n in range(300))
    first, second = chunk_pages([{"page_num": 7, "text": text}])
    assert first["text"].split()[-50:] == second["text"].split()[:50]
    assert first["page"] == second["page"] == 7


def test_noise_is_dropped():
    pages = ["", "too short", "References " + "smith " * 60, "1 2 3 4 5 " * 20]
    assert chunk_pages([{"page_num": n, "text": text} for n, text in enumerate(pages, start=1)]) == []


def test_read_pages():
    doc = fitz.open()
    doc.new_page().insert_text((72, 72), "Hello paper")
    [page] = read_pages(doc)
    assert (page["page_num"], page["text"].strip()) == (1, "Hello paper")
