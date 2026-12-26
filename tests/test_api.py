import fitz
import numpy as np
import pytest
from fastapi.testclient import TestClient

from src import api, library
from src.answer import AnswerError


@pytest.fixture
def client(monkeypatch):
    api.documents.clear()
    monkeypatch.setattr(library, "embed", lambda texts: np.ones((len(texts), 2)))
    monkeypatch.setattr(library, "find_context", lambda paper, question: paper["chunks"][:1])
    monkeypatch.setattr(api, "stream_answer", lambda question, chunks: iter(["Ten ", "(Page 1)."]))
    return TestClient(api.app)


def pdf(text):
    doc = fitz.open()
    doc.new_page().insert_textbox((50, 50, 550, 800), text)
    return doc.tobytes()


def upload(client, data):
    return client.post("/documents", files={"file": ("paper.pdf", data)})


def test_papers_are_listed_and_all_have_an_index(client):
    ids = {paper["document_id"] for paper in client.get("/papers").json()}
    assert len(ids) == 50
    assert ids == set(library.load_index())


def test_index_matches_its_embeddings():
    for paper in library.load_index().values():
        assert len(paper["chunks"]) == len(paper["embeddings"])


def test_upload_then_ask(client):
    response = upload(client, pdf("The model has ten layers. " * 20))
    assert response.status_code == 201
    result = client.post("/ask", json={**response.json(), "question": "How many layers?"}).json()
    assert result["answer"] == "Ten (Page 1)."
    assert result["pages"] == [1]


def test_same_name_different_content_stays_separate(client):
    first, second = (upload(client, pdf(f"Paper about {topic}. " * 30)).json() for topic in ("cats", "dogs"))
    assert first != second


@pytest.mark.parametrize("data, message", [(b"not a pdf", "could not be read"), (pdf(""), "scanned")])
def test_bad_uploads_are_explained(client, data, message):
    response = upload(client, data)
    assert response.status_code == 422 and message in response.json()["detail"]


@pytest.mark.parametrize("limit, message", [("MAX_UPLOAD_PAGES", "pages"), ("MAX_UPLOAD_CHUNKS", "too much text")])
def test_heavy_pdfs_are_refused_before_the_slow_work(client, monkeypatch, limit, message):
    def too_slow(texts):
        raise AssertionError("the PDF should be refused before this")

    monkeypatch.setattr(library, limit, 0)
    monkeypatch.setattr(library, "embed", too_slow)
    response = upload(client, pdf("The model has ten layers. " * 20))
    assert response.status_code == 422 and message in response.json()["detail"]


def test_large_upload_is_refused(client, monkeypatch):
    monkeypatch.setattr(library, "MAX_UPLOAD_MB", 0)
    assert "larger" in upload(client, pdf("text")).json()["detail"]


def test_old_uploads_are_forgotten(client, monkeypatch):
    monkeypatch.setattr(api, "MAX_DOCUMENTS", 1)
    first = upload(client, pdf("Paper about cats. " * 30)).json()
    upload(client, pdf("Paper about dogs. " * 30))
    assert client.post("/ask", json={**first, "question": "Q?"}).status_code == 404


@pytest.mark.parametrize("question", ["", "   ", "x" * 1001])
def test_bad_questions_are_refused(client, question):
    assert client.post("/ask", json={"document_id": "2201.00978v1", "question": question}).status_code == 422


def test_model_failure_is_reported(client, monkeypatch):
    def fail(question, chunks):
        raise AnswerError("Groq's free limit was reached.")

    monkeypatch.setattr(api, "stream_answer", fail)
    response = client.post("/ask", json={"document_id": "2201.00978v1", "question": "Q?"})
    assert response.status_code == 503 and "limit" in response.json()["detail"]
