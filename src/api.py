"""HTTP API. Start it with `uvicorn src.api:app` and open /docs to try it."""
from collections import OrderedDict

from fastapi import FastAPI, HTTPException, UploadFile
from pydantic import BaseModel, Field

from src import library
from src.answer import AnswerError, cited_pages, stream_answer

MAX_DOCUMENTS = 20

app = FastAPI(title="Research Paper Analyzer")
# shortcut: uploads live in memory and are lost on restart, use a database if they must last
documents = OrderedDict()


class Question(BaseModel):
    document_id: str
    question: str = Field(min_length=1, max_length=1000, pattern=r"\S")


@app.get("/papers")
def papers():
    return [{"document_id": paper_id, "title": title} for paper_id, title in library.built_in_papers().items()]


@app.post("/documents", status_code=201)
def add_document(file: UploadFile):
    data = file.file.read(library.MAX_UPLOAD_MB * 1024 * 1024 + 1)  # one byte over is enough to refuse it
    document_id = library.content_id(data)
    if document_id not in documents:
        try:
            documents[document_id] = library.index_upload(data)
        except library.UploadError as error:
            raise HTTPException(422, str(error)) from error
        if len(documents) > MAX_DOCUMENTS:
            documents.popitem(last=False)
    return {"document_id": document_id}


@app.post("/ask")
def ask(body: Question):
    paper = documents.get(body.document_id) or library.load_index().get(body.document_id)
    if paper is None:
        raise HTTPException(404, "Unknown document. Upload it again or choose one from /papers.")
    chunks = library.find_context(paper, body.question)
    try:
        answer = "".join(stream_answer(body.question, chunks))
    except AnswerError as error:
        raise HTTPException(503, str(error)) from error
    return {"answer": answer, "pages": cited_pages(answer, chunks), "chunks": chunks}
