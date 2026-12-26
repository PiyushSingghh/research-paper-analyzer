import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))  # Streamlit runs this file on its own

import streamlit as st

from src.answer import AnswerError, cited_pages, stream_answer
from src.library import UploadError, built_in_papers, content_id, find_context, index_upload, load_index

QUICK_QUESTIONS = {
    "Problem": "What problem does the paper address?",
    "Method": "What method does the paper propose?",
    "Results": "What are the main results of the paper?",
    "Summary": "Give a short summary of this paper.",
}

st.set_page_config(page_title="Research Paper Analyzer", layout="wide")
st.title("Research Paper Analyzer")
st.write("Ask a question about a research paper and get an answer with page numbers.")


@st.cache_resource(max_entries=10, show_spinner="Reading the PDF...")
def index_cached(data):
    return index_upload(data)


def choose_paper():
    """Return the paper's ID, its content and its arXiv link, or None while nothing is chosen."""
    if st.radio("Paper", ["Built-in papers", "Upload a PDF"], horizontal=True) == "Built-in papers":
        titles = built_in_papers()
        paper_id = st.selectbox("Choose a paper", list(titles), format_func=lambda i: f"{titles[i]} ({i})")
        return paper_id, load_index()[paper_id], f"https://arxiv.org/pdf/{paper_id}"

    file = st.file_uploader("Upload a PDF", type=["pdf"])
    if file is None:
        st.info("Upload a PDF to ask about it.")
        return None
    data = file.getvalue()
    try:
        return content_id(data), index_cached(data), None
    except UploadError as error:
        st.error(str(error))
        return None


def show_sources(answer, chunks, link):
    pages = cited_pages(answer, chunks)
    if pages:
        names = [f"[Page {page}]({link}#page={page})" if link else f"Page {page}" for page in pages]
        st.markdown("**Cited pages:** " + ", ".join(names))
    st.subheader("Text the answer was based on")
    for chunk in chunks:
        with st.expander(f"Page {chunk['page']}"):
            st.text(chunk["text"])


chosen = choose_paper()

st.session_state.setdefault("question", QUICK_QUESTIONS["Problem"])
for column, (label, text) in zip(st.columns(4), QUICK_QUESTIONS.items()):
    if column.button(label, width="stretch"):
        st.session_state["question"] = text
question = st.text_area("Your question", key="question", max_chars=1000).strip()

if st.button("Get answer", type="primary", disabled=chosen is None):
    if not question:
        st.warning("Please enter a question.")
        st.stop()
    paper_id, paper, link = chosen
    answers = st.session_state.setdefault("answers", {})  # repeated questions cost nothing
    st.subheader("Answer")
    if (paper_id, question) in answers:
        answer, chunks = answers[paper_id, question]
        st.markdown(answer)
    else:
        with st.spinner("Searching the paper..."):
            chunks = find_context(paper, question)
        try:
            answer = st.write_stream(stream_answer(question, chunks))
        except AnswerError as error:
            st.error(str(error))
            st.stop()
        answers[paper_id, question] = answer, chunks
    show_sources(answer, chunks, link)
