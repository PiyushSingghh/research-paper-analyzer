import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))  # Streamlit runs this file on its own

import streamlit as st
from streamlit.components.v1 import html

from src.answer import AnswerError, cited_pages, stream_answer
from src.app.passage_map import map_html
from src.library import UploadError, built_in_papers, content_id, find_context, find_overview, index_upload, load_index

QUICK_QUESTIONS = {
    "Problem": "What problem does the paper address?",
    "Method": "What method does the paper propose?",
    "Results": "What are the main results of the paper?",
    "Summary": "Give a short summary of this paper.",
}

FIRST_PAPER = "2505.24717v1"  # long enough for a full map

st.set_page_config(page_title="Research Paper Analyzer", layout="wide")
st.html(Path(__file__).with_name("style.css"))
st.title("Research Paper Analyzer")
st.write("Ask a question and watch the app find the passages that answer it.")


@st.cache_resource(max_entries=10, show_spinner="Reading the PDF...")
def index_cached(data):
    return index_upload(data)


def choose_paper():
    """Return the paper's ID, its content and its arXiv link, or None while nothing is chosen."""
    if st.radio("Paper", ["Built-in papers", "Upload a PDF"], horizontal=True) == "Built-in papers":
        titles = built_in_papers()
        ids = list(titles)
        paper_id = st.selectbox("Choose a paper", ids, index=ids.index(FIRST_PAPER), format_func=lambda i: f"{titles[i]} ({i})")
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


def show_cited_pages(answer, chunks, link):
    pages = cited_pages(answer, chunks)
    if pages:
        names = [f"[Page {page}]({link}#page={page})" if link else f"Page {page}" for page in pages]
        with st.container(key="cited"):
            st.markdown("**Cited pages:** " + " ".join(names))


def show_passages(chunks):
    st.subheader("Text the answer was based on")
    for chunk in chunks:
        with st.expander(f"Page {chunk['page']}"):
            st.text(chunk["text"])


controls, picture = st.columns(2, gap="large")
with controls:
    chosen = choose_paper()
    st.session_state.setdefault("question", QUICK_QUESTIONS["Problem"])
    with st.container(key="quick"):
        for column, (label, text) in zip(st.columns(4), QUICK_QUESTIONS.items()):
            if column.button(label, width="stretch"):
                st.session_state["question"] = text
    question = st.text_area("Your question", key="question", max_chars=1000).strip()
    asked = st.button("Get answer", type="primary", disabled=chosen is None)

if chosen is None:
    st.stop()
paper_id, paper, link = chosen
answers = st.session_state.setdefault("answers", {})  # repeated questions cost nothing
saved = answers.get((paper_id, question))

with picture:
    # A placeholder redraws the map from the start, so use one only when the map has to change mid-run.
    map_area = st.empty() if asked and question and not saved else st.container()
    st.caption(
        "Each dot is a passage, from the start of the paper (blue) to the end (pink). "
        "Passages with similar meaning are close together. Point at a dot, or tap it, to read it."
    )


def show_map(state, found=()):
    already_seen = any(paper_id == seen for seen, _ in answers)
    with map_area:
        html(map_html(paper, state, found, intro=state == "idle" and not already_seen), height=460)


if not asked:
    show_map("idle")
    st.stop()
if not question:
    show_map("idle")
    controls.warning("Please enter a question.")
    st.stop()

if saved:
    answer, chunks = saved
    show_map("found", chunks)
else:
    show_map("searching")
    with controls, st.spinner("Comparing your question with every passage..."):
        find = find_overview if question in QUICK_QUESTIONS.values() else find_context
        chunks = find(paper, question)
    show_map("found", chunks)

with controls:
    with st.container(key="answer"):
        if saved:
            st.markdown(answer)
        else:
            try:
                answer = st.write_stream(stream_answer(question, chunks))
            except AnswerError as error:
                st.error(str(error))
                st.stop()
            answers[paper_id, question] = answer, chunks
    show_cited_pages(answer, chunks, link)
with picture, st.container(key="passages"):
    show_passages(chunks)
