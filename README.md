# Research Paper Analyzer

Live Demo: [Try the app here](https://piyushsingghh-research-paper-analyzer-srcappinterface-2n1fyy.streamlit.app/)

An AI-powered research paper analysis tool, which allows users to upload any research paper in PDF format or choose from attached set of arXiv research papers, and ask natural language questions about them.

# What Problem Does This Solve?

Reading research papers can be boring, especially when you want to find answers to a specific questions in the paper.

**What can I do with the Research Paper Analyzer?**

1- Upload a research paper in PDF format.
2- Ask questions about the research paper in English.
3- Receive answers to those questions in English, along with page numbers from the research paper.

No need to scroll through a 15-page research paper to find one specific answer.

---

# Key Features

1- **Two modes:**
  - Pick from 50 papers from an arXiv search for "transformer", covering vision, NLP and other fields.
  - Upload your research paper in PDF format.

2- **Answer questions about the research paper:**
  - Answers are based on the content of the research paper.
  - Answers are supported by page numbers from the research paper.
  - Retrieved chunks of the research paper are displayed.

3- **Quick action buttons:**
  - Problem: What problem is the research paper solving?
  - Method: What method does the research paper propose?
  - Results: What are the results?
  - Summary: Give a short summary.

4- **Question-aware search (uploaded PDFs only):**
  - Problem/Summary: search abstract, introduction, etc.
  - Method: search early, mid, etc.
  - Results: search experiment, etc.

5- **Session cache:**
  - An uploaded PDF is processed once per session. Answers are not cached yet.

---

##  How It Works

This project uses a **RAG (Retrieval-Augmented Generation) pipeline**


### Step-by-step:

1. **Text Extraction:** PyMuPDF extracts text page-by-page from PDFs
2. **Chunking:** Long text is split into ~200-word chunks with 50-word overlap
3. **Cleaning:** Noisy chunks (figure captions, references, symbols) are filtered out
4. **Embeddings:** Each chunk is converted to a 384-dim vector using SentenceTransformers
5. **Retrieval:** User query is embedded and compared with chunk embeddings using cosine similarity
6. **Answer Generation:** Top relevant chunks are sent to an LLM (`openai/gpt-oss-20b` via Groq) with a carefully designed prompt
7. **Citation:** Source page numbers and evidence chunks are displayed alongside the answer

---

##  Tech Stack

 UI  - Streamlit 
 PDF Parsing  - PyMuPDF (fitz) 
 Embeddings  - SentenceTransformers (all-MiniLM-L6-v2) 
 Similarity Search  - NumPy cosine similarity 
 LLM  - openai/gpt-oss-20b via Groq API 
 Data Collection - arXiv API 
 Language - Python 

---

## Known Limits

- Built-in mode searches only pages 1-2 of each paper.
- About 80% of chunks are longer than the embedding model's 256-token limit, so their endings are ignored in search.
- Accuracy has not been measured yet.

The plan to measure and fix these is in the [design document](docs/superpowers/specs/2026-12-25-evaluation-first-rag-design.md).

---

## Run Locally

Needs Python 3.11 or 3.12 and a [Groq API key](https://console.groq.com/keys).

1. Create and activate a virtual environment: `python -m venv .venv`, then `.venv\Scripts\activate` on Windows or `source .venv/bin/activate` on macOS and Linux.
2. `pip install -r requirements.txt`
3. Create a `.env` file containing `GROQ_API_KEY=your_key`. Set `GROQ_MODEL` as well to use a different Groq model.
4. `streamlit run src/app/interface.py`

The paper PDFs are not stored in this repo. The app does not need them; `python src/scraper/download_pdfs.py` downloads them from arXiv.

---

## Project Structure

research-paper-analyzer/
│
├── data/
│ ├── raw/
│ │ ├── metadata/ # arXiv paper metadata CSV
│ │ └── pdfs/ # downloaded paper PDFs
│ ├── processed/
│ │ ├── extracted_text/ # page-wise extracted text
│ │ ├── chunks/ # chunked text
│ │ └── cleaned_chunks/ # cleaned chunks
│ └── vector_store/ # embeddings and metadata
│
├── src/
│ ├── app/
│ │ └── interface.py # Streamlit UI
│ ├── parser/
│ │ ├── extract_all_pdfs.py
│ │ ├── chunk_papers.py
│ │ └── clean_chunks.py
│ ├── rag/
│ │ ├── rag_pipeline.py # built-in paper retrieval + answer
│ │ ├── upload_pipeline.py # uploaded PDF processing
│ │ └── create_embeddings.py
│ └── scraper/
│ ├── save_arxiv_metadata.py
│ └── download_pdfs.py
│
├── .gitignore
├── requirements.txt
└── README.md
