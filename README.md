# Research Paper Analyzer

[![Tests](https://github.com/PiyushSingghh/research-paper-analyzer/actions/workflows/tests.yml/badge.svg)](https://github.com/PiyushSingghh/research-paper-analyzer/actions/workflows/tests.yml)

Ask a question about a research paper and get a short answer with the page it came from. Choose one of 50 built-in arXiv papers or upload your own PDF.

**[Try the live demo](https://piyushsingghh-research-paper-analyzer-srcappinterface-2n1fyy.streamlit.app/)**

This is a retrieval-augmented generation (RAG) project built without LangChain or a vector database, so every step is visible in the code. The search was improved by measuring it: on 28 unseen test questions, **the right passage reaches the language model for 71% of questions, up from 43%**, and **82% of answers were judged correct, up from 46%**.

![The app answering a question, with the passages it used lit up on a map of the paper](Screenshots/new-interface.jpg)

The map shows the search at work. Each dot is one passage, placed by its embedding (reduced to two dimensions with PCA) and joined to the two passages closest in meaning. The passages sent to the language model light up.

## How it works

```mermaid
flowchart LR
    PDF[PDF] --> Ingest["ingest.py<br/>200-word chunks<br/>with page numbers"]
    Ingest --> Embed["MiniLM<br/>embeddings"]
    Q[Question] --> Search["retrieve.py<br/>20 closest chunks"]
    Embed --> Search
    Search --> Rerank["Cross-encoder<br/>reranks them"]
    Rerank --> Budget["Best chunks,<br/>up to 1,000 tokens"]
    Budget --> LLM["answer.py<br/>gpt-oss-20b on Groq"]
    LLM --> A["Answer with<br/>page numbers"]
```

1. **Ingest:** PyMuPDF reads the text. Each page is split into chunks of 200 words that overlap by 50, so a sentence cut at one edge is whole in the next chunk.
2. **Search:** the question and chunks are turned into vectors, and the 20 chunks closest in meaning are kept.
3. **Rerank:** a slower, more accurate model reads the question together with each of those 20 chunks and puts them in order.
4. **Answer:** the best chunks go to the language model, which must answer only from them, name the page, or say it could not find the answer.

The Streamlit app and the FastAPI service use the same code. The app's four quick-question buttons also always include the paper's first two chunks, because broad questions such as "What method does the paper propose?" rarely lead the search to the abstract. The scores below are for typed questions, which do not use this.

## Evaluation

### Search

The score is the share of questions whose evidence is within the first 1,000 retrieved tokens, which is about what the language model is shown.

| Version | Development (12) | **Test (28)** | Test MRR | Search time |
|---|---|---|---|---|
| Original app: pages 1-2 only | 2 (17%) | 12 (43%) | 0.31 | 8 ms |
| Whole paper | 6 (50%) | 15 (54%) | 0.38 | 8 ms |
| + section-based chunks | 7 (58%) | 16 (57%) | 0.43 | 8 ms |
| + `bge-small-en-v1.5` embeddings | 7 (58%) | 12 (43%) | 0.44 | 14 ms |
| + hybrid search with BM25 | 7 (58%) | 16 (57%) | 0.59 | 12 ms |
| **+ reranking (used in the app)** | **11 (92%)** | **20 (71%)** | **0.63** | 746 ms |

Each "+" row adds one change to "Whole paper". MRR is higher when the first correct chunk is nearer the top. Times are medians on a laptop CPU.

**Why the original failed:** every question whose evidence was never found had its answer on page 3 or later, and the app only searched pages 1 and 2.

**What did not clearly help:** section-based chunks, bge embeddings and hybrid search each gained only one development question. The rule, [written before the results](docs/superpowers/plans/2026-12-26-stages-3-to-5.md), was to keep a change only if it gained at least two. Reranking costs about 0.7 seconds per question and was worth it.

### Answers

A second, larger model (`gpt-oss-120b`) judged each answer against the reference answer. These are the test questions: 28 with an answer in the paper and 7 without.

| | Original app | **Final app** |
|---|---|---|
| Correct answers | 13 of 28 (46%) | **23 of 28 (82%)** |
| Said "not found" when the answer was in the paper | 11 of 28 | 3 of 28 |
| Said "not found" when it was not in the paper | 7 of 7 | 7 of 7 |

In the final app, 21 of the 26 pages named in the answers contain the recorded evidence.

- **The judge has not been checked against human marks**, so treat these scores as estimates.
- More answers were judged correct (23) than had their recorded evidence retrieved (20). The same fact can appear elsewhere in a paper, and the judge may sometimes be generous.
- The final prompt did not improve accuracy. On the 12 development questions it got 11 right and the old prompt got 12. It was kept because it names the exact page: 12 pages were named instead of 1, and 10 of them contained the evidence.

### How it was measured

- 50 questions on 17 papers: 40 with an answer in the paper and 10 without. Claude drafted them and Piyush reviewed and approved them. Each answer has an exact quote and page as evidence.
- Papers are split between development questions, used for every decision, and test questions, used only for reporting. No paper is in both. The original app was scored on the test questions first, as the baseline. The new versions were scored on them once, after the design was final.
- With 28 test questions, one question is worth about 3.6 points, so small differences mean little.

Reproduce it:

```
python -m src.evaluate.retrieval --split test
python -m src.evaluate.answers --split test --name my-run
```

The first needs no API key. The original app's answers were scored with the code at commit `1f07df8`.

## Known limits

- Tables are the weakest area: evidence was found for 1 of 4 table questions. PDF text extraction loses table layout, and the noise filter drops chunks that begin with "Table" or are mostly numbers.
- About 80% of chunks are longer than the 256 tokens MiniLM can read, so their endings do not count in the first search step.
- An answer can be incomplete even when the right text was found. Asked for PyramidTNT's batch size, the app gave the object-detection values and missed the main one (1024), which was in the text it received. Check the cited pages.
- Scanned PDFs are not supported, because they contain images instead of text. Slides with very little text per page are refused too.
- Each question is about one paper.
- Groq's free plan allowed 100 requests a day for this model when tested, so the demo can run out.
- Uploads to the API are kept in memory and lost on restart.

## Run it

Needs Python 3.12 to 3.14 (tested on 3.12 and 3.14) and a free [Groq API key](https://console.groq.com/keys).

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On macOS and Linux, activate with `source .venv/bin/activate`. Create a file named `.env` containing `GROQ_API_KEY=your_key`, then start the app:

```
streamlit run src/app/interface.py
```

**API:** run `uvicorn src.api:app` and open http://localhost:8000/docs.

| Endpoint | Purpose |
|---|---|
| `GET /papers` | List the built-in papers |
| `POST /documents` | Upload a PDF and get its ID |
| `POST /ask` | Ask a question about a paper |

**API in Docker:** `docker build -t analyzer .`, then `docker run -p 8000:8000 --env-file .env analyzer`.

**Tests:** `pip install -r requirements-dev.txt`, then `pytest`. They need no network or API key, and run on every push.

## Project structure

```
src/
  ingest.py      PDF to chunks
  retrieve.py    search and reranking
  answer.py      prompt, language model and error messages
  library.py     built-in papers and uploads
  api.py         FastAPI service
  app/           Streamlit interface and the map of passages
  evaluate/      questions, scoring and the search ideas that were not used
  parser/, scraper/   scripts that collected the 50 papers
eval/            questions and results
data/            paper text and the search index
tests/
```

To rebuild the search index, run `python -m src.library`.
