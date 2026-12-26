# Evaluation-first RAG: design

Status: approved by Piyush on 2026-12-25

## Why

Piyush is applying for ML/AI engineer roles and this is their only RAG project. It should give recruiters a working demo and give engineers measured evidence. Piyush must be able to explain every part.

## Goals

- Answer questions about one paper at a time, built-in or uploaded, with page citations.
- Show in the README how much each retrieval change helped, including changes that did not help.
- Leave the project presentable after every stage.

## Non-goals

React, user accounts, chat history, agents, LangChain, a vector database, and questions across several papers.

## What would make this a failure

- Numbers that cannot be reproduced, or that were tuned on the test questions.
- Code Piyush cannot explain.
- README claims the code does not support.

## Approaches considered

| Approach | Trade-off |
|---|---|
| **A. Evaluation-first (Piyush's choice)** | Best evidence of ML skill; needs hand-checked questions |
| B. Product-first | Best-looking demo, but mostly web development |
| C. Rebuild on LangChain and a vector database | More keywords, but hides the hand-built parts and is unnecessary for about 3,500 chunks |

## Stage 1: Repair

- Delete `answer_single_paper.py`, which holds the leaked key. Piyush revokes the key in the Groq console.
- Read the Groq model name from config. Default: `openai/gpt-oss-20b`, Groq's recommended replacement.
- Stop tracking PDFs in git. The files stay on disk, and `download_pdfs.py` can fetch them again.
- Correct the README and pin dependency versions.
- Rewriting git history to shrink the repo is a separate decision for Piyush, because it needs a force-push.

## Stage 2: Measure

**Question set:** 50 questions in `eval/questions.jsonl`: 40 answerable and 10 that the paper does not answer. They cover problem, method, results, datasets and values in tables.

- Each answerable question stores the paper ID, reference answer, page and a short quote as evidence, copied exactly from the extracted text.
- Claude drafts candidates worded differently from the paper. Piyush reviews and approves every one. (Changed 2026-12-26: Piyush asked Claude to draft all 50 instead of writing 15. The README must say so.)
- Split by paper: 15 development questions for tuning (12 answerable) and 35 test questions for reporting (28 answerable). No paper appears in both.

**Retrieval scores**

- A chunk is a hit if it contains at least 80% of the evidence quote as one continuous run of words, after normalising spaces and case. Using quotes keeps the labels valid when chunking changes.
- Headline: evidence found within the first 1,000 retrieved tokens. This is fair when chunk sizes differ.
- Also reported: Hit@5 and MRR (how high the first correct chunk ranks).

**Answer scores**

- Correctness against the reference answer, judged by a larger model (`openai/gpt-oss-120b`). Piyush hand-labels 20 answers and we report how often the judge agrees.
- Share of cited pages that contain the evidence.
- Refusal rate on unanswerable questions, and wrong refusals on answerable ones.

**Honesty rules**

- The baseline is today's built-in mode (pages 1-2, same chunks and embeddings) with only the retired LLM replaced. The README says so. Retrieval scoring uses its full ranking; answer scoring uses the 3 chunks the app sends today.
- Results are shown as counts as well as percentages. With 28 answerable test questions, one question moves the score by about 3.6 points, so small differences are not called improvements.

## Stage 3: Improve search

One change at a time, chosen on development questions, then all versions scored on the test questions:

1. Search the whole paper instead of guessed page ranges.
2. Chunk by section, sized to fit the embedding model's token limit. Chunks remember their pages. If no headings are found, split by paragraphs. Keep table and figure text; drop the reference list.
3. Compare MiniLM with `BAAI/bge-small-en-v1.5`.
4. Hybrid search: add BM25 keyword search and merge the two rankings with reciprocal rank fusion.
5. Rerank the top 20 with `cross-encoder/ms-marco-MiniLM-L6-v2`.

A change that does not help is reported but left out of the app. Response time is recorded for each version.

## Stage 4: Engineer

- One pipeline for built-in and uploaded papers, replacing the two copies. Unused scripts are deleted.
- Modules: `ingest` (PDF to chunks), `retrieve`, `answer`, `evaluate`. The Streamlit app and FastAPI both call them.
- FastAPI: `GET /papers`, `POST /documents`, `POST /ask`. Uploads are held in memory and lost on restart; there is no database.
- Streamlit Cloud hosts the demo and calls the modules directly, so it does not depend on a second server. Docker runs the API.
- Models load on first use, not on import. Metadata is stored as JSON, not pickle.
- Uploads are identified by content hash, which fixes the same-filename bug. Repeated questions are cached.
- Clear messages for scanned PDFs without text, oversized files, a missing API key, and Groq timeouts or rate limits.
- pytest covers chunking, scoring, rank fusion and the API, with a fake LLM. GitHub Actions runs it without network access or keys.

## Stage 5: Present

- README: demo GIF, architecture diagram, results table, known limits, and what did not work.
- Citations for built-in papers link to the arXiv PDF at the cited page.
- Streaming answers and a tidier Streamlit layout.

**Optional, with its own design:** fine-tune the embedding model on question-passage pairs from papers outside the test set.

## Constraints

- Free services only: Groq's free plan and Streamlit Cloud.
- Models must run on a CPU. If the reranker does not fit on Streamlit Cloud, the demo runs without it and the README says so.

## Done when

- One command reproduces the retrieval table, and another reproduces the answer scores.
- Tests pass in CI, the demo answers questions in both modes, and no secrets are in the current code.
- Piyush can explain each module and each row of the results table.
