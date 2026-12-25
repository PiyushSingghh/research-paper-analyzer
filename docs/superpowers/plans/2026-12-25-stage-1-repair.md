# Stage 1 Repair Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Remove the leaked key from the code, get answers working again, and make the repo and README honest.

**Architecture:** No redesign. Both pipelines read the model name from one new file, `src/config.py`. Retrieval is not touched, because Stage 2 measures it as the baseline.

**Tech Stack:** Python 3.12 locally (`py -3.12`), Streamlit, Groq, pytest.

**Spec:** `docs/superpowers/specs/2026-12-25-evaluation-first-rag-design.md`, Stage 1

## Global Constraints

- Default model: `openai/gpt-oss-20b`.
- Do not change retrieval, chunking, embeddings or prompts.
- Never print a key or the contents of `.env`.
- Work on branch `stage-1-repair`. Do not push or rewrite history without Piyush's explicit yes.
- PDFs stay on disk: `data/raw/pdfs` must hold 50 files at the end.

## Review Focus

- `GROQ_MODEL` set but empty: use the default (Task 1 test).
- Another Groq key committed by accident: a test fails (Task 1 test).
- Switching branches after untracking the PDFs: local copies survive (Task 2 and Finish steps).
- The new model returns an empty answer: caught by the live check (Task 3).
- Streamlit Cloud uses a Python version without wheels for the pinned packages: check its setting before deploying (Finish).

---

### Task 1: Remove the key and replace the retired model

**Files:**
- Delete: `src/rag/answer_single_paper.py` (nothing imports it)
- Create: `src/config.py`, `tests/test_config.py`, `tests/test_repo.py`, `pytest.ini`
- Modify: `src/rag/rag_pipeline.py:105`, `src/rag/upload_pipeline.py:212`

**Interfaces:**
- Produces: `src.config.GROQ_MODEL: str`

- [ ] **Step 1:** Run `git switch -c stage-1-repair`, then commit the spec and this plan: `docs: add design and stage 1 plan`.
- [ ] **Step 2:** Create `pytest.ini`. `testpaths` matters: the old `src/rag/test_*.py` files are scripts that run on import.

```ini
[pytest]
testpaths = tests
pythonpath = .
```

- [ ] **Step 3: Write the failing tests**

```python
# tests/test_config.py
import importlib

import pytest

import src.config as config


@pytest.fixture(autouse=True)
def restore_config():
    yield
    importlib.reload(config)


@pytest.mark.parametrize("value, expected", [
    ("", "openai/gpt-oss-20b"),
    ("some/other-model", "some/other-model"),
])
def test_groq_model(monkeypatch, value, expected):
    monkeypatch.setenv("GROQ_MODEL", value)
    assert importlib.reload(config).GROQ_MODEL == expected
```

```python
# tests/test_repo.py
import subprocess


def tracked_files_matching(pattern, *paths):
    result = subprocess.run(
        ["git", "grep", "-lE", pattern, "--", *paths], capture_output=True, text=True
    )
    assert result.returncode in (0, 1), result.stderr
    return result.stdout.split()


def test_no_groq_key_in_tracked_files():
    assert tracked_files_matching("gsk_[A-Za-z0-9]{20,}") == []


def test_retired_model_is_gone():
    assert tracked_files_matching("llama-3.1-8b-instant", "src") == []
```

- [ ] **Step 4:** Run `py -3.12 -m pytest`. Expected: `No module named 'src.config'`. Then run `py -3.12 -m pytest tests/test_repo.py`. Expected: 2 failed.
- [ ] **Step 5:** Create `src/config.py`: call `load_dotenv()`, then set `GROQ_MODEL` from the environment, treating empty as unset.
- [ ] **Step 6:** In both pipelines, add `from src.config import GROQ_MODEL` and pass `model=GROQ_MODEL`. Delete `answer_single_paper.py`.
- [ ] **Step 7:** Run `py -3.12 -m pytest`. Expected: 4 passed.
- [ ] **Step 8:** Commit: `fix: remove leaked key and replace retired Groq model`.

### Task 2: Untrack PDFs, pin versions, correct the README

**Files:**
- Untrack: `data/raw/pdfs/*.pdf` (already in `.gitignore`)
- Create: `requirements-dev.txt`
- Modify: `requirements.txt`, `README.md`

- [ ] **Step 1:** Run `git rm -r --cached --quiet data/raw/pdfs`. Check: `git ls-files data/raw/pdfs` prints nothing, and the folder still holds 50 files. From here until Finish, do not switch to `main`.
- [ ] **Step 2:** Pin `requirements.txt` to the versions installed and working locally:

```text
streamlit==1.49.1
sentence-transformers==5.3.0
pymupdf==1.27.2.2
groq==0.37.1
pandas==2.2.2
numpy==1.26.4
tqdm==4.66.5
feedparser==6.0.12
requests==2.33.1
python-dotenv==1.2.2
```

`requirements-dev.txt` holds `-r requirements.txt` and `pytest==8.3.3`.

- [ ] **Step 3:** Correct the README:
  - Demo link: remove the extra `)`.
  - Built-in papers: "50 papers from an arXiv search for 'transformer', covering vision, NLP and other fields".
  - Question-aware search: say it applies to uploaded PDFs only. Remove "This increases the accuracy of the answer", which was never measured.
  - Caching: "An uploaded PDF is processed once per session. Answers are not cached yet."
  - Model: `openai/gpt-oss-20b` via Groq, in both places LLaMA is named.
  - Add **Known limits**: built-in mode searches only pages 1-2; about 80% of chunks exceed the embedding model's 256-token limit; accuracy has not been measured yet. Link to the design.
  - Add **Run locally**: Python 3.11 or 3.12, `pip install -r requirements.txt`, put `GROQ_API_KEY` in `.env`, optional `GROQ_MODEL`, `streamlit run src/app/interface.py`. Note that `python src/scraper/download_pdfs.py` downloads the PDFs.
- [ ] **Step 4:** Run `py -3.12 -m pytest` (4 passed) and `py -3.12 -m pip install --dry-run -r requirements.txt` (no conflicts, nothing new to install).
- [ ] **Step 5:** Commit: `chore: untrack PDFs, pin dependencies, correct README`.

### Task 3: Check the real app

**Files:** none, unless a check fails

- [ ] **Step 1:** Start the app with `py -3.12 -m streamlit run src/app/interface.py`.
- [ ] **Step 2:** Built-in mode: pick "Music Transformer" and ask the default question. Expected: a non-empty answer with source pages.
- [ ] **Step 3:** Upload mode: upload `data/raw/pdfs/1809.04281v3.pdf` and ask the same question. Expected: a non-empty answer with source pages.
- [ ] **Step 4:** Click each quick-action button and note whether the question box changes. If it does not, report it to Piyush; it is an existing bug outside this stage.
- [ ] **Step 5:** Stop the app. Report any Groq error word for word, without the key.

## Finish

Each of these needs Piyush's yes:

- [ ] **Merge locally without losing PDFs:** run `git fetch . stage-1-repair:main`, then `git switch main`. This moves `main` first, so the switch deletes nothing. Check that the folder still holds 50 PDFs.
  - Done before this step: `origin/main` had one extra commit (ef8d506), now merged into the branch. Without that, the push would be rejected.
  - Checking out a commit from before this stage and coming back deletes the PDFs. Keep a copy outside the repo, or run `download_pdfs.py` again.
- [ ] **Deploy:** Piyush checks that Streamlit Cloud uses Python 3.11 or 3.12 and that its `GROQ_API_KEY` secret is not the revoked key. Then push `main`, wake the demo and ask one question.
- [ ] **Optional:** rewrite history to shrink the repo. This is a separate decision and is not part of this plan.
