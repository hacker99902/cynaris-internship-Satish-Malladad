
# W8D5 — Local AI Research Assistant (Starter)

A local-first research assistant prototype using:
- **Ollama** for local chat and embeddings
- **LangChain** for document loading, chunking, retrieval, and prompt orchestration
- **ChromaDB** for persistent vector storage
- **FastAPI** for a small local API

The task description mentions both a "2M" and "3M" stack. This starter follows
the concrete approved stack named in the lesson: Ollama, ChromaDB, and LangChain.
Haystack and LlamaIndex are not required in this prototype.

## What it does

1. Ingests `.txt`, `.md`, and `.pdf` research files from `data/research/`.
2. Splits documents into overlapping chunks and stores embeddings in ChromaDB.
3. Accepts a research question and retrieves relevant chunks.
4. Uses a local Ollama model to produce an answer grounded in retrieved sources.
5. Returns source names and excerpts so the answer can be checked.

**This is a starter overlay, not a replacement for your existing AI Capstone
Local Assistant.** Merge carefully. Do not overwrite your current `app/`,
`requirements.txt`, `.env`, database, or frontend without reviewing them.

## 1. Prerequisites

- Python 3.11 or 3.12 recommended.
- Ollama installed and running.
- Models available locally:

```bash
ollama pull llama3.2:3b
ollama pull nomic-embed-text
ollama list
```

## 2. Setup

From this starter folder:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

Check `.env` and adjust model names or Ollama URL if necessary. Never commit `.env`.

## 3. Add research material

Put your permitted `.txt`, `.md`, or `.pdf` files in `data/research/`.
A small sample Markdown file is included. Do not put confidential or personal
documents in the demo dataset.

## 4. Ingest documents

```bash
python -m app.cli ingest
```

The persistent Chroma database is written to `chroma_db/` (ignored by Git).

## 5. Ask a research question

```bash
python -m app.cli ask "What are the main benefits and limitations of RAG?"
```

The answer includes source references such as `[1]` and a source list. Verify
important claims against the original documents; local LLM output can be wrong.

## 6. Start the API

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

- Health: `GET http://127.0.0.1:8000/health`
- Ingest: `POST http://127.0.0.1:8000/ingest`
- Ask: `POST http://127.0.0.1:8000/ask`
- Swagger: `http://127.0.0.1:8000/docs`

Example:

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"What are the main benefits and limitations of RAG?","top_k":4}'
```

## 7. Run tests

The included tests mock the retrieval layer and do not require Ollama:

```bash
pip install pytest
pytest -q
```

## 8. Design and safety notes

- Retrieval is limited to documents placed in the configured research folder.
- The prompt instructs the model to use retrieved context and admit when evidence
  is insufficient; this does not guarantee factual correctness.
- Source excerpts are returned to support verification.
- The starter does not browse the public web.
- Do not expose Ollama or this API publicly without authentication, rate limits,
  and a secure network design.
- The first ingestion downloads the embedding model if it is not already cached.

## 9. Week 8 deliverables

Capture:
- Ingestion output showing document and chunk counts.
- One or more questions with generated answer and source references.
- Test output from `pytest -q`.
- CIA Full Stack Mentor Mode review interaction notes (at least two).
- Completed `SELF_REVIEW.md`.

Suggested two commits (adapt paths to the files you actually stage):

```bash
git add app tests data/research/sample_rag_overview.md requirements.txt .env.example
git commit -m "feat: build local AI research assistant with RAG"

git add README-W8D5.md SELF_REVIEW.md docs
git commit -m "docs: add W8D5 research assistant evidence and review"
```

Never use `git add .`; inspect `git status` and `git diff --cached --stat` first.
