# W8D3 — Haystack Pipeline + Railway API (Starter)

This starter gives you a Haystack 2.x pipeline that:
1. Converts PDF files with `PyPDFToDocument`.
2. Writes documents to an in-memory document store.
3. Retrieves with BM25.
4. Repeats retrieval with dense embeddings for comparison.
5. Sends retrieved passages to a small custom Ollama-backed Reader.
6. Exposes the pipeline through FastAPI for deployment.

**Important:** This is a starter overlay, not your existing AI Capstone Local Assistant. Copy/merge files carefully. Do not overwrite your current `app/`, `.env`, requirements, database, or other project files without inspecting them.

## 1. Add five PDFs

Place exactly five PDF documents in `data/pdfs/`. Use documents you are permitted to use. The pipeline checks that at least five PDFs exist.

## 2. Environment setup (WSL)

From this starter directory:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Make sure Ollama is running and the model is available:

```bash
ollama pull llama3.2:3b
ollama list
```

Default Ollama URL is `http://localhost:11434`. Override with `OLLAMA_BASE_URL` if needed.

## 3. Run the retrieval comparison

```bash
python run_evaluation.py
```

The script runs the same 10 questions through BM25 and dense retrieval and saves:
- `outputs/bm25_results.csv`
- `outputs/dense_results.csv`
- `outputs/comparison_summary.json`

It prints retrieved document snippets and manual relevance fields. **You must judge relevance yourself** in `data/relevance_judgements.csv` (1 = relevant, 0 = not relevant), then calculate precision@k using `python score_precision.py`.

The default relevance file is a template. Do not report invented precision scores.

## 4. Run the API locally

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Open `http://127.0.0.1:8000/docs`.

Example request:

```bash
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question":"What is the main topic of the documents?","retriever":"bm25","top_k":3}'
```

Health endpoint: `GET /health`.

## 5. Railway deployment outline

1. Push this project to your public GitHub repository.
2. In Railway, create a project and deploy from the GitHub repository.
3. Set the service root directory to this starter folder if it is nested in your repo.
4. Set `OLLAMA_BASE_URL` to an Ollama server reachable from Railway and `OLLAMA_MODEL` to a model installed there.
5. Set `PORT` is supplied by Railway; the included start command uses `$PORT`.
6. Deploy and check `/health`, then test `/query`.

**Important deployment limitation:** Your laptop's `localhost:11434` is not reachable from Railway. Railway cannot use the Ollama process running on your laptop. You need a securely reachable hosted Ollama endpoint or another compatible inference service. Do not expose an unauthenticated Ollama server publicly. This starter does not deploy your local Ollama model for you.

## 6. Deliverables and evidence

Capture:
- Successful PDF indexing (five PDFs).
- BM25 and dense retrieval outputs for the same 10 questions.
- Completed manual relevance judgements and precision@k results.
- Local API `/health` and `/docs`.
- Railway deployment URL and health response, only after you actually deploy.

## 7. Design notes / viva preparation

- **BM25** is lexical retrieval: it scores documents using query-term matching, term frequency, inverse document frequency, and document-length normalization.
- **Dense retrieval** embeds the query and documents into vectors and retrieves semantically similar passages.
- **Precision@k** = relevant retrieved items in the first k results divided by k.
- The same 10 questions and same k must be used for a fair comparison.
- The in-memory store is simple for a short practical. For production, use a persistent document store, authentication, request limits, logging, monitoring, and a secure hosted inference endpoint.
- The custom Reader is a lightweight Ollama chat call over retrieved context; it is not a trained extractive QA model.