# W7D1 — Haystack Pipeline Architecture

## Scope
Build a Haystack PDF retrieval workflow and compare BM25 with dense retrieval on the same five PDFs and ten questions.

## Pipeline design
- PDF conversion: `PyPDFToDocument`
- Chunking: `DocumentSplitter`
- BM25 query: `InMemoryDocumentStore → InMemoryBM25Retriever → TransformersExtractiveReader`
- Dense query: `SentenceTransformersTextEmbedder → ChromaEmbeddingRetriever → TransformersExtractiveReader`
- Dense storage: persistent ChromaDB with cosine distance.

BM25 uses Haystack's `InMemoryDocumentStore`, the compatible store for its built-in BM25 retriever. Dense embeddings are stored in ChromaDB. Both methods use the same five PDFs, ten questions, and top_k=3.

## Setup (WSL/Linux)
Use Python 3.11 or 3.12:
```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python main.py
```
First run downloads the local Sentence Transformers embedding model and the small extractive Reader model. No paid API key is needed.

Retrieval-only smoke test (skips Reader model):
```bash
python main.py --skip-reader
```

## Evaluation
The program writes `outputs/retrieval_comparison.csv`, with two rows per question. Precision@3 is computed as relevant retrieved chunks from the expected PDF divided by three. This is a simple manual relevance proxy for this exercise, not a benchmark. Inspect filenames and answers; note false positives and missed expected sources.

## Self-review
- [ ] Five PDFs converted successfully.
- [ ] Ten questions run through BM25.
- [ ] Ten questions run through dense retrieval.
- [ ] Reader answers inspected (unless retrieval-only mode was used).
- [ ] Same questions and top_k=3 used for both.
- [ ] CSV manually reviewed; false positives/misses noted.
- [ ] Genuine execution screenshots saved in `evidence/`.
- [ ] Two CIA Full Stack Mentor Mode reviews completed and logged.

## W7D1 boundaries
This day covers pipeline fundamentals, BM25, dense retrieval, a Reader, and manual comparison only. No agents, chat memory, hybrid retrieval, or advanced RAG orchestration.
