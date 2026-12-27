# W7D2 — Haystack Retrieval: BM25 & Dense Retrieval

## Goal
Compare sparse BM25 retrieval and dense embedding retrieval using the same five PDFs, ten questions, chunking, and top_k=3.

## Components
- PDF conversion: `PyPDFToDocument`
- Chunking: `DocumentSplitter`
- BM25: `InMemoryDocumentStore` + `InMemoryBM25Retriever`
- Dense vector store: ChromaDB with cosine distance
- Dense retriever: `ChromaEmbeddingRetriever`
- Reader: `TransformersExtractiveReader` (optional smoke-test bypass)

## Install and run (WSL/Linux)
Use Python 3.11 or 3.12:
```bash
python3.12 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python main.py
```
The first run downloads the Sentence Transformers embedding model and the extractive Reader model. They run locally after download; no paid API key is needed.

To test retrieval before downloading the Reader:
```bash
python main.py --skip-reader
```

## Evaluation
The script runs the same ten questions against both retrievers and writes `outputs/retrieval_comparison.csv`. Precision@3 uses the expected source PDF as a simple relevance proxy:
`relevant retrieved chunks from expected PDF / 3`.

This is not a substitute for human relevance judgement. Inspect the printed excerpts and retrieved filenames, then fill in `manual_review_notes` in the CSV or record false positives and missed results in your weekly report. Compare the mean Precision@3 values, but explain limitations of the source-label proxy.

## Important design choice
Haystack's built-in `InMemoryBM25Retriever` is paired with `InMemoryDocumentStore`. Dense retrieval uses ChromaDB because it stores vectors and supports embedding similarity search. The two pipelines share the same source chunks and evaluation questions.

## W7D2 self-review
- [ ] Five PDFs converted and chunked.
- [ ] Ten questions run through BM25.
- [ ] Ten questions run through dense retrieval.
- [ ] Reader answers inspected (unless `--skip-reader` was used).
- [ ] Same documents, questions, chunking, and top_k used.
- [ ] Retrieved excerpts manually checked for relevance.
- [ ] Precision@3 comparison reviewed.
- [ ] False positives and misses recorded.
- [ ] Genuine execution screenshots saved in `evidence/`.
- [ ] Two CIA Full Stack Mentor Mode interactions completed and logged.

## Scope boundary
This day focuses on BM25 and dense retrieval comparison. No agents, conversational memory, hybrid retrieval, or unrelated advanced RAG features.
