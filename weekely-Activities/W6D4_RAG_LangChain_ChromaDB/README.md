# W6D4 — RAG Pipeline: LangChain + ChromaDB

## Objective
Build a simple retrieval-augmented generation (RAG) pipeline with ChromaDB and Ollama.

## Practical tasks
1. Create a ChromaDB collection and add 20 sample documents with embeddings.
2. Run cosine similarity search and metadata filtering.
3. Read a PDF, split it into chunks, embed the chunks, retrieve the top 3 relevant chunks, and pass them to Llama 3.2 to answer questions.

## Requirements
- Python 3.10–3.12 recommended
- Ollama installed and running
- `llama3.2:3b`
- `nomic-embed-text`

## Setup (WSL / Linux)
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
ollama pull nomic-embed-text
ollama pull llama3.2:3b
```

Place a text-based PDF inside `documents/`, then run:
```bash
python main.py
```

The program first demonstrates semantic search and metadata filtering over 20 sample documents. It then asks you to select a PDF and starts an interactive RAG question-answering session.

## RAG flow
```text
PDF -> Text extraction -> Chunking -> Embeddings -> ChromaDB
                                                |
Question -> Query embedding -> Top-3 retrieval -+
                                                |
Retrieved context + Question -> Llama 3.2 -> Answer + source pages
```

## Notes
- Cosine distance is configured with `collection_metadata={"hnsw:space": "cosine"}`.
- ChromaDB persistence is automatic.
- Collections are recreated on each run to avoid duplicate or stale records.
- Scanned/image-only PDFs may require OCR before text extraction.

## Evidence
Save genuine screenshots from your own run in `evidence/`:
1. 20 documents added to ChromaDB.
2. Similarity search results.
3. Metadata-filtered results.
4. PDF chunk count and embedding storage.
5. Questions, Llama answers, and source page references.

## Suggested Git commits
```bash
git add main.py requirements.txt
git commit -m "feat: implement LangChain ChromaDB RAG pipeline"

git add README.md .gitignore documents/ evidence/
git commit -m "docs: add W6D4 RAG setup and execution evidence"
```
