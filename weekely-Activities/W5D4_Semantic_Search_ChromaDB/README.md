# W5D4 — Semantic Search with ChromaDB

## Objective
Build semantic search with ChromaDB and Ollama. The project:
1. Adds 20 sample documents with embeddings.
2. Performs cosine similarity search.
3. Filters results using metadata.
4. Reads a PDF, splits it into chunks, stores embeddings, retrieves the top 3 chunks, and sends the context to Llama 3.2.

## Requirements
- Python 3.10–3.12 recommended
- Ollama installed and running
- `llama3.2:3b`
- `nomic-embed-text`

## Setup (WSL / Linux)
```bash
cd W5D4_Semantic_Search_ChromaDB
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

ollama pull nomic-embed-text
ollama pull llama3.2:3b
```

Place a text-based PDF inside the `documents/` folder, then run:
```bash
python main.py
```

The script first demonstrates search over 20 sample documents, including a metadata filter. It then asks you to select a PDF and starts an interactive Q&A session.

Type `exit` to stop the Q&A.

## Important
- ChromaDB uses cosine distance through `collection_metadata={"hnsw:space": "cosine"}`.
- The script recreates its two collections on each run to prevent duplicate or stale documents.
- ChromaDB persistence is automatic.
- Scanned PDFs may need OCR before their text can be extracted.

## Suggested evidence
Save real screenshots from your own run in `evidence/`:
- 20 documents added
- similarity search results
- metadata-filtered results
- PDF chunk count and successful storage
- questions, Llama answers, and source page references

## Git
Use your assigned Week 5 branch. Example commit messages:
```bash
git add main.py requirements.txt README.md documents/
git commit -m "feat: add ChromaDB semantic search"
git add evidence/
git commit -m "docs: add W5D4 execution evidence"
git push -u origin feat/aiml-W5-Satish
```
Only add screenshots that you actually captured. Do not commit your virtual environment, Chroma database, or secret files.
