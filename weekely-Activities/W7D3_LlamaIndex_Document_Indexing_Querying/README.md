# W7D3 — LlamaIndex Document Indexing & Querying

## Objective
Load a folder of text files, build a LlamaIndex `VectorStoreIndex` using Ollama embeddings, query it with ten questions, then repeat using ChromaDB as the vector store and compare latency.

## Project structure
- `main.py` — document loading, model setup, in-memory index, ChromaDB index, query engine, timing and CSV export.
- `documents/` — five sample text documents.
- `outputs/` — generated query comparison and latency summary.
- `evidence/` — save genuine execution screenshots here.
- `SELF_REVIEW.md` — completion checklist.

## Requirements
- Python 3.11 or 3.12
- Ollama installed and running locally
- Models: `nomic-embed-text` and `llama3.2:3b`

## Setup (WSL/Linux)
```bash
ollama serve
```
In another terminal:
```bash
ollama pull nomic-embed-text
ollama pull llama3.2:3b

python3.12 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python main.py
```
If Ollama is already running as a background service, do not start a second `ollama serve` process.

## What the program does
1. Loads all `.txt` files from `documents/` using `SimpleDirectoryReader`.
2. Configures Ollama embeddings (`nomic-embed-text`) and the local LLM (`llama3.2:3b`).
3. Creates an in-memory `VectorStoreIndex`.
4. Creates a persistent ChromaDB collection and a Chroma-backed `VectorStoreIndex`.
5. Runs the same ten questions through both query engines.
6. Records answer text, source filenames and elapsed query time.
7. Writes `outputs/query_comparison.csv` and `outputs/latency_summary.txt`.

## Latency comparison
The program measures wall-clock time for each query call, including retrieval and LLM response generation. Compare the average values in `latency_summary.txt`. First-run model warm-up, hardware load, and local model generation can affect results. The two index builds happen before query timing.

## Answer verification
Open the CSV and check each answer against the cited source text in `documents/`. Fill the `manual_verification` column with notes such as `Supported`, `Partially supported`, or `Unsupported`. Do not claim that all answers are correct without checking them.

## W7D3 self-review
- [ ] Five text documents loaded.
- [ ] In-memory `VectorStoreIndex` built with Ollama embeddings.
- [ ] QueryEngine ran all ten questions.
- [ ] Answers and source filenames checked against original documents.
- [ ] ChromaDB-backed index built.
- [ ] Same ten questions re-run against ChromaDB.
- [ ] Per-query and average latency compared.
- [ ] Genuine screenshots saved in `evidence/`.
- [ ] Two CIA Full Stack Mentor Mode interactions completed and logged.

## Scope boundary
This day covers LlamaIndex document loading, vector indexing, query engines, Ollama embeddings, ChromaDB vector storage and latency comparison. No agents, multi-agent workflows, or unrelated advanced RAG features.
