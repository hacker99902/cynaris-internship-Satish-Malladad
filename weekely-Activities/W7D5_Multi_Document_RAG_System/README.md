# W7D5 — Multi-document RAG System

## Objective
Build a local multi-document RAG assistant using the approved AI/ML stack. The project uses LangChain + ChromaDB for document ingestion and retrieval, LangGraph for the retrieve → generate → verify workflow, Ollama for local embeddings and generation, CrewAI for an optional bounded answer review, and MLflow for experiment tracking. Ragas is included as an evaluation dependency for the next extension; this starter records traceable answers, contexts, sources and review notes for human evaluation.

## Architecture
1. Read `.txt` and `.md` source documents from `data/documents/`.
2. Split documents into overlapping chunks.
3. Embed chunks with Ollama `nomic-embed-text`.
4. Store vectors and source metadata in persistent ChromaDB.
5. LangGraph orchestrates retrieval, answer generation, and a grounding-check node.
6. Optional CrewAI reviewer provides an independent critique (`--crew-review`).
7. MLflow logs model/configuration parameters, question count, mean latency and result artifact.

## Setup
Recommended Python 3.11 or 3.12. Install Ollama and start it:
```bash
ollama serve
```
In another terminal:
```bash
ollama pull llama3.2:3b
ollama pull nomic-embed-text
```
Create environment and install:
```bash
python3.12 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

## Run
Index/rebuild ChromaDB and run the sample questions:
```bash
python run.py --index
```
Ask one question:
```bash
python run.py --question "What is RAG and how does it work?"
```
Include CrewAI answer review:
```bash
python run.py --question "What does ChromaDB store?" --crew-review
```
Skip MLflow tracking:
```bash
python run.py --no-mlflow
```

## Evaluation and Ragas
The application stores each question, generated answer, source filenames, grounding-check result and latency in `outputs/rag_results.json`. Inspect answers against original source files; an LLM grounding check is only a helper and is not proof of correctness.

Ragas is installed for RAG evaluation workflows. Before reporting Ragas scores, create a reviewed evaluation dataset containing user inputs, reference answers, retrieved contexts and generated responses. Do not invent reference answers or report fabricated metric scores. The current deliverable uses manual verification and stores the data needed to prepare a Ragas dataset.

## MLflow
Start the local UI in a separate terminal:
```bash
mlflow ui --backend-store-uri ./mlruns
```
Open http://127.0.0.1:5000. Each normal run logs configuration parameters, question count, mean latency and `rag_results.json` as an artifact.

## Sample documents
Five sample text documents are included so the system runs immediately. Add more `.txt` or `.md` files under `data/documents/`; rebuild with `--index` to include them.

## Self-review
- [ ] Five or more source documents indexed.
- [ ] ChromaDB persisted vectors with source metadata.
- [ ] LangGraph retrieve → generate → verify workflow executed.
- [ ] Answers checked against original source documents.
- [ ] CrewAI reviewer tested (optional task path).
- [ ] MLflow run and artifact inspected.
- [ ] Ragas evaluation dataset prepared from verified references before claiming scores.
- [ ] Genuine screenshots saved in `evidence/`.
- [ ] Two CIA Full Stack Mentor Mode reviews completed and logged.

## Scope and honesty notes
- Ragas is included as an evaluation dependency, but no metric score is claimed without a labelled evaluation dataset and actual evaluation run.
- CrewAI is used as an optional bounded reviewer, not as the primary answer generator.
- The local Ollama models are required; no paid cloud API is used.
