
# W8D2 — RAG Evaluation with Ragas (Starter)

This is a **starter overlay** for the Cynaris W8D2 task. It demonstrates a local
LangChain + ChromaDB RAG pipeline, generates answers for 10 fixed questions,
evaluates them with Ragas, and lets you compare two retrieval settings.

## Important before merging
This ZIP is a self-contained learning starter. It does **not** contain your
existing AI Capstone Local Assistant source code. Copy these files into your
existing project carefully. Do not overwrite your existing `app/`, `requirements.txt`,
`.env`, database, or other working files without checking them first.

## Stack
- Ollama: `llama3.2:3b` for answer generation and Ragas judging
- Ollama: `nomic-embed-text` for embeddings
- LangChain + ChromaDB for retrieval
- Ragas 0.2.15 for the four requested metrics

## 1. Environment

Run from your existing AI Capstone project root in WSL:

```bash
python -m venv .venv-w8d2
source .venv-w8d2/bin/activate
python -m pip install --upgrade pip
pip install -r W8D2_Ragas_Evaluation_Starter/requirements-w8d2.txt
```

If you copy the starter folder contents into the project root, adjust the
requirements path accordingly.

Make sure Ollama is running, then pull the models:

```bash
ollama pull llama3.2:3b
ollama pull nomic-embed-text
ollama list
```

## 2. Run the baseline

From the folder containing `ragas_pipeline.py`:

```bash
python ragas_pipeline.py --top-k 2 --run-name baseline
```

This builds/uses a Chroma collection, retrieves context for the same 10 questions,
generates answers, runs Ragas, and writes:
- `outputs/baseline_results.csv`
- `outputs/baseline_results.json`

## 3. Optimise and re-evaluate

Try a different retrieval `top-k` value:

```bash
python ragas_pipeline.py --top-k 4 --run-name optimised
```

Compare the four metric values in the two JSON/CSV outputs. Use the actual
results from your machine; do not copy example scores or claim improvement if
the metric did not improve. If the weakest metric is not retrieval-related,
inspect the generated answer and retrieved contexts before changing chunk size
or `top-k`.

## 4. Evidence to capture
1. Terminal showing successful baseline evaluation.
2. Terminal showing successful optimised evaluation.
3. `outputs/baseline_results.csv` and `outputs/optimised_results.csv`.
4. A short note describing the parameter changed and whether the weakest metric improved.

## 5. Viva quick notes
- **Faithfulness:** checks whether claims in the generated response are supported
  by the retrieved context. Higher faithfulness means fewer unsupported claims.
- **Answer relevancy:** checks whether the response addresses the user's question.
- **Context precision:** checks how much of the retrieved context is relevant
  to answering the question; irrelevant retrieved chunks reduce precision.
- **Context recall:** checks whether the retrieved context contains the
  information needed to answer the reference answer.
- **Improve answer relevancy:** make the question clearer, improve retrieval,
  use a focused prompt, and avoid unrelated or overly broad answer generation.

## 6. Limitations
- The included knowledge base and Q&A set are small demonstration data. Replace
  or extend them with the approved project dataset when appropriate.
- Local LLM judging can be slow and scores can vary. Review sample rows and
  contexts; metrics are diagnostic, not absolute truth.
- The first run downloads Python packages and Ollama models if they are absent.
