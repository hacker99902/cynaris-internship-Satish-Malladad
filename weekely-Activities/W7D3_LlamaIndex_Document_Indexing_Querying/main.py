"""
W7D3 — LlamaIndex document indexing and querying.

Runs the same 10 questions against:
1) an in-memory LlamaIndex VectorStoreIndex
2) a persistent ChromaDB-backed VectorStoreIndex

Both use Ollama embeddings and the same Ollama LLM. Results and latency
measurements are saved to outputs/query_comparison.csv.
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
from statistics import mean

import chromadb
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, Settings, StorageContext
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.vector_stores.chroma import ChromaVectorStore

ROOT = Path(__file__).resolve().parent
DOCUMENTS_DIR = ROOT / "documents"
OUTPUTS_DIR = ROOT / "outputs"
CHROMA_DIR = ROOT / "chroma_db"
COLLECTION_NAME = "w7d3_document_collection"

OLLAMA_BASE_URL = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"
LLM_MODEL = "llama3.2:3b"

# Keep the context and answer short to reduce Ollama RAM usage.
CONTEXT_SIZE = 2048
MAX_NEW_TOKENS = 128

QUESTIONS = [
    "What is LlamaIndex used for?",
    "What does a VectorStoreIndex store?",
    "Why are documents split into smaller nodes?",
    "Why must the same embedding model be used for documents and queries?",
    "What is the role of Ollama in this project?",
    "What information can ChromaDB store?",
    "How does a persistent Chroma collection help an application?",
]


def configure_models():
    Settings.embed_model = OllamaEmbedding(
        model_name=EMBED_MODEL,
        base_url=OLLAMA_BASE_URL,
        request_timeout=120.0,
    )
    Settings.llm = Ollama(
        model=LLM_MODEL,
        base_url=OLLAMA_BASE_URL,
        request_timeout=180.0,
        temperature=0.1,
        context_window=CONTEXT_SIZE,
        additional_kwargs={
            "num_ctx": CONTEXT_SIZE,
            "num_predict": MAX_NEW_TOKENS,
        },
    )
    Settings.node_parser = SentenceSplitter(chunk_size=300, chunk_overlap=30)


def load_documents():
    paths = sorted(DOCUMENTS_DIR.glob("*.txt"))
    if len(paths) < 5:
        raise RuntimeError(
            f"Expected at least 5 .txt source files in {DOCUMENTS_DIR}; found {len(paths)}."
        )
    documents = SimpleDirectoryReader(
        input_dir=str(DOCUMENTS_DIR),
        required_exts=[".txt"],
        filename_as_id=True,
    ).load_data()
    if not documents:
        raise RuntimeError("No text documents were loaded.")
    print(f"Loaded {len(documents)} source documents.")
    for document in documents:
        print(f"  - {document.metadata.get('file_name', 'unknown')}")
    return documents


def build_memory_index(documents):
    print("\nBuilding in-memory VectorStoreIndex...")
    return VectorStoreIndex.from_documents(documents, show_progress=True)


def build_chroma_index(documents, reset_collection: bool):
    print("\nBuilding ChromaDB-backed VectorStoreIndex...")
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    if reset_collection:
        try:
            client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass
    collection = client.get_or_create_collection(COLLECTION_NAME)
    vector_store = ChromaVectorStore(chroma_collection=collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    return VectorStoreIndex.from_documents(
        documents,
        storage_context=storage_context,
        show_progress=True,
    )


def query_and_measure(query_engine, question: str):
    started = time.perf_counter()
    response = query_engine.query(question)
    elapsed = time.perf_counter() - started
    answer = str(response).strip()
    sources = []
    for source_node in getattr(response, "source_nodes", []) or []:
        metadata = source_node.node.metadata or {}
        filename = metadata.get("file_name") or metadata.get("filename") or "source_unknown"
        if filename not in sources:
            sources.append(filename)
    return answer, sources, elapsed


def main():
    parser = argparse.ArgumentParser(description="LlamaIndex document indexing and query comparison.")
    parser.add_argument(
        "--skip-chroma-reset",
        action="store_true",
        help="Do not delete the existing W7D3 Chroma collection before indexing.",
    )
    args = parser.parse_args()

    OUTPUTS_DIR.mkdir(exist_ok=True)
    configure_models()

    print("W7D3 — LlamaIndex Document Indexing & Querying")
    print(f"Embedding model: {EMBED_MODEL}; LLM: {LLM_MODEL}")
    print(f"Ollama context size: {CONTEXT_SIZE}; max answer tokens: {MAX_NEW_TOKENS}")
    print("Ensure Ollama is running and both models have been pulled.")
    documents = load_documents()

    memory_index = build_memory_index(documents)
    chroma_index = build_chroma_index(documents, reset_collection=not args.skip_chroma_reset)

    memory_engine = memory_index.as_query_engine(similarity_top_k=2)
    chroma_engine = chroma_index.as_query_engine(similarity_top_k=2)

    rows = []
    memory_latencies, chroma_latencies = [], []

    for number, question in enumerate(QUESTIONS, start=1):
        print(f"\n{'=' * 76}\nQuery {number}/10: {question}")

        mem_answer, mem_sources, mem_time = query_and_measure(memory_engine, question)
        chr_answer, chr_sources, chr_time = query_and_measure(chroma_engine, question)

        memory_latencies.append(mem_time)
        chroma_latencies.append(chr_time)

        for method, answer, sources, elapsed in [
            ("In-memory VectorStoreIndex", mem_answer, mem_sources, mem_time),
            ("ChromaDB VectorStoreIndex", chr_answer, chr_sources, chr_time),
        ]:
            print(f"\n{method} | latency: {elapsed:.3f}s")
            print(f"Sources: {', '.join(sources) if sources else 'No source metadata returned'}")
            print(f"Answer: {answer}")

            rows.append({
                "query_id": number,
                "question": question,
                "index_type": method,
                "latency_seconds": f"{elapsed:.4f}",
                "source_files": " | ".join(sources),
                "answer": answer,
                "manual_verification": "",
            })

    csv_path = OUTPUTS_DIR / "query_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    summary_path = OUTPUTS_DIR / "latency_summary.txt"
    summary_path.write_text(
        "W7D3 latency summary (seconds)\n"
        f"In-memory average: {mean(memory_latencies):.4f}\n"
        f"ChromaDB average: {mean(chroma_latencies):.4f}\n"
        "Note: timings include the query and LLM response; first-run warm-up and local machine load affect results.\n",
        encoding="utf-8",
    )

    print("\n" + "=" * 76)
    print(f"Average in-memory query latency: {mean(memory_latencies):.3f}s")
    print(f"Average ChromaDB query latency:   {mean(chroma_latencies):.3f}s")
    print(f"Detailed results: {csv_path}")
    print(f"Latency summary: {summary_path}")
    print("Manual verification required: compare each answer with the named source files.")


if __name__ == "__main__":
    main()
