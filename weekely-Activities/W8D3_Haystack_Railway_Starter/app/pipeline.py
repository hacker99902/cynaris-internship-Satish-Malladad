
import os
from pathlib import Path
from typing import List

import requests
from haystack import Pipeline, component
from haystack.components.converters import PyPDFToDocument
from haystack.components.embedders import (
    SentenceTransformersDocumentEmbedder,
    SentenceTransformersTextEmbedder,
)
from haystack.components.writers import DocumentWriter
from haystack.document_stores.in_memory import InMemoryDocumentStore
from haystack.components.retrievers.in_memory import (
    InMemoryBM25Retriever,
    InMemoryEmbeddingRetriever,
)

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")


@component
class OllamaReader:
    """Small Haystack component that asks a local/hosted Ollama model using retrieved text."""

    @component.output_types(answer=str)
    def run(self, question: str, documents: List):
        context = "\n\n".join(
            f"[Source: {doc.meta.get('file_path', doc.meta.get('source', 'PDF'))}]\n{doc.content}"
            for doc in documents
        )
        prompt = (
            "Answer the question using only the context below. "
            "If the context does not contain the answer, say you do not know. "
            "Do not invent facts.\n\n"
            f"Context:\n{context}\n\nQuestion: {question}"
        )
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json={
                "model": OLLAMA_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "options": {"temperature": 0},
            },
            timeout=180,
        )
        response.raise_for_status()
        data = response.json()
        return {"answer": data.get("message", {}).get("content", "")}


def build_store(pdf_dir: str = "data/pdfs"):
    pdf_paths = sorted(Path(pdf_dir).glob("*.pdf"))
    if len(pdf_paths) < 5:
        raise ValueError(f"Add at least 5 PDF files to {pdf_dir}; found {len(pdf_paths)}.")

    converter = PyPDFToDocument()
    conversion = converter.run(sources=pdf_paths)
    docs = conversion["documents"]

    store = InMemoryDocumentStore()
    # Add stable source metadata for evaluation and display.
    for doc in docs:
        doc.meta = dict(doc.meta or {})
        doc.meta.setdefault("source", doc.meta.get("file_path", "PDF"))
    doc_embedder = SentenceTransformersDocumentEmbedder(model=EMBEDDING_MODEL)
    doc_embedder.warm_up()
    embedded = doc_embedder.run(documents=docs)["documents"]
    store.write_documents(embedded)
    return store, len(pdf_paths), len(embedded)


def retrieve(store, question: str, retriever: str = "bm25", top_k: int = 3):
    if retriever == "bm25":
        result = InMemoryBM25Retriever(document_store=store).run(query=question, top_k=top_k)
        return result["documents"]
    if retriever == "dense":
        query_embedder = SentenceTransformersTextEmbedder(model=EMBEDDING_MODEL)
        query_embedder.warm_up()
        query_embedding = query_embedder.run(text=question)["embedding"]
        result = InMemoryEmbeddingRetriever(document_store=store).run(
            query_embedding=query_embedding, top_k=top_k
        )
        return result["documents"]
    raise ValueError("retriever must be 'bm25' or 'dense'")


def answer_question(store, question: str, retriever: str = "bm25", top_k: int = 3):
    docs = retrieve(store, question, retriever, top_k)
    answer = OllamaReader().run(question=question, documents=docs)["answer"]
    return {
        "question": question,
        "retriever": retriever,
        "answer": answer,
        "contexts": [d.content for d in docs],
        "sources": [d.meta.get("source", "PDF") for d in docs],
    }
