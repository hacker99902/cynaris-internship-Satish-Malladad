"""
W7D2 — Haystack Retrieval: BM25 & Dense Retrieval

Indexes five PDFs once, then compares BM25 and dense retrieval on the same
ten questions. Retrieval results are judged manually and exported to CSV.
"""
from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

from haystack import Pipeline
from haystack.components.converters import PyPDFToDocument
from haystack.components.preprocessors import DocumentSplitter
from haystack.components.writers import DocumentWriter
from haystack.document_stores.in_memory import InMemoryDocumentStore
from haystack.components.retrievers.in_memory import InMemoryBM25Retriever

from haystack_integrations.components.embedders.sentence_transformers import (
    SentenceTransformersDocumentEmbedder,
    SentenceTransformersTextEmbedder,
)
from haystack_integrations.document_stores.chroma import ChromaDocumentStore
from haystack_integrations.components.retrievers.chroma import ChromaEmbeddingRetriever
from haystack_integrations.components.readers.transformers import TransformersExtractiveReader

ROOT = Path(__file__).resolve().parent
PDF_DIR = ROOT / "documents"
OUTPUT_DIR = ROOT / "outputs"
CHROMA_DIR = ROOT / "chroma_db"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
READER_MODEL = "deepset/tinyroberta-squad2"
TOP_K = 3

QUESTIONS = [
    ("What is the role of a retriever in a Haystack pipeline?", "01_pipeline_architecture.pdf"),
    ("What does a reader do after retrieval?", "01_pipeline_architecture.pdf"),
    ("Which signals does BM25 use to rank documents?", "02_bm25_sparse_retrieval.pdf"),
    ("Why can BM25 miss a relevant paraphrased result?", "02_bm25_sparse_retrieval.pdf"),
    ("How does dense retrieval find semantically similar text?", "03_dense_vector_retrieval.pdf"),
    ("Why should query and document embeddings use the same model?", "03_dense_vector_retrieval.pdf"),
    ("What information can ChromaDB store with vectors?", "04_chromadb_vector_store.pdf"),
    ("How does a dense retrieval query flow work?", "04_chromadb_vector_store.pdf"),
    ("How is precision at 3 calculated?", "05_retrieval_evaluation.pdf"),
    ("What must remain the same for a fair BM25 and dense comparison?", "05_retrieval_evaluation.pdf"),
]


def load_and_chunk_pdfs():
    pdf_files = sorted(PDF_DIR.glob("*.pdf"))
    if len(pdf_files) != 5:
        raise RuntimeError(f"Expected exactly 5 PDFs in {PDF_DIR}; found {len(pdf_files)}.")

    converter = PyPDFToDocument()
    pages = []
    for path in pdf_files:
        converted = converter.run(sources=[path])["documents"]
        for doc in converted:
            doc.meta["source_file"] = path.name
            doc.meta["page_number"] = doc.meta.get("page_number", 1)
        pages.extend(converted)

    if not pages:
        raise RuntimeError("No PDF text was extracted. Check that the PDFs contain selectable text.")

    splitter = DocumentSplitter(split_by="word", split_length=160, split_overlap=25)
    chunks = splitter.run(documents=pages)["documents"]
    return chunks, len(pages)


def build_bm25_pipeline(chunks, include_reader=True):
    store = InMemoryDocumentStore()
    DocumentWriter(document_store=store).run(documents=chunks)

    pipeline = Pipeline()
    pipeline.add_component("retriever", InMemoryBM25Retriever(document_store=store))
    if include_reader:
        reader = TransformersExtractiveReader(model=READER_MODEL, top_k=2, no_answer=False)
        reader.warm_up()
        pipeline.add_component("reader", reader)
        pipeline.connect("retriever.documents", "reader.documents")
    return pipeline


def build_dense_pipeline(chunks, include_reader=True):
    if CHROMA_DIR.exists():
        shutil.rmtree(CHROMA_DIR)
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)

    store = ChromaDocumentStore(
        collection_name="w7d2_retrieval_comparison",
        persist_path=str(CHROMA_DIR),
        distance_function="cosine",
    )

    document_embedder = SentenceTransformersDocumentEmbedder(model=EMBEDDING_MODEL)
    document_embedder.warm_up()
    embedded_docs = document_embedder.run(documents=chunks)["documents"]
    DocumentWriter(document_store=store).run(documents=embedded_docs)

    query_embedder = SentenceTransformersTextEmbedder(model=EMBEDDING_MODEL)
    query_embedder.warm_up()

    pipeline = Pipeline()
    pipeline.add_component("query_embedder", query_embedder)
    pipeline.add_component("retriever", ChromaEmbeddingRetriever(document_store=store, top_k=TOP_K))
    pipeline.connect("query_embedder.embedding", "retriever.query_embedding")

    if include_reader:
        reader = TransformersExtractiveReader(model=READER_MODEL, top_k=2, no_answer=False)
        reader.warm_up()
        pipeline.add_component("reader", reader)
        pipeline.connect("retriever.documents", "reader.documents")
    return pipeline


def get_results(pipeline, query, method, include_reader):
    if method == "BM25":
        inputs = {"retriever": {"query": query, "top_k": TOP_K}}
    else:
        inputs = {"query_embedder": {"text": query}}

    if include_reader:
        inputs["reader"] = {"query": query}

    # Haystack returns only the final component's output by default.
    # Include retriever explicitly because we also evaluate its top-k documents.
    result = pipeline.run(inputs, include_outputs_from={"retriever"})
    docs = result["retriever"]["documents"]

    answer = "Reader skipped."
    if include_reader:
        answers = result["reader"]["answers"]
        answer = next(
            (item.data for item in answers if getattr(item, "data", None)),
            "No answer span found.",
        )
    return docs, answer


def manual_relevance(doc, expected_source):
    """Simple source-label relevance proxy; inspect excerpts for final human judgement."""
    return doc.meta.get("source_file") == expected_source


def precision_at_k(docs, expected_source):
    relevant = sum(manual_relevance(doc, expected_source) for doc in docs[:TOP_K])
    return relevant / TOP_K


def main():
    parser = argparse.ArgumentParser(description="Compare Haystack BM25 and dense retrieval.")
    parser.add_argument(
        "--skip-reader",
        action="store_true",
        help="Skip extractive Reader model download; still runs both retrievers.",
    )
    args = parser.parse_args()
    OUTPUT_DIR.mkdir(exist_ok=True)

    print("W7D2 — Haystack Retrieval: BM25 & Dense Retrieval")
    chunks, page_count = load_and_chunk_pdfs()
    print(f"Indexed source pages: {page_count}; retrieval chunks: {len(chunks)}")
    bm25 = build_bm25_pipeline(chunks, include_reader=not args.skip_reader)
    dense = build_dense_pipeline(chunks, include_reader=not args.skip_reader)

    output_rows = []
    bm25_scores, dense_scores = [], []

    for question_number, (question, expected_source) in enumerate(QUESTIONS, start=1):
        print(f"\n{'=' * 76}\nQuestion {question_number}/10: {question}")
        bm_docs, bm_answer = get_results(bm25, question, "BM25", not args.skip_reader)
        dense_docs, dense_answer = get_results(dense, question, "Dense", not args.skip_reader)

        bm_score = precision_at_k(bm_docs, expected_source)
        dense_score = precision_at_k(dense_docs, expected_source)
        bm25_scores.append(bm_score)
        dense_scores.append(dense_score)

        for method, docs, answer, score in [
            ("BM25", bm_docs, bm_answer, bm_score),
            ("Dense", dense_docs, dense_answer, dense_score),
        ]:
            print(f"\n{method} — Precision@3: {score:.3f}")
            for rank, doc in enumerate(docs[:TOP_K], start=1):
                source = doc.meta.get("source_file", "unknown")
                page = doc.meta.get("page_number", "?")
                snippet = (doc.content or "").replace("\n", " ")[:180]
                print(
                    f"  {rank}. {source} (page {page}) | "
                    f"relevant-source={manual_relevance(doc, expected_source)}"
                )
                print(f"     {snippet}")
            print(f"  Reader: {answer}")

            output_rows.append({
                "question_id": question_number,
                "question": question,
                "method": method,
                "expected_source": expected_source,
                "retrieved_sources": " | ".join(
                    doc.meta.get("source_file", "unknown") for doc in docs[:TOP_K]
                ),
                "precision_at_3": f"{score:.4f}",
                "reader_answer": answer,
                "manual_review_notes": "",
            })

    result_path = OUTPUT_DIR / "retrieval_comparison.csv"
    with result_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=output_rows[0].keys())
        writer.writeheader()
        writer.writerows(output_rows)

    print("\n" + "=" * 76)
    print(f"Mean Precision@3 — BM25:  {sum(bm25_scores) / len(bm25_scores):.3f}")
    print(f"Mean Precision@3 — Dense: {sum(dense_scores) / len(dense_scores):.3f}")
    print(f"Detailed results: {result_path}")
    print("Manual review required: inspect each snippet, then fill manual_review_notes in the CSV.")


if __name__ == "__main__":
    main()
