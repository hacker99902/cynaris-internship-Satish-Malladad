
import json
from pathlib import Path

import pandas as pd

from app.pipeline import answer_question, build_store

QUESTIONS = [
    "What is retrieval-augmented generation?",
    "Why does a RAG system split documents into chunks?",
    "What is the purpose of chunk overlap?",
    "What does an embedding model produce?",
    "What information can a vector database store?",
    "How does BM25 retrieve documents?",
    "How is dense retrieval different from BM25?",
    "What does precision at k measure?",
    "What can happen when the retrieval top-k value is increased?",
    "Why should the same questions be used when comparing retrievers?",
]

def main():
    out = Path("outputs")
    out.mkdir(exist_ok=True)
    store, pdf_count, doc_count = build_store()
    all_rows = {}
    for method in ("bm25", "dense"):
        rows = []
        for i, question in enumerate(QUESTIONS, start=1):
            item = answer_question(store, question, method, top_k=3)
            rows.append({
                "question_id": i,
                "question": question,
                "retriever": method,
                "answer": item["answer"],
                "sources": " | ".join(item["sources"]),
                "contexts": "\n---\n".join(item["contexts"]),
                "manual_relevance_1_to_3": "",
            })
            print(f"\n[{method.upper()} {i}/10] {question}")
            for rank, (source, context) in enumerate(zip(item["sources"], item["contexts"]), start=1):
                print(f"  {rank}. {source}: {context[:220].replace(chr(10), ' ')}")
            print(f"Answer: {item['answer'][:500]}")
        frame = pd.DataFrame(rows)
        frame.to_csv(out / f"{method}_results.csv", index=False)
        all_rows[method] = rows

    summary = {
        "pdf_count": pdf_count,
        "indexed_document_count": doc_count,
        "question_count": len(QUESTIONS),
        "top_k": 3,
        "precision_note": "Fill manual relevance judgements and run score_precision.py; no scores are fabricated."
    }
    (out / "comparison_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nSaved BM25 and dense results in outputs/. Fill relevance judgements next.")

if __name__ == "__main__":
    main()
