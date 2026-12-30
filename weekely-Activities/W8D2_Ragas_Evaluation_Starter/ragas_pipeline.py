
import argparse
import json
import os
from pathlib import Path

import pandas as pd
from datasets import Dataset
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
DB_DIR = BASE_DIR / "chroma_db"


def load_documents():
    text = (BASE_DIR / "knowledge_base.txt").read_text(encoding="utf-8")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500, chunk_overlap=80, separators=["\n\n", "\n", ". ", " "]
    )
    chunks = splitter.split_text(text)
    return [
        Document(page_content=chunk, metadata={"source": "knowledge_base.txt", "chunk": i})
        for i, chunk in enumerate(chunks)
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--run-name", default="baseline")
    parser.add_argument("--ollama-base-url", default=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
    parser.add_argument("--model", default=os.getenv("OLLAMA_MODEL", "llama3.2:3b"))
    parser.add_argument("--embedding-model", default=os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text"))
    args = parser.parse_args()

    if args.top_k < 1:
        raise SystemExit("--top-k must be at least 1")

    OUTPUT_DIR.mkdir(exist_ok=True)
    embeddings = OllamaEmbeddings(model=args.embedding_model, base_url=args.ollama_base_url)
    docs = load_documents()

    # Rebuild the local collection on every run to keep this demo reproducible.
    vectorstore = Chroma(
        collection_name="w8d2_ragas_demo",
        embedding_function=embeddings,
        persist_directory=str(DB_DIR),
    )
    vectorstore.reset_collection()
    vectorstore.add_documents(docs)
    retriever = vectorstore.as_retriever(search_kwargs={"k": args.top_k})

    llm = ChatOllama(
        model=args.model,
        base_url=args.ollama_base_url,
        temperature=0,
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Answer only from the context. If the context does not contain the answer, say you do not know. Keep the answer concise."),
        ("human", "Question: {question}\n\nContext:\n{context}")
    ])
    chain = prompt | llm

    qa_pairs = json.loads((BASE_DIR / "qa_pairs.json").read_text(encoding="utf-8"))
    questions, answers, contexts, references = [], [], [], []

    for index, item in enumerate(qa_pairs, start=1):
        question = item["question"]
        retrieved = retriever.invoke(question)
        context_texts = [doc.page_content for doc in retrieved]
        context = "\n\n".join(context_texts)
        response = chain.invoke({"question": question, "context": context})
        answer = response.content if hasattr(response, "content") else str(response)

        questions.append(question)
        answers.append(answer)
        contexts.append(context_texts)
        references.append(item["ground_truth"])
        print(f"[{index}/{len(qa_pairs)}] {question}")
        print(f"Answer: {answer[:300]}\n")

    dataset = Dataset.from_dict({
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": references,
    })

    print("Running Ragas metrics. Local evaluation may take several minutes...")
    result = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=llm,
        embeddings=embeddings,
    )

    result_df = result.to_pandas()
    csv_path = OUTPUT_DIR / f"{args.run_name}_results.csv"
    json_path = OUTPUT_DIR / f"{args.run_name}_results.json"
    result_df.to_csv(csv_path, index=False)

    summary = {}
    for metric in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]:
        if metric in result_df.columns:
            summary[metric] = float(pd.to_numeric(result_df[metric], errors="coerce").mean())
    payload = {
        "run_name": args.run_name,
        "top_k": args.top_k,
        "model": args.model,
        "embedding_model": args.embedding_model,
        "metrics_mean": summary,
        "rows": result_df.to_dict(orient="records"),
    }
    json_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

    print("\nMean metric scores:")
    for name, value in summary.items():
        print(f"  {name}: {value:.4f}")
    print(f"\nSaved: {csv_path}")
    print(f"Saved: {json_path}")


if __name__ == "__main__":
    main()
