from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import TypedDict, Any

import mlflow
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import StateGraph, END

from crewai import Agent, Task, Crew, Process, LLM
ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = ROOT / "data" / "documents"
CHROMA_DIR = ROOT / "chroma_db"
OUTPUTS_DIR = ROOT / "outputs"

load_dotenv(ROOT / ".env")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
LLM_MODEL = os.getenv("OLLAMA_LLM_MODEL", "llama3.2:3b")
EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "700"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))
TOP_K = int(os.getenv("TOP_K", "4"))
MLFLOW_EXPERIMENT = os.getenv("MLFLOW_EXPERIMENT", "W7D5-MultiDocument-RAG")


class RAGState(TypedDict, total=False):
    question: str
    contexts: list[Document]
    answer: str
    verification: str
    sources: list[str]
    latency_seconds: float
    error: str


def load_source_documents() -> list[Document]:
    docs: list[Document] = []
    for path in sorted(DOCS_DIR.rglob("*")):
        if path.is_file() and path.suffix.lower() in {".txt", ".md"}:
            text = path.read_text(encoding="utf-8", errors="ignore").strip()
            if text:
                docs.append(Document(page_content=text, metadata={"source": path.name}))
    if not docs:
        raise RuntimeError(f"No .txt or .md documents found in {DOCS_DIR}")
    return docs


def build_or_load_vector_store(reset: bool = False) -> Chroma:
    embeddings = OllamaEmbeddings(
        model=EMBED_MODEL,
        base_url=OLLAMA_BASE_URL,
    )
    if reset and CHROMA_DIR.exists():
        import shutil
        shutil.rmtree(CHROMA_DIR)

    raw_docs = load_source_documents()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        add_start_index=True,
    )
    chunks = splitter.split_documents(raw_docs)
    for idx, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = idx

    vector_store = Chroma(
        collection_name="w7d5_multidoc_rag",
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR),
    )
    # Rebuild by default on --index to avoid stale duplicate chunks.
    if reset:
        vector_store.add_documents(chunks)
    else:
        existing = vector_store.get()
        if not existing or not existing.get("ids"):
            vector_store.add_documents(chunks)
    print(f"Loaded {len(raw_docs)} documents and prepared {len(chunks)} chunks.")
    return vector_store


def retrieve_node(state: RAGState, vector_store: Chroma) -> RAGState:
    docs = vector_store.similarity_search(state["question"], k=TOP_K)
    sources = sorted({d.metadata.get("source", "unknown") for d in docs})
    return {"contexts": docs, "sources": sources}


def generate_node(state: RAGState, llm: ChatOllama) -> RAGState:
    context = "\n\n".join(
        f"[Source: {doc.metadata.get('source', 'unknown')}]\n{doc.page_content}"
        for doc in state.get("contexts", [])
    )
    prompt = f"""You are a careful document question-answering assistant.
Answer the user's question using only the supplied context.
If the context does not contain the answer, say: "The provided documents do not contain enough information."
Do not invent facts. Mention relevant source filenames in your answer.

Context:
{context}

Question: {state['question']}

Answer:"""
    response = llm.invoke(prompt)
    return {"answer": response.content if hasattr(response, "content") else str(response)}



def verify_node(state: RAGState, llm: ChatOllama) -> RAGState:
    context = "\n\n".join(
        f"[Source: {doc.metadata.get('source', 'unknown')}]\n{doc.page_content}"
        for doc in state.get("contexts", [])
    )

    prompt = f"""You are a strict but fair fact-checker for a RAG system.

Check whether the draft answer is supported by the supplied context.

Rules:
1. Accept correct paraphrasing. The answer does not need to use the exact words in the context.
2. Check each important claim against the context.
3. Mark SUPPORTED if all important claims are supported.
4. Mark PARTIALLY SUPPORTED if some claims are supported but others are missing or unsupported.
5. Mark NOT SUPPORTED if the main claims are not supported by the context.
6. Do not call a correct paraphrase incorrect.
7. Do not invent facts or use outside knowledge.

Return:
Verdict: SUPPORTED / PARTIALLY SUPPORTED / NOT SUPPORTED
Reason: One short sentence explaining your decision.

Context:
{context}

Draft answer:
{state.get('answer', '')}
"""

    result = llm.invoke(prompt)

    return {
        "verification": result.content
        if hasattr(result, "content")
        else str(result)
    }


def build_graph(vector_store: Chroma):
    llm = ChatOllama(
        model=LLM_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0.1,
    )

    def retrieve(state: RAGState):
        return retrieve_node(state, vector_store)

    def generate(state: RAGState):
        return generate_node(state, llm)

    def verify(state: RAGState):
        return verify_node(state, llm)

    graph = StateGraph(RAGState)
    graph.add_node("retrieve", retrieve)
    graph.add_node("generate", generate)
    graph.add_node("verify", verify)
    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", "verify")
    graph.add_edge("verify", END)
    return graph.compile()


def crew_review(question: str, answer: str, sources: list[str]) -> str:
    """Use a local Ollama model for CrewAI review."""

    crew_llm = LLM(
        model=f"ollama/{LLM_MODEL}",
        base_url=OLLAMA_BASE_URL,
    )

    reviewer = Agent(
        role="RAG Answer Reviewer",
        goal="Assess whether a document assistant answer is clear, relevant, and appropriately cautious.",
        backstory="You review local document-grounded answers and flag unsupported claims.",
        llm=crew_llm,
        verbose=False,
        allow_delegation=False,
    )

    task = Task(
        description=(
            f"Question: {question}\n"
            f"Answer: {answer}\n"
            f"Retrieved source files: {sources}\n"
            "Give a short review of clarity, relevance, and grounding. "
            "Do not invent source content."
        ),
        expected_output="A brief reviewer note with any concern.",
        agent=reviewer,
    )

    crew = Crew(
        agents=[reviewer],
        tasks=[task],
        process=Process.sequential,
        verbose=False,
    )

    result = crew.kickoff()
    return str(result)


def run_question(app, question: str, use_crew: bool = False) -> dict[str, Any]:
    started = time.perf_counter()
    result = app.invoke({"question": question})
    elapsed = time.perf_counter() - started
    record = {
        "question": question,
        "answer": result.get("answer", ""),
        "verification": result.get("verification", ""),
        "sources": result.get("sources", []),
        "latency_seconds": round(elapsed, 3),
    }
    if use_crew:
        record["crew_review"] = crew_review(
            question, record["answer"], record["sources"]
        )
    return record


def log_run(records: list[dict[str, Any]]) -> None:
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    with mlflow.start_run(run_name="local-multidocument-rag"):
        mlflow.log_params({
            "llm_model": LLM_MODEL,
            "embedding_model": EMBED_MODEL,
            "chunk_size": CHUNK_SIZE,
            "chunk_overlap": CHUNK_OVERLAP,
            "top_k": TOP_K,
            "document_count": len(load_source_documents()),
        })
        if records:
            mlflow.log_metric("mean_latency_seconds", sum(r["latency_seconds"] for r in records) / len(records))
            mlflow.log_metric("question_count", len(records))
        OUTPUTS_DIR.mkdir(exist_ok=True)
        artifact = OUTPUTS_DIR / "rag_results.json"
        artifact.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
        mlflow.log_artifact(str(artifact))


def main():
    parser = argparse.ArgumentParser(description="Local multi-document RAG with LangGraph, CrewAI, MLflow and Ragas-ready outputs.")
    parser.add_argument("--index", action="store_true", help="Rebuild ChromaDB from source documents before querying.")
    parser.add_argument("--question", help="Ask one question interactively from the command line.")
    parser.add_argument("--crew-review", action="store_true", help="Run a CrewAI reviewer after the LangGraph answer.")
    parser.add_argument("--no-mlflow", action="store_true", help="Skip MLflow tracking.")
    args = parser.parse_args()

    OUTPUTS_DIR.mkdir(exist_ok=True)
    vector_store = build_or_load_vector_store(reset=args.index)
    app = build_graph(vector_store)

    if args.question:
        questions = [args.question]
    else:
        questions = [
            "What is retrieval-augmented generation and what are its main steps?",
            "What does ChromaDB store, and what metadata should be preserved?",
            "How does LangGraph organize a multi-step workflow?",
        ]

    records = []
    for question in questions:
        print("\n" + "=" * 80)
        print("Question:", question)
        result = run_question(app, question, use_crew=args.crew_review)
        records.append(result)
        print("\nAnswer:\n", result["answer"])
        print("\nSources:", ", ".join(result["sources"]) or "None")
        print("\nGrounding check:", result["verification"])
        print(f"\nLatency: {result['latency_seconds']:.2f}s")
        if "crew_review" in result:
            print("\nCrewAI review:\n", result["crew_review"])

    output_path = OUTPUTS_DIR / "rag_results.json"
    output_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    if not args.no_mlflow:
        log_run(records)
    print(f"\nSaved results to {output_path}")
    print("Review source documents manually; model verification is a helper, not proof of correctness.")


if __name__ == "__main__":
    main()
