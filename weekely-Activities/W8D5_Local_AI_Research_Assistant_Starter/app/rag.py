
from pathlib import Path
from typing import Iterable

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app import config


def _load_research_files(data_dir: Path | None = None) -> list[Document]:
    folder = data_dir or config.DATA_DIR
    folder.mkdir(parents=True, exist_ok=True)
    loaded: list[Document] = []

    for path in sorted(folder.rglob("*")):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            docs = PyPDFLoader(str(path)).load()
        elif suffix in {".txt", ".md"}:
            docs = TextLoader(str(path), encoding="utf-8").load()
        else:
            continue

        for doc in docs:
            doc.metadata["source"] = str(path.relative_to(folder))
            loaded.append(doc)
    return loaded


def _split_documents(documents: Iterable[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        add_start_index=True,
    )
    return splitter.split_documents(list(documents))


def _embeddings():
    return OllamaEmbeddings(
        model=config.EMBED_MODEL,
        base_url=config.OLLAMA_BASE_URL,
    )


def get_vector_store() -> Chroma:
    return Chroma(
        collection_name=config.COLLECTION_NAME,
        persist_directory=str(config.CHROMA_DIR),
        embedding_function=_embeddings(),
    )


def ingest_documents() -> dict:
    documents = _load_research_files()
    if not documents:
        raise ValueError(
            f"No supported research files found in {config.DATA_DIR}. "
            "Add .pdf, .txt, or .md files first."
        )
    chunks = _split_documents(documents)
    store = get_vector_store()
    # Stable IDs avoid duplicate chunks when the same source is re-ingested.
    ids = []
    for index, chunk in enumerate(chunks):
        source = chunk.metadata.get("source", "unknown")
        start = chunk.metadata.get("start_index", index)
        ids.append(f"{source}:{start}:{index}")
    store.add_documents(chunks, ids=ids)
    return {
        "files_processed": len({d.metadata.get("source") for d in documents}),
        "chunks_indexed": len(chunks),
    }


def answer_question(question: str, top_k: int | None = None) -> dict:
    store = get_vector_store()
    retriever = store.as_retriever(search_kwargs={"k": top_k or config.TOP_K})
    documents = retriever.invoke(question)
    if not documents:
        return {"answer": "I could not find supporting information in the indexed research files.", "sources": []}

    context_parts = []
    sources = []
    for index, doc in enumerate(documents, start=1):
        source = doc.metadata.get("source", "unknown source")
        excerpt = doc.page_content[:1200]
        context_parts.append(f"[{index}] Source: {source}\n{excerpt}")
        sources.append({"source": source, "excerpt": excerpt[:500]})

    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are a careful local research assistant. Answer using only the supplied "
         "research context. Cite supporting passages using their bracketed source "
         "numbers, such as [1]. If the context is insufficient, say so. Do not invent "
         "citations or facts."),
        ("human", "Research question: {question}\n\nResearch context:\n{context}")
    ])
    model = ChatOllama(
        model=config.CHAT_MODEL,
        base_url=config.OLLAMA_BASE_URL,
        temperature=0,
    )
    response = (prompt | model).invoke({
        "question": question,
        "context": "\n\n".join(context_parts),
    })
    return {"answer": response.content, "sources": sources}
