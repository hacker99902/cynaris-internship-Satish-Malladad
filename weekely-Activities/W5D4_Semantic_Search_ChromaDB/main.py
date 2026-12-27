from pathlib import Path

from pypdf import PdfReader
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


# Configuration
DB_FOLDER = "chroma_db"
SAMPLE_COLLECTION = "w5d4_sample_docs"
PDF_COLLECTION = "w5d4_pdf_docs"
DOCS_FOLDER = Path("documents")

EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "llama3.2:3b"


# Twenty sample documents for semantic search
SAMPLE_DOCUMENTS = [
    ("Artificial intelligence enables computers to perform tasks that normally require human intelligence.", "AI"),
    ("Machine learning allows systems to learn patterns from data and make predictions.", "AI"),
    ("Deep learning uses neural networks with multiple layers to learn complex patterns.", "AI"),
    ("Natural language processing helps computers understand and generate human language.", "AI"),
    ("Computer vision enables computers to analyze images and videos.", "AI"),
    ("A vector embedding represents text as a list of numerical values.", "AI"),
    ("Semantic search finds information based on meaning rather than exact keywords.", "AI"),
    ("ChromaDB is a vector database used to store and search embeddings.", "Database"),
    ("FAISS is a library for efficient similarity search over dense vectors.", "Database"),
    ("Cosine similarity measures the angle between two vectors.", "AI"),
    ("Python is a popular programming language for data science and machine learning.", "Programming"),
    ("A database stores and organizes information so it can be retrieved efficiently.", "Database"),
    ("SQL is used to query and manage relational databases.", "Database"),
    ("A neural network contains connected units called neurons.", "AI"),
    ("Data preprocessing includes cleaning, transforming, and preparing raw data.", "Data Science"),
    ("Model evaluation measures how well a machine learning model performs.", "AI"),
    ("Retrieval augmented generation combines document retrieval with language generation.", "AI"),
    ("Ollama can run large language models locally on a computer.", "AI"),
    ("Metadata provides additional information about a document, such as its category.", "Database"),
    ("A PDF reader extracts text from pages in a PDF document.", "Programming"),
]


def create_sample_search(embeddings):
    """Add 20 documents and demonstrate semantic and metadata search."""
    documents = [
        Document(
            page_content=content,
            metadata={"category": category, "document_id": i + 1}
        )
        for i, (content, category) in enumerate(SAMPLE_DOCUMENTS)
    ]

    # Start with a clean collection so rerunning does not duplicate documents.
    db = Chroma(
        collection_name=SAMPLE_COLLECTION,
        embedding_function=embeddings,
        persist_directory=DB_FOLDER
    )
    db.delete_collection()

    db = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        collection_name=SAMPLE_COLLECTION,
        collection_metadata={"hnsw:space": "cosine"},
        persist_directory=DB_FOLDER
    )

    print(f"\nAdded {len(documents)} documents to ChromaDB.")

    query = "How can computers understand human language?"
    print(f"\nSimilarity search for: {query}")
    results = db.similarity_search(query, k=3)
    for i, doc in enumerate(results, 1):
        print(f"{i}. {doc.page_content}")
        print(f"   Category: {doc.metadata['category']}")

    print("\nMetadata filter: category = AI")
    filtered = db.similarity_search(
        "learning and intelligent systems",
        k=5,
        filter={"category": "AI"}
    )
    for i, doc in enumerate(filtered, 1):
        print(f"{i}. {doc.page_content}")

    return db


def choose_pdf():
    files = sorted(DOCS_FOLDER.glob("*.pdf"))
    if not files:
        print("\nNo PDF found in the documents folder.")
        return None

    print("\nAvailable PDFs:")
    for i, file in enumerate(files, 1):
        print(f"{i}. {file.name}")

    while True:
        try:
            choice = int(input("Select a PDF for question answering: ")) - 1
            if 0 <= choice < len(files):
                return files[choice]
        except ValueError:
            pass
        print("Invalid selection. Try again.")


def read_and_split_pdf(pdf_path):
    documents = []
    reader = PdfReader(str(pdf_path))

    for page_number, page in enumerate(reader.pages, 1):
        page_text = page.extract_text() or ""
        if page_text.strip():
            documents.append(
                Document(
                    page_content=page_text,
                    metadata={"source": pdf_path.name, "page": page_number}
                )
            )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=100
    )
    chunks = splitter.split_documents(documents)
    print(f"\nCreated {len(chunks)} PDF chunks.")
    return chunks


def create_pdf_vectorstore(chunks, embeddings):
    db = Chroma(
        collection_name=PDF_COLLECTION,
        embedding_function=embeddings,
        persist_directory=DB_FOLDER
    )
    db.delete_collection()

    db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=PDF_COLLECTION,
        collection_metadata={"hnsw:space": "cosine"},
        persist_directory=DB_FOLDER
    )
    print("PDF chunks and embeddings stored in ChromaDB.")
    return db


def ask_pdf_questions(db, llm):
    print("\n=== Local PDF Q&A ===")
    print("Ask questions about the selected PDF. Type 'exit' to stop.")

    while True:
        question = input("\nYou: ").strip()
        if question.lower() in {"exit", "quit"}:
            print("Assistant: Goodbye!")
            break
        if not question:
            continue

        results = db.similarity_search(question, k=3)
        if not results:
            print("No relevant information found.")
            continue

        context = "\n\n".join(
            f"Page {doc.metadata['page']}: {doc.page_content}"
            for doc in results
        )
        prompt = f"""
You are a helpful PDF question-answering assistant.
Answer using only the context below. If the answer is not present,
say that the document does not provide the information.
Do not invent facts.

Context:
{context}

Question: {question}
"""
        try:
            answer = llm.invoke(prompt)
            print("\nAssistant:", answer.content)
            print("\nSources:")
            for doc in results:
                print(f"- {doc.metadata['source']}, page {doc.metadata['page']}")
        except Exception as error:
            print("Could not generate an answer:", error)
            print("Check that Ollama is running and the chat model is installed.")


def main():
    print("=== W5D4: Semantic Search with ChromaDB ===")
    print("Loading Ollama embedding model...")
    embeddings = OllamaEmbeddings(model=EMBED_MODEL)

    # Task 1 and 2: 20 documents, cosine similarity, metadata filtering
    create_sample_search(embeddings)

    # Task 3: PDF embeddings, top-3 retrieval, and Ollama answers
    pdf_path = choose_pdf()
    if pdf_path is None:
        print("\nSample semantic search is complete. Add a PDF and run again for PDF Q&A.")
        return

    chunks = read_and_split_pdf(pdf_path)
    if not chunks:
        print("No readable text was found in this PDF.")
        return

    pdf_db = create_pdf_vectorstore(chunks, embeddings)
    llm = ChatOllama(model=CHAT_MODEL, temperature=0.2)
    ask_pdf_questions(pdf_db, llm)


if __name__ == "__main__":
    main()
