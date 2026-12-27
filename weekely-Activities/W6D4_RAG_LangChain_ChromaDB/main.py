from pathlib import Path

from pypdf import PdfReader
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter


DB_FOLDER = "chroma_db"
SAMPLE_COLLECTION = "w6d4_sample_docs"
PDF_COLLECTION = "w6d4_pdf_docs"
DOCS_FOLDER = Path("documents")

EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "llama3.2:3b"


SAMPLE_DOCUMENTS = [
    ("Artificial intelligence enables computers to perform tasks that usually require human intelligence.", "AI"),
    ("Machine learning learns patterns from data and uses them to make predictions.", "AI"),
    ("Deep learning uses multi-layer neural networks to learn complex patterns.", "AI"),
    ("Natural language processing helps computers understand and generate human language.", "AI"),
    ("Computer vision enables computers to analyze images and videos.", "AI"),
    ("An embedding represents text as a list of numerical values.", "AI"),
    ("Semantic search retrieves information based on meaning rather than exact keywords.", "AI"),
    ("ChromaDB is a vector database for storing and searching embeddings.", "Database"),
    ("FAISS is a library for efficient similarity search over dense vectors.", "Database"),
    ("Cosine similarity measures the angle between two vectors.", "AI"),
    ("Python is widely used for data science and machine learning.", "Programming"),
    ("A database stores and organizes information for efficient retrieval.", "Database"),
    ("SQL is used to query and manage relational databases.", "Database"),
    ("A neural network contains connected units called neurons.", "AI"),
    ("Data preprocessing cleans and transforms raw data before modelling.", "Data Science"),
    ("Model evaluation measures how well a machine learning model performs.", "AI"),
    ("Retrieval augmented generation combines document retrieval with language generation.", "AI"),
    ("Ollama runs language models locally on a computer.", "AI"),
    ("Metadata adds information about a document, such as its category.", "Database"),
    ("A PDF reader extracts text from pages in a PDF document.", "Programming"),
]


def build_sample_vectorstore(embeddings):
    documents = [
        Document(
            page_content=text,
            metadata={"category": category, "document_id": index + 1}
        )
        for index, (text, category) in enumerate(SAMPLE_DOCUMENTS)
    ]

    old_db = Chroma(
        collection_name=SAMPLE_COLLECTION,
        embedding_function=embeddings,
        persist_directory=DB_FOLDER,
    )
    old_db.delete_collection()

    db = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        collection_name=SAMPLE_COLLECTION,
        collection_metadata={"hnsw:space": "cosine"},
        persist_directory=DB_FOLDER,
    )

    print(f"\nAdded {len(documents)} sample documents.")

    query = "How can computers understand human language?"
    print(f"\nCosine similarity search: {query}")
    results = db.similarity_search(query, k=3)
    for index, doc in enumerate(results, 1):
        print(f"{index}. {doc.page_content}")
        print("   Metadata:", doc.metadata)

    print("\nMetadata filter: category = AI")
    filtered = db.similarity_search(
        "intelligent systems and learning",
        k=5,
        filter={"category": "AI"},
    )
    for index, doc in enumerate(filtered, 1):
        print(f"{index}. {doc.page_content}")

    return db


def choose_pdf():
    files = sorted(DOCS_FOLDER.glob("*.pdf"))
    if not files:
        print("\nNo PDF found. Add a PDF to the documents folder.")
        return None

    print("\nAvailable PDFs:")
    for index, file in enumerate(files, 1):
        print(f"{index}. {file.name}")

    while True:
        try:
            choice = int(input("Select PDF: ")) - 1
            if 0 <= choice < len(files):
                return files[choice]
        except ValueError:
            pass
        print("Invalid selection. Try again.")


def load_and_chunk_pdf(pdf_path):
    pages = []
    reader = PdfReader(str(pdf_path))

    for page_number, page in enumerate(reader.pages, 1):
        page_text = page.extract_text() or ""
        if page_text.strip():
            pages.append(
                Document(
                    page_content=page_text,
                    metadata={"source": pdf_path.name, "page": page_number},
                )
            )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=100,
    )
    chunks = splitter.split_documents(pages)
    print(f"\nCreated {len(chunks)} chunks from {pdf_path.name}.")
    return chunks


def build_pdf_vectorstore(chunks, embeddings):
    old_db = Chroma(
        collection_name=PDF_COLLECTION,
        embedding_function=embeddings,
        persist_directory=DB_FOLDER,
    )
    old_db.delete_collection()

    db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=PDF_COLLECTION,
        collection_metadata={"hnsw:space": "cosine"},
        persist_directory=DB_FOLDER,
    )
    print("PDF chunks and embeddings stored in ChromaDB.")
    return db


def run_rag_chat(db, llm):
    prompt = PromptTemplate.from_template(
        """You are a helpful document question-answering assistant.
Answer using only the context below. If the context does not contain
the answer, say that the document does not provide the information.
Do not invent facts.

Context:
{context}

Question: {question}

Answer:"""
    )
    rag_chain = prompt | llm | StrOutputParser()

    print("\n=== RAG PDF Question Answering ===")
    print("Ask questions about the selected PDF. Type 'exit' to stop.")

    while True:
        question = input("\nYou: ").strip()
        if question.lower() in {"exit", "quit"}:
            print("Assistant: Goodbye!")
            break
        if not question:
            continue

        try:
            retrieved_docs = db.similarity_search(question, k=3)
            if not retrieved_docs:
                print("No relevant document chunks found.")
                continue

            context = "\n\n".join(
                f"Page {doc.metadata['page']}: {doc.page_content}"
                for doc in retrieved_docs
            )
            answer = rag_chain.invoke({
                "context": context,
                "question": question,
            })

            print("\nAssistant:", answer)
            print("\nRetrieved sources:")
            for doc in retrieved_docs:
                print(f"- {doc.metadata['source']}, page {doc.metadata['page']}")

        except Exception as error:
            print("RAG error:", error)
            print("Check Ollama and the installed dependencies.")


def main():
    print("=== W6D4: RAG Pipeline — LangChain + ChromaDB ===")
    print("Loading Ollama embedding model...")
    embeddings = OllamaEmbeddings(model=EMBED_MODEL)

    # Task 1 and 2: sample collection, cosine search, metadata filtering
    build_sample_vectorstore(embeddings)

    # Task 3: PDF chunks, top-3 retrieval, and LLM answer
    pdf_path = choose_pdf()
    if pdf_path is None:
        print("Sample semantic search is complete. Add a PDF and run again for RAG.")
        return

    chunks = load_and_chunk_pdf(pdf_path)
    if not chunks:
        print("No readable text found in the PDF.")
        return

    pdf_db = build_pdf_vectorstore(chunks, embeddings)
    llm = ChatOllama(model=CHAT_MODEL, temperature=0.2)
    run_rag_chat(pdf_db, llm)


if __name__ == "__main__":
    main()
