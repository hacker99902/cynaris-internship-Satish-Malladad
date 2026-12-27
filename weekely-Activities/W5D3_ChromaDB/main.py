
from pathlib import Path

from pypdf import PdfReader
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Models and folders
EMBEDDING_MODEL = "nomic-embed-text"
CHAT_MODEL = "llama3.2:3b"

DOCUMENT_FOLDER = Path("documents")
DATABASE_FOLDER = "./chroma_db"


def select_pdf():
    """Display available PDFs and let the user select one."""

    pdf_files = list(DOCUMENT_FOLDER.glob("*.pdf"))

    if not pdf_files:
        print("No PDF files found in the documents folder.")
        return None

    print("\nAvailable PDF documents:")

    for index, file in enumerate(pdf_files, start=1):
        print(f"{index}. {file.name}")

    while True:
        choice = input("\nSelect a document number: ").strip()

        try:
            number = int(choice)

            if 1 <= number <= len(pdf_files):
                return pdf_files[number - 1]

            print("Please select a valid number.")

        except ValueError:
            print("Enter a valid number.")


def load_and_chunk_pdf(pdf_path):
    """Extract PDF text and split it into smaller chunks."""

    reader = PdfReader(str(pdf_path))
    documents = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        if text.strip():
            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": pdf_path.name,
                        "page": page_number
                    }
                )
            )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = splitter.split_documents(documents)

    print(f"\nPDF loaded: {pdf_path.name}")
    print(f"Created {len(chunks)} text chunks.")

    return chunks


def create_vector_store(chunks, embeddings):
    """Store document embeddings in ChromaDB."""

    db = Chroma(
        collection_name="w5d3_documents",
        embedding_function=embeddings,
        persist_directory=DATABASE_FOLDER
    )

    # Clear previous documents for this exercise.
    db.delete_collection()

    db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name="w5d3_documents",
        collection_metadata={"hnsw:space": "cosine"},
        persist_directory=DATABASE_FOLDER
    )

    print("Documents embedded and stored in ChromaDB!")

    return db


def chat_with_document(db):
    """Retrieve relevant chunks and answer user questions."""

    llm = ChatOllama(
        model=CHAT_MODEL,
        temperature=0.2
    )

    print("\n=== Ask Questions About Your PDF ===")
    print("Type 'exit' to stop.\n")

    while True:
        question = input("You: ").strip()

        if question.lower() in ["exit", "quit"]:
            print("Assistant: Goodbye!")
            break

        if not question:
            continue

        # Retrieve the three most relevant chunks.
        results = db.similarity_search(question, k=3)

        context = "\n\n".join(
            f"Page {doc.metadata.get('page', 'Unknown')}: "
            f"{doc.page_content}"
            for doc in results
        )

        prompt = f"""
        You are a helpful document assistant.

        Answer the question using only the following document context.
        If the answer is not available, say so.

        Context:
        {context}

        Question:
        {question}
        """

        try:
            response = llm.invoke(prompt)
            print("\nAssistant:", response.content, "\n")

        except Exception as error:
            print("Error:", error)


def main():
    print("\n=== W5D3: PDF RAG Chatbot ===")

    pdf_path = select_pdf()

    if pdf_path is None:
        return

    chunks = load_and_chunk_pdf(pdf_path)

    if not chunks:
        print("No readable text found in this PDF.")
        return

    embeddings = OllamaEmbeddings(
        model=EMBEDDING_MODEL
    )

    db = create_vector_store(chunks, embeddings)

    chat_with_document(db)


if __name__ == "__main__":
    main()
