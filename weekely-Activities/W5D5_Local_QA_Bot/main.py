from pathlib import Path
from pypdf import PdfReader
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Configuration
DOCS_FOLDER = Path("documents")
DB_FOLDER = Path("chroma_db")
COLLECTION = "pdf_qa"
EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "llama3.2:3b"

# 1. Select a PDF
def choose_pdf():
    files = sorted(DOCS_FOLDER.glob("*.pdf"))

    if not files:
        print("No PDFs found. Add a PDF to the documents folder.")
        return None

    print("\nAvailable PDFs:")
    for i, file in enumerate(files, 1):
        print(f"{i}. {file.name}")

    while True:
        try:
            choice = int(input("Select PDF: ")) - 1

            if 0 <= choice < len(files):
                return files[choice]

        except ValueError:
            pass

        print("Invalid selection. Try again.")


# 2. Read PDF pages
def read_pdf(pdf_path):
    documents = []
    reader = PdfReader(str(pdf_path))

    for page_number, page in enumerate(reader.pages, 1):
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

    return documents


# 3. Split PDF into chunks
def chunk_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=100
    )

    chunks = splitter.split_documents(documents)
    print(f"\nCreated {len(chunks)} chunks.")

    return chunks


# 4. Store embeddings in ChromaDB
def build_vectorstore(chunks, embeddings):
    DB_FOLDER.mkdir(parents=True, exist_ok=True)

    db = Chroma(
        collection_name=COLLECTION,
        embedding_function=embeddings,
        persist_directory=str(DB_FOLDER)
    )

    # Remove old documents before adding the selected PDF
    db.delete_collection()

    db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION,
        collection_metadata={"hnsw:space": "cosine"},
        persist_directory=str(DB_FOLDER)
    )

    print("PDF embeddings stored in ChromaDB.")
    return db


# 5. Ask questions using Llama
def ask_question(db, llm):
    print("\n=== PDF Question Answering ===")
    print("Ask questions about your PDF.")
    print("Type 'exit' to quit.")

    while True:
        question = input("\nYou: ").strip()

        if question.lower() in {"exit", "quit"}:
            print("Assistant: Goodbye!")
            break

        if not question:
            continue

        try:
            # Retrieve the 3 most relevant chunks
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

Answer using only the provided context.
If the answer is not available, say so.
Do not invent information.

Context:
{context}

Question:
{question}
"""

            response = llm.invoke(prompt)

            print("\nAssistant:", response.content)

            print("\nSources:")
            for doc in results:
                print(
                    f"- {doc.metadata['source']}, "
                    f"Page {doc.metadata['page']}"
                )

        except Exception as error:
            print("\nError:", error)
            print("Check whether Ollama is running.")


# Main program
def main():
    print("=== W5D5: Local PDF Q&A Bot ===")

    pdf_path = choose_pdf()

    if pdf_path is None:
        return

    documents = read_pdf(pdf_path)

    if not documents:
        print("No readable text found in the PDF.")
        return

    chunks = chunk_documents(documents)

    if not chunks:
        print("No chunks created.")
        return

    print("\nLoading embedding model...")
    embeddings = OllamaEmbeddings(model=EMBED_MODEL)

    db = build_vectorstore(chunks, embeddings)

    llm = ChatOllama(
        model=CHAT_MODEL,
        temperature=0.2
    )

    ask_question(db, llm)


if __name__ == "__main__":
    main()
