from pathlib import Path

from pypdf import PdfReader
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_classic.memory import ConversationBufferMemory


DOCS_FOLDER = Path("documents")
DB_FOLDER = "chroma_db"
COLLECTION = "w6d5_document_chat"
EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "llama3.2:3b"


def choose_pdf():
    pdf_files = sorted(DOCS_FOLDER.glob("*.pdf"))

    if not pdf_files:
        print("\nNo PDF files found.")
        print("Place at least one PDF inside the documents folder.")
        return None

    print("\nAvailable PDF files:")
    for index, file in enumerate(pdf_files, 1):
        print(f"{index}. {file.name}")

    while True:
        try:
            choice = int(input("Select a PDF: ")) - 1
            if 0 <= choice < len(pdf_files):
                return pdf_files[choice]
        except ValueError:
            pass
        print("Invalid choice. Enter one of the listed numbers.")


def load_pdf(pdf_path):
    documents = []
    reader = PdfReader(str(pdf_path))

    for page_number, page in enumerate(reader.pages, 1):
        page_text = page.extract_text() or ""
        if page_text.strip():
            documents.append(
                Document(
                    page_content=page_text,
                    metadata={
                        "source": pdf_path.name,
                        "page": page_number,
                    },
                )
            )

    return documents


def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=120,
    )
    chunks = splitter.split_documents(documents)
    print(f"Created {len(chunks)} text chunks.")
    return chunks


def create_vector_store(chunks, embeddings):
    # Remove the previous collection so rerunning the program does not duplicate chunks.
    old_db = Chroma(
        collection_name=COLLECTION,
        embedding_function=embeddings,
        persist_directory=DB_FOLDER,
    )
    old_db.delete_collection()

    db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION,
        collection_metadata={"hnsw:space": "cosine"},
        persist_directory=DB_FOLDER,
    )
    print("Document embeddings saved in ChromaDB.")
    return db


def create_chat_chain(llm):
    prompt = PromptTemplate.from_template(
        """You are a helpful document chatbot.
Use the conversation history to understand follow-up questions.
Answer using only the document context provided below.
If the answer is not present in the context, say that the document
does not provide the information. Do not invent facts.

Conversation history:
{chat_history}

Document context:
{context}

Current question: {question}

Answer:"""
    )
    return prompt | llm | StrOutputParser()


def chat_with_pdf(db, llm, pdf_name):
    memory = ConversationBufferMemory(
        memory_key="chat_history",
        input_key="question",
        output_key="answer",
        return_messages=False,
    )
    chat_chain = create_chat_chain(llm)

    print("\n========================================")
    print("          LOCAL DOCUMENT CHATBOT")
    print("========================================")
    print("Document:", pdf_name)
    print("Ask questions about your PDF.")
    print("Type 'exit' or 'quit' to stop.\n")

    while True:
        question = input("You: ").strip()

        if question.lower() in {"exit", "quit"}:
            print("\nAssistant: Goodbye!")
            break

        if not question:
            continue

        try:
            retrieved_docs = db.similarity_search(question, k=3)

            if not retrieved_docs:
                print("Assistant: I could not find relevant information.")
                continue

            context = "\n\n".join(
                f"Page {doc.metadata.get('page', 'unknown')}: {doc.page_content}"
                for doc in retrieved_docs
            )
            history = memory.load_memory_variables({})["chat_history"]

            answer = chat_chain.invoke({
                "chat_history": history,
                "context": context,
                "question": question,
            })

            print("\nAssistant:", answer)
            print("\nSources:")
            seen_sources = set()
            for doc in retrieved_docs:
                source = (
                    doc.metadata.get("source", pdf_name),
                    doc.metadata.get("page", "unknown"),
                )
                if source not in seen_sources:
                    print(f"- {source[0]}, page {source[1]}")
                    seen_sources.add(source)

            memory.save_context(
                {"question": question},
                {"answer": answer},
            )

        except Exception as error:
            print("\nError:", error)
            print("Check that Ollama is running and the required models are installed.")

    print("\nConversation history was maintained for this session.")
    print(f"Saved turns in memory: {len(memory.chat_memory.messages) // 2}")


def main():
    print("=== W6D5: Document Chatbot with LangChain ===")
    pdf_path = choose_pdf()
    if pdf_path is None:
        return

    print("\nReading PDF...")
    documents = load_pdf(pdf_path)
    if not documents:
        print("No readable text found. Scanned PDFs may need OCR first.")
        return

    chunks = split_documents(documents)
    if not chunks:
        print("No text chunks were created.")
        return

    print("\nLoading local embedding model...")
    embeddings = OllamaEmbeddings(model=EMBED_MODEL)
    db = create_vector_store(chunks, embeddings)

    print("Loading local chat model...")
    llm = ChatOllama(model=CHAT_MODEL, temperature=0.2)

    chat_with_pdf(db, llm, pdf_path.name)


if __name__ == "__main__":
    main()
