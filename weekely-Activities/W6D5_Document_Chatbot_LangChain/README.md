# W6D5 — Document Chatbot with LangChain

## Objective
Build a local PDF chatbot using LangChain, ChromaDB, Ollama, and conversation memory.

## Features
- Select a PDF from the `documents/` folder.
- Extract text from each PDF page.
- Split text into overlapping chunks.
- Generate embeddings with Ollama's `nomic-embed-text`.
- Store and retrieve chunks using ChromaDB with cosine similarity.
- Retrieve the top 3 relevant chunks for each question.
- Generate grounded answers with `llama3.2:3b`.
- Maintain conversation history using `ConversationBufferMemory`.
- Display source PDF page references.

## Requirements
- Python 3.10–3.12 recommended
- Ollama installed and running
- `nomic-embed-text` and `llama3.2:3b` models

## Setup (WSL / Linux)
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

ollama pull nomic-embed-text
ollama pull llama3.2:3b
```

Put a text-based PDF in the `documents/` folder, then run:
```bash
python main.py
```

Select the PDF and ask questions interactively. Type `exit` to end the session.

## RAG flow
```text
PDF -> Extract page text -> Split into chunks
    -> Ollama embeddings -> ChromaDB

Question -> Retrieve top 3 chunks
         -> Prompt + conversation history + context
         -> Llama 3.2 -> Answer with source pages
```

## Notes
- The chatbot uses only the selected PDF as its answer context.
- If the answer is not in the retrieved context, the model is instructed to say so.
- Conversation memory lasts for the current program session.
- ChromaDB persistence is automatic; the collection is recreated on each run to avoid duplicate chunks.
- Scanned PDFs may need OCR before this program can extract their text.

## Evidence
Capture genuine screenshots from your own run in `evidence/`:
1. PDF selection and chunk count.
2. A question and answer with source page references.
3. A follow-up question demonstrating conversation history.

## Suggested Git commits
```bash
git add main.py requirements.txt
git commit -m "feat: build LangChain document chatbot with RAG"

git add README.md .gitignore documents/ evidence/
git commit -m "docs: add W6D5 document chatbot guide and evidence"
```
