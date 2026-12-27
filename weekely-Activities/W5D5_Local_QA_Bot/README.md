# W5D5 — Local Q&A Bot: Ollama + ChromaDB

A beginner-friendly PDF chatbot. Select a PDF, split it into chunks, store embeddings in ChromaDB, retrieve relevant text, and ask questions using a local Ollama model.

## 1. Download models

```bash
ollama pull nomic-embed-text
ollama pull llama3.2:3b
ollama pull qwen2.5:3b
```

The Qwen model is only needed for the optional comparison.

## 2. Set up Python

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows PowerShell:

```powershell
.venv\\Scripts\\Activate.ps1
```

## 3. Add a PDF

Put your own text-based PDF in the `documents/` folder. A sample PDF is included.

## 4. Run

```bash
python main.py
```

Choose a PDF and ask your own questions. Type `exit` to finish. The bot retrieves the top three relevant chunks for each question and sends them with instructions to `llama3.2:3b`.

After the chat, choose `y` to compare `llama3.2:3b` and `qwen2.5:3b` on the same three questions and retrieved context. Review the actual answers and record your observations.

## 5. Evidence

Save actual screenshots in `evidence/`: PDF selection/chunk count, Q&A conversation, and model comparison if completed.

## Notes
- ChromaDB data is stored locally in `chroma_db/`.
- The exercise collection is recreated on each run.
- Scanned/image-only PDFs need OCR.
- Ollama must be running locally. No cloud API key is required.

## Suggested commits

```bash
git add main.py requirements.txt README.md documents/ evidence/ .gitignore
git commit -m "feat: build local PDF question answering bot"
git commit -m "test: add Q&A and model comparison evidence"
```
