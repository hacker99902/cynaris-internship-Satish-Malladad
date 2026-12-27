# W5D3 — ChromaDB: Vector Store Setup & Embedding Documents

A beginner-friendly exercise using ChromaDB and Ollama.

## Requirements
- Python 3.10+
- Ollama installed and running
- Internet for initial package/model downloads

## 1. Download Ollama models

```bash
ollama pull nomic-embed-text
ollama pull llama3.2:3b
```

## 2. Set up Python

```bash
python -m venv .venv
source .venv/bin/activate
```

Windows PowerShell:

```powershell
.venv\\Scripts\\Activate.ps1
```

Install packages:

```bash
pip install -r requirements.txt
```

## 3. Run

A sample `sample.pdf` is included. You can replace it with your own text-based PDF.

```bash
python main.py
```

The script:
1. Adds 20 sample documents to a ChromaDB collection.
2. Performs cosine similarity search.
3. Filters results using metadata.
4. Loads and embeds `sample.pdf`.
5. Retrieves up to three relevant PDF pages/chunks and sends their text to Ollama.

## 4. Evidence

Run the program and save a screenshot of the terminal output in `evidence/`, for example:

`evidence/w5d3_chromadb.png`

Only add a screenshot of your actual run.

## Notes
- ChromaDB data is stored locally in `chroma_db/`.
- The script recreates its two exercise collections each time it runs.
- The PDF loader extracts text from PDFs; scanned image-only PDFs may need OCR.
- Ollama must be running locally before execution.

## Suggested Git commits

```bash
git add main.py requirements.txt README.md sample.pdf evidence/
git commit -m "feat: add ChromaDB vector store and retrieval"
```
