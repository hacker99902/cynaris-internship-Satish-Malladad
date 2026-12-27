# W5D1 — Running LLMs Locally with Ollama

A simple interactive AI assistant built using **Ollama and LangChain**.

## 1. Requirements
- Python 3.10+
- Ollama installed

## 2. Download the model

```bash
ollama pull llama3.2:3b
```

## 3. Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 4. Run

```bash
python main.py
```

Ask your own questions and interact with the local AI assistant. It remembers the conversation during the current session.

Type `exit` to quit.
