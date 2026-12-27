# W6D1 — LangChain Fundamentals: Chains & Prompts

## Objective
Build and test three LangChain fundamentals using local Ollama inference:
1. A chain: `PromptTemplate -> ChatOllama -> StrOutputParser` with five inputs.
2. Conversation history using `ConversationBufferMemory` across five turns.
3. A simple ReAct agent with two tools: a web-search stub and a calculator, tested with three tasks.

## Requirements
- Python 3.10–3.12 recommended
- Ollama installed and running
- `llama3.2:3b` pulled locally

## Setup (WSL / Linux)
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
ollama pull llama3.2:3b
```

## Run
```bash
python main.py
```

Choose:
- `1` for the five chain inputs
- `2` for five memory turns
- `3` for three agent tasks
- `4` to run all practical tasks

## Notes
- The chain uses LangChain's pipe-style runnable composition.
- ConversationBufferMemory stores the conversation and supplies previous turns to the prompt.
- The web search tool is intentionally a stub. It returns a clearly labelled simulated result and does not access the internet.
- The calculator accepts basic arithmetic only and does not use Python `eval()`.
- The agent uses the ReAct-style tool/action/observation loop.

## Suggested evidence
Capture genuine screenshots from your own run in `evidence/`:
1. Chain output for five inputs.
2. ConversationBufferMemory showing five turns and saved history.
3. Agent execution showing both tools and three tasks.

## Git commit suggestions
```bash
git add main.py requirements.txt
git commit -m "feat: add LangChain chain memory and agent"

git add README.md .gitignore evidence/
git commit -m "docs: add W6D1 setup guide and execution evidence"
```
