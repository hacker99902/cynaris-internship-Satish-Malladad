# W6D2 — LangChain Memory & Conversation History

## Objective
Practice LangChain prompt chains, conversation memory, and a simple two-tool agent using local Ollama inference.

## Practical tasks
1. PromptTemplate -> ChatOllama -> StrOutputParser, tested with five inputs.
2. ConversationBufferMemory, tested across five turns including follow-up questions that recall earlier details.
3. ReAct-style agent with two tools (a simulated web-search stub and a calculator), tested with three tasks.

## Setup
Python 3.10–3.12 and Ollama are recommended.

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

Choose `2` to focus on the W6D2 memory exercise, or `4` to run all practical tasks.

## Key concepts
- `ConversationBufferMemory` stores previous user and assistant messages for the current program session.
- The prompt receives the saved history on each turn, allowing the model to answer follow-up questions.
- The web-search tool is a stub and returns simulated content; it does not access the internet.
- The calculator uses a restricted arithmetic parser and does not call Python `eval()`.

## Evidence
Capture real screenshots from your own execution in `evidence/`:
- Five-turn conversation showing recall of earlier details.
- Chain output for five inputs.
- Agent output for three tasks and tool use.

## Suggested Git commits
```bash
git add main.py requirements.txt
git commit -m "feat: implement LangChain conversation memory and agent"

git add README.md .gitignore evidence/
git commit -m "docs: add W6D2 memory setup guide and evidence"
```
