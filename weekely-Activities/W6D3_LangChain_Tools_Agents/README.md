# W6D3 — LangChain Tools & Agents

## Objective
Build and test a LangChain chain, conversation memory, and a ReAct-style agent with two tools using a local Ollama model.

## Included practical work
1. `PromptTemplate -> ChatOllama -> StrOutputParser`, tested with five questions.
2. `ConversationBufferMemory`, tested across five turns with follow-up recall.
3. Agent with two tools:
   - `web_search_stub`: returns simulated search content and does not access the live web.
   - `calculator`: evaluates basic arithmetic with a restricted AST parser, not Python `eval()`.
4. Three agent tasks exercise the tools.

## Setup
Python 3.10–3.12 recommended. Install Ollama and pull the local model.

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

Choose option `3` to focus on the tools and agent practical. Choose `4` to run all three sections.

## Concepts
- A LangChain chain connects prompt formatting, model inference, and output parsing.
- ConversationBufferMemory stores previous turns for the current session.
- A ReAct agent reasons about a request, selects a tool, observes its result, and prepares a final response.

## Evidence
Save genuine screenshots from your own run in `evidence/`:
- Chain output for five inputs.
- Five memory turns with recalled information.
- Agent output showing tool use and all three tasks.

The web-search tool is a stub, not live search. Do not add fabricated screenshots.

## Suggested Git commits
```bash
git add main.py requirements.txt
git commit -m "feat: implement LangChain tools and agent"

git add README.md .gitignore evidence/
git commit -m "docs: add W6D3 tools and agents evidence"
```
