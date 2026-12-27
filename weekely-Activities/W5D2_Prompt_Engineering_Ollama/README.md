# W5D2 — Prompt Engineering & System Prompts with Ollama

A beginner-friendly prompt-engineering exercise using **Python, LangChain, and Ollama**. It runs prompt experiments against a local LLM and compares two local models using identical questions.

## What this project demonstrates

1. **System prompts:** Set the assistant's role, audience, tone, and response rules.
2. **Prompt styles:** Compare a basic prompt, a role-and-audience prompt, and a structured-output prompt.
3. **Five prompt tests:** Try five AI/ML learning questions with one consistent system prompt.
4. **Model comparison:** Ask the same three questions to `llama3.2:3b` and `qwen2.5:3b` with the same system prompt.

## Requirements

- Python 3.10+
- Ollama installed and running
- Internet access for initial package and model downloads

## 1. Download the models

```bash
ollama pull llama3.2:3b
ollama pull qwen2.5:3b
ollama list
```

## 2. Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

## 3. Install dependencies

```bash
pip install -r requirements.txt
```

## 4. Run the experiments

```bash
python prompt_lab.py
```

The script prints the prompt variations, five prompt-test responses, and the two-model comparison to the terminal.

## 5. How to evaluate prompt quality

Review the actual outputs and record:

- **Relevance:** Did the response answer the question?
- **Clarity:** Was the language suitable for the intended audience?
- **Structure:** Did it follow the requested format?
- **Accuracy:** Were the explanations correct?
- **Consistency:** Did the model follow the system prompt across different questions?

Use `prompt_comparison_notes.md` to record your observations after running the script. Do not fill in model results before testing.

## 6. Important notes

- The models run locally through Ollama; no cloud LLM API key is needed.
- The same questions and system prompt are used for both models in the model comparison.
- Prompt experiments are illustrative; judge the actual outputs on your machine.
- Save a terminal screenshot after running the script as evidence.

## 7. Suggested Git commits

```bash
git add prompt_lab.py requirements.txt README.md .gitignore
git commit -m "feat: add prompt engineering experiments with ollama"
```

A second documentation/evidence commit can be made after recording actual observations:

```bash
git add prompt_comparison_notes.md
git commit -m "docs: record W5D2 prompt experiment observations"
```
