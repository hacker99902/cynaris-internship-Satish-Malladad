# W7D4 — Ollama Local LLM Inference

## Scope
This lesson's practical tasks are local Ollama setup, Python API calls with a custom system prompt, five prompt tests, and a same-question comparison of `llama3.2:3b` and `qwen2.5:3b`. The lesson title mentions LlamaIndex + Ollama, but the listed practical tasks specifically assess Ollama inference and model comparison; this project follows those explicit tasks without adding an unrelated LlamaIndex RAG implementation.

## Requirements
- Windows with WSL2 (or Linux)
- Ollama installed and running
- Python 3.10+
- Models: `llama3.2:3b` and `qwen2.5:3b`

## 1. Install and start Ollama
Install Ollama from https://ollama.com/download, then open the Ollama app or run:
```bash
ollama serve
```
If Ollama is already running as a background service, do not start a second server.

Pull the required models:
```bash
ollama pull llama3.2:3b
ollama pull qwen2.5:3b
```

Check installed models:
```bash
ollama list
```

## 2. Run first local inference
```bash
ollama run llama3.2:3b
```
Ask a short question, then type `/bye` to exit.

## 3. Run the Python API tests
No third-party Python package is required; the script uses Python's standard library.
```bash
python main.py
```
The script:
- checks the local Ollama API and installed model tags;
- sends five prompts to `llama3.2:3b` with a custom system prompt;
- sends the same three comparison questions to both models;
- records response text and elapsed time.

If only the first five prompt tests are required at first:
```bash
python main.py --skip-comparison
```

## API details
Endpoint: `POST http://localhost:11434/api/generate`

The request sends:
- `model`
- `prompt`
- `system` (custom system prompt)
- `stream: false`
- `options.temperature: 0.2`

## Outputs
- `outputs/five_prompt_results.json` — five responses from llama3.2:3b.
- `outputs/model_comparison.csv` — six rows: three questions for each of two models.
- `outputs/model_comparison.json` — same comparison in JSON.
- `outputs/run_summary.json` — run metadata.

## Manual model comparison
Open `model_comparison.csv` and compare each pair of responses using:
1. Correctness — does the response answer the question accurately?
2. Clarity — is the explanation easy to understand?
3. Completeness — are important points missing?
4. Relevance — does it stay on topic?
5. Latency — how long did the response take?

Write your observations in `manual_quality_notes`. Do not assume one model is better based on speed alone; quality must be judged from the actual outputs.

## W7D4 self-review
- [ ] Ollama installed and running.
- [ ] `llama3.2:3b` pulled and first inference tested.
- [ ] `qwen2.5:3b` pulled.
- [ ] Python script successfully called the Ollama API.
- [ ] Five custom-system-prompt tests completed.
- [ ] Same three questions run against both models.
- [ ] Responses compared for correctness, clarity, completeness, relevance and latency.
- [ ] Genuine terminal screenshots saved in `evidence/`.
- [ ] Two CIA Full Stack Mentor Mode interactions completed and logged.

## Viva preparation
- Model parameters are settings learned during training; prompt parameters/instructions are inputs that guide a particular response. Generation options such as temperature are runtime settings, not learned model weights.
- Local LLMs can improve data control, offline availability and predictable local usage, but require local compute and model storage.
- Quantisation reduces numerical precision/weight storage to lower memory and compute requirements; it can reduce response quality depending on method and bit width.
