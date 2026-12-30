from __future__ import annotations
import argparse
import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"
OLLAMA_URL = "http://localhost:11434"

MODELS = ["llama3.2:3b", "qwen2.5:3b"]

SYSTEM_PROMPT = (
    "You are a clear and accurate AI/ML learning assistant. "
    "Answer in beginner-friendly language with a short example when useful. "
    "Keep answers concise and do not invent facts."
)

QUESTIONS = [
    "What is a local large language model, and why might someone run one on a laptop?",
    "What is quantisation in an LLM, and what is one advantage and disadvantage?",
]


def api_request(path: str, payload: dict | None = None, timeout: int = 300):
    url = f"{OLLAMA_URL}{path}"
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data else {},
        method="POST" if data else "GET",
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Ollama API returned HTTP {exc.code}: {detail}") from exc
    except URLError as exc:
        raise RuntimeError(
            "Cannot connect to Ollama at localhost:11434. "
            "Open the Ollama app or run `ollama serve`."
        ) from exc


def list_models() -> set[str]:
    result = api_request("/api/tags")
    return {item.get("name", "") for item in result.get("models", [])}


def resolve_model(model: str, available: set[str]) -> str | None:
    if model in available:
        return model
    if ":" not in model and f"{model}:latest" in available:
        return f"{model}:latest"
    return None


def generate(model: str, question: str) -> dict:
    payload = {
        "model": model,
        "prompt": question,
        "system": SYSTEM_PROMPT,
        "stream": False,
        "options": {
            "temperature": 0.2,
            "num_ctx": 2048,
            "num_predict": 160,
        },
    }
    started = time.perf_counter()
    result = api_request("/api/generate", payload, timeout=600)
    elapsed = time.perf_counter() - started

    return {
        "model": model,
        "question": question,
        "response": result.get("response", "").strip(),
        "elapsed_seconds": round(elapsed, 4),
        "prompt_eval_count": result.get("prompt_eval_count"),
        "eval_count": result.get("eval_count"),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Compare llama3.2:3b and qwen2.5:3b using two identical questions."
    )
    args = parser.parse_args()

    OUTPUTS.mkdir(exist_ok=True)
    print("W7D4 — Ollama Local LLM Inference")
    available = list_models()

    resolved_models = []
    for requested in MODELS:
        found = resolve_model(requested, available)
        if not found:
            raise RuntimeError(
                f"Model {requested} is not installed. Run `ollama pull {requested}`."
            )
        resolved_models.append(found)

    print("Models being compared:")
    for model in resolved_models:
        print(f"  - {model}")

    rows = []
    for q_number, question in enumerate(QUESTIONS, start=1):
        print(f"\\n{'=' * 70}\\nQuestion {q_number}/2: {question}")
        for model in resolved_models:
            print(f"\\nModel: {model}")
            result = generate(model, question)
            rows.append({
                "question_id": q_number,
                "question": question,
                "model": model,
                "elapsed_seconds": result["elapsed_seconds"],
                "prompt_eval_count": result["prompt_eval_count"],
                "eval_count": result["eval_count"],
                "response": result["response"],
                "manual_quality_notes": "",
            })
            print(result["response"])
            print(f"Elapsed: {result['elapsed_seconds']:.2f}s")

    csv_path = OUTPUTS / "model_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    json_path = OUTPUTS / "model_comparison.json"
    json_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")

    summary = {
        "run_utc": datetime.now(timezone.utc).isoformat(),
        "ollama_url": OLLAMA_URL,
        "models_compared": resolved_models,
        "questions_per_model": len(QUESTIONS),
        "total_model_responses": len(rows),
        "note": "Compare correctness, clarity, completeness, and response time manually.",
    }
    (OUTPUTS / "run_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("\\n" + "=" * 70)
    print("Completed: 2 questions were asked to each of the 2 models.")
    print(f"CSV results: {csv_path}")
    print(f"JSON results: {json_path}")
    print(f"Run summary: {OUTPUTS / 'run_summary.json'}")
    print("Review answer quality and latency before writing your conclusion.")


if __name__ == "__main__":
    main()
