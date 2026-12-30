# W8D1 — Production RAG: Evaluation & Optimisation

This folder is a **deployment starter/overlay** for the existing AI Capstone Local Assistant. It provides a Docker build, Compose configuration, GitHub Actions pipeline, monitoring plan, and a minimal FastAPI reference implementation for smoke testing.

> Important: The original project source was not available when this starter ZIP was assembled. Do not overwrite your existing `app/` directory blindly. Merge the Docker/CI/docs files into your actual project, and keep your existing application modules. The included `app/main.py` is a small reference implementation, not a copy of your existing assistant orchestration or semantic-memory code.

## Files

- `Dockerfile`, `.dockerignore`: container build
- `docker-compose.yml`: local API container; connects to Ollama on the host
- `.github/workflows/ci.yml`: Ruff lint → pytest → GHCR image publish
- `docs/monitoring-strategy.md`: metrics, alert suggestions, re-index/retrain triggers
- `tests/test_api.py`: basic API smoke tests
- `.env.example`: non-secret defaults

## Integrate with your existing project

1. Copy `Dockerfile`, `.dockerignore`, `docker-compose.yml`, `.env.example`, and `docs/monitoring-strategy.md` into your project root.
2. Copy `.github/workflows/ci.yml` into your project workflow directory.
3. Keep your real `app/` and `tests/` code. Adapt the Dockerfile if your package layout or startup command differs.
4. Merge required runtime dependencies into your existing `requirements.txt`; do not replace it with this starter's minimal list.
5. Ensure the API exposes a health endpoint at `/health`, or update the Docker health check to your actual endpoint.
6. Ensure the workflow's lint/test commands match your repository.

## Run the reference implementation

Requires Docker and Ollama installed on the host. Pull the model on the host first:

```bash
ollama pull llama3.2:3b
cp .env.example .env
docker compose up --build
```

Verify:

```bash
curl http://localhost:8000/health
curl http://localhost:8000/ready
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message":"Explain RAG in one sentence."}'
```

Open API docs at `http://localhost:8000/docs`.

On Linux, Compose maps `host.docker.internal` to the host gateway. If Ollama listens only on loopback, configure Ollama to accept connections from the Docker bridge, and restrict access appropriately. Do not expose Ollama publicly.

## CI image publishing

The workflow publishes to GitHub Container Registry (GHCR) on pushes to `main` or `feat/**`, after lint and tests pass. Ensure the repository permits GitHub Actions to write packages. For a private package, configure package visibility/access after first publish.

## Local quality checks

```bash
pip install -r requirements.txt
ruff check app tests
pytest -q
docker build -t local-ai-assistant:w8d1 .
```

## Security

Never copy `.env`, database files, local vector indexes, virtual environments, or model weights into the Docker image. Review the Docker build context and Git diff before committing.
