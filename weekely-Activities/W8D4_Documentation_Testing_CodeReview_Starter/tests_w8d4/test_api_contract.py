
"""Optional smoke tests for the existing FastAPI app.

Assumptions:
- The project exposes `app.main:app`.
- GET /health exists.
- FastAPI docs are enabled at /docs.

If your actual application uses different import paths or health routes,
adapt these tests to the real app contract. These tests intentionally avoid
calling Ollama or any external service.
"""
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_endpoint_returns_success():
    response = client.get("/health")
    assert response.status_code == 200
    assert isinstance(response.json(), dict)


def test_openapi_schema_is_available():
    response = client.get("/openapi.json")
    assert response.status_code == 200
    schema = response.json()
    assert "paths" in schema
    assert isinstance(schema["paths"], dict)
