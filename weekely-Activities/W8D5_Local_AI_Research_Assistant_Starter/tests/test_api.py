
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_ask_rejects_invalid_payload():
    response = client.post("/ask", json={"question": "hi", "top_k": 4})
    assert response.status_code == 422
