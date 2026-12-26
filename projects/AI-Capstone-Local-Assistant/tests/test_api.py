
import pytest

from fastapi.testclient import TestClient

from app import main
from app.memory import database


@pytest.fixture
def client(monkeypatch, tmp_path):
    """Create an isolated API test environment."""

    test_db_path = tmp_path / "test_assistant.db"

    monkeypatch.setattr(database, "DATABASE_PATH", test_db_path)

    database.initialize_database()

    async def fake_check_connection():
        return True

    async def fake_generate_response(message, history, memories):
        return f"Mock response to: {message}"

    def fake_store_memory(content, conversation_id=None):
        return 1

    def fake_search_memories(query, top_k=3):
        return []

    monkeypatch.setattr(
        main.ollama_client,
        "check_connection",
        fake_check_connection,
    )

    monkeypatch.setattr(
        main.ollama_client,
        "generate_response",
        fake_generate_response,
    )

    monkeypatch.setattr(main, "store_memory", fake_store_memory)
    monkeypatch.setattr(main, "search_memories", fake_search_memories)

    with TestClient(main.app) as test_client:
        yield test_client


def test_root_endpoint(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.json() == {
        "message": "Local AI Assistant API is running"
    }


def test_health_endpoint(client):
    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"
    assert data["ollama_connected"] is True
    assert "model" in data


def test_health_endpoint_when_ollama_disconnected(client, monkeypatch):
    async def fake_check_connection():
        return False

    monkeypatch.setattr(
        main.ollama_client,
        "check_connection",
        fake_check_connection,
    )

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "degraded"
    assert response.json()["ollama_connected"] is False


def test_chat_creates_new_conversation(client):
    response = client.post(
        "/chat",
        json={"message": "Hello assistant"},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["response"] == "Mock response to: Hello assistant"
    assert data["success"] is True
    assert data["conversation_id"] > 0
    assert "model" in data


def test_chat_saves_messages_to_database(client):
    response = client.post(
        "/chat",
        json={"message": "Remember Python"},
    )

    conversation_id = response.json()["conversation_id"]

    history = database.get_conversation_history(conversation_id)

    assert len(history) == 2
    assert history[0]["role"] == "user"
    assert history[0]["content"] == "Remember Python"
    assert history[1]["role"] == "assistant"


def test_chat_uses_existing_conversation(client):
    conversation_id = database.create_conversation("Existing conversation")

    response = client.post(
        "/chat",
        json={
            "message": "Continue our discussion",
            "conversation_id": conversation_id,
        },
    )

    assert response.status_code == 200
    assert response.json()["conversation_id"] == conversation_id


def test_chat_rejects_unknown_conversation(client):
    response = client.post(
        "/chat",
        json={
            "message": "Hello",
            "conversation_id": 99999,
        },
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Conversation not found"


def test_chat_rejects_empty_message(client):
    response = client.post(
        "/chat",
        json={"message": ""},
    )

    assert response.status_code == 422


def test_chat_rejects_missing_message(client):
    response = client.post(
        "/chat",
        json={},
    )

    assert response.status_code == 422


@pytest.mark.parametrize("conversation_id", [0, -1])
def test_chat_rejects_invalid_conversation_id(client, conversation_id):
    response = client.post(
        "/chat",
        json={
            "message": "Hello",
            "conversation_id": conversation_id,
        },
    )

    assert response.status_code == 422


def test_chat_returns_400_for_value_error(client, monkeypatch):
    def fake_search_memories(query, top_k=3):
        raise ValueError("Invalid embedding input")

    monkeypatch.setattr(main, "search_memories", fake_search_memories)

    response = client.post(
        "/chat",
        json={"message": "Hello"},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid embedding input"


def test_chat_returns_503_for_unexpected_error(client, monkeypatch):
    def fake_search_memories(query, top_k=3):
        raise RuntimeError("Unexpected test error")

    monkeypatch.setattr(main, "search_memories", fake_search_memories)

    response = client.post(
        "/chat",
        json={"message": "Hello"},
    )

    assert response.status_code == 503
    assert "Unable to generate response" in response.json()["detail"]
