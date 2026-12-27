
import json
import pytest

from app.memory import database, semantic_memory


@pytest.fixture
def test_db(monkeypatch, tmp_path):
    """Use a temporary SQLite database."""

    test_db_path = tmp_path / "test_assistant.db"

    monkeypatch.setattr(database, "DATABASE_PATH", test_db_path)

    database.initialize_database()

    return test_db_path


@pytest.fixture
def mock_embeddings(monkeypatch):
    """Replace Ollama embedding generation with predictable vectors."""

    embeddings = {
        "Python programming": [1.0, 0.0, 0.0],
        "Machine learning": [0.0, 1.0, 0.0],
        "Python": [0.9, 0.1, 0.0],
        "Database systems": [0.0, 0.0, 1.0],
        "Query": [1.0, 0.0, 0.0],
    }

    def fake_generate_embedding(text):
        return embeddings[text]

    monkeypatch.setattr(
        semantic_memory,
        "generate_embedding",
        fake_generate_embedding,
    )

    return embeddings


def test_generate_embedding(monkeypatch):
    class FakeOllamaClient:
        def embed(self, model, input):
            assert model == semantic_memory.EMBEDDING_MODEL
            assert input == "Hello"

            return {"embeddings": [[0.1, 0.2, 0.3]]}

    monkeypatch.setattr(
        semantic_memory,
        "ollama_client",
        FakeOllamaClient(),
    )

    result = semantic_memory.generate_embedding("Hello")

    assert result == [0.1, 0.2, 0.3]


def test_store_memory(test_db, mock_embeddings):
    memory_id = semantic_memory.store_memory("Python programming")

    assert isinstance(memory_id, int)
    assert memory_id > 0

    with database.get_db_connection() as connection:
        row = connection.execute(
            "SELECT * FROM semantic_memories WHERE id = ?",
            (memory_id,),
        ).fetchone()

    assert row["content"] == "Python programming"
    assert json.loads(row["embedding"]) == [1.0, 0.0, 0.0]


def test_store_memory_with_conversation_id(test_db, mock_embeddings):
    conversation_id = database.create_conversation()

    memory_id = semantic_memory.store_memory(
        "Python programming",
        conversation_id,
    )

    with database.get_db_connection() as connection:
        row = connection.execute(
            "SELECT source_conversation_id FROM semantic_memories WHERE id = ?",
            (memory_id,),
        ).fetchone()

    assert row["source_conversation_id"] == conversation_id


def test_cosine_similarity_identical_vectors():
    result = semantic_memory.cosine_similarity(
        [1.0, 0.0],
        [1.0, 0.0],
    )

    assert result == pytest.approx(1.0)


def test_cosine_similarity_opposite_vectors():
    result = semantic_memory.cosine_similarity(
        [1.0, 0.0],
        [-1.0, 0.0],
    )

    assert result == pytest.approx(-1.0)


def test_cosine_similarity_perpendicular_vectors():
    result = semantic_memory.cosine_similarity(
        [1.0, 0.0],
        [0.0, 1.0],
    )

    assert result == pytest.approx(0.0)


def test_cosine_similarity_zero_vector():
    result = semantic_memory.cosine_similarity(
        [0.0, 0.0],
        [1.0, 0.0],
    )

    assert result == 0.0


def test_search_memories_returns_most_similar_first(
    test_db,
    mock_embeddings,
):
    semantic_memory.store_memory("Python programming")
    semantic_memory.store_memory("Machine learning")
    semantic_memory.store_memory("Database systems")

    results = semantic_memory.search_memories("Query")

    assert len(results) == 3
    assert results[0]["content"] == "Python programming"
    assert results[1]["content"] == "Machine learning"
    assert results[2]["content"] == "Database systems"


def test_search_memories_respects_top_k(test_db, mock_embeddings):
    semantic_memory.store_memory("Python programming")
    semantic_memory.store_memory("Machine learning")
    semantic_memory.store_memory("Database systems")

    results = semantic_memory.search_memories("Query", top_k=2)

    assert len(results) == 2


def test_search_memories_returns_expected_fields(test_db, mock_embeddings):
    conversation_id = database.create_conversation()

    semantic_memory.store_memory(
        "Python programming",
        conversation_id,
    )

    results = semantic_memory.search_memories("Query")

    assert set(results[0].keys()) == {
        "id",
        "content",
        "conversation_id",
        "similarity",
    }

    assert results[0]["conversation_id"] == conversation_id
    assert results[0]["similarity"] == pytest.approx(1.0)


def test_search_memories_empty_database(test_db, mock_embeddings):
    results = semantic_memory.search_memories("Query")

    assert results == []


def test_search_memories_default_top_k(test_db, mock_embeddings):
    for _ in range(5):
        semantic_memory.store_memory("Python programming")

    results = semantic_memory.search_memories("Query")

    assert len(results) == 3
