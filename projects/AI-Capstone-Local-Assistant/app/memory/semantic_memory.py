import json
import numpy as np
import ollama
from app.config import OLLAMA_BASE_URL
from app.memory.database import get_db_connection


EMBEDDING_MODEL = "nomic-embed-text"

ollama_client = ollama.Client(host=OLLAMA_BASE_URL)


def generate_embedding(text: str) -> list[float]:
    """
    Converts text into a numerical embedding.
    """

    result = ollama_client.embed(
        model=EMBEDDING_MODEL,
        input=text
    )

    return result["embeddings"][0]


def store_memory(
    content: str,
    conversation_id: int | None = None
) -> int:
    """
    Generates an embedding and stores the memory in SQLite.
    """

    embedding = generate_embedding(content)

    embedding_json = json.dumps(embedding)

    with get_db_connection() as connection:

        cursor = connection.execute(
            """
            INSERT INTO semantic_memories
            (content, embedding, source_conversation_id)
            VALUES (?, ?, ?)
            """,
            (content, embedding_json, conversation_id)
        )

        return cursor.lastrowid


def cosine_similarity(
    vector_a: list[float],
    vector_b: list[float]
) -> float:
    """
    Calculates cosine similarity between two vectors.
    """

    a = np.array(vector_a)
    b = np.array(vector_b)

    denominator = np.linalg.norm(a) * np.linalg.norm(b)

    if denominator == 0:
        return 0.0

    return float(np.dot(a, b) / denominator)


def search_memories(
    query: str,
    top_k: int = 3
) -> list[dict]:
    """
    Finds the most semantically similar stored memories.
    """

    query_embedding = generate_embedding(query)

    with get_db_connection() as connection:

        rows = connection.execute(
            """
            SELECT id, content, embedding, source_conversation_id
            FROM semantic_memories
            """
        ).fetchall()

    results = []

    for row in rows:

        stored_embedding = json.loads(row["embedding"])

        similarity = cosine_similarity(
            query_embedding,
            stored_embedding
        )

        results.append({
            "id": row["id"],
            "content": row["content"],
            "conversation_id": row["source_conversation_id"],
            "similarity": similarity
        })

    results.sort(
        key=lambda item: item["similarity"],
        reverse=True
    )

    return results[:top_k]
