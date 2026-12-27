
import sqlite3
import pytest

from contextlib import contextmanager
from app.memory import database


@pytest.fixture
def test_db(monkeypatch, tmp_path):
    """Use an isolated temporary SQLite database for every test."""

    test_db_path = tmp_path / "test_assistant.db"

    monkeypatch.setattr(database, "DATABASE_PATH", test_db_path)

    database.initialize_database()

    return test_db_path


def test_initialize_database_creates_tables(test_db):
    with database.get_db_connection() as connection:
        rows = connection.execute(
            """
            SELECT name FROM sqlite_master
            WHERE type = 'table'
            """
        ).fetchall()

    table_names = {row["name"] for row in rows}

    assert "conversations" in table_names
    assert "messages" in table_names
    assert "semantic_memories" in table_names


def test_create_conversation(test_db):
    conversation_id = database.create_conversation("Test Conversation")

    assert isinstance(conversation_id, int)
    assert conversation_id > 0
    assert database.conversation_exists(conversation_id)


def test_create_conversation_default_title(test_db):
    conversation_id = database.create_conversation()

    with database.get_db_connection() as connection:
        row = connection.execute(
            "SELECT title FROM conversations WHERE id = ?",
            (conversation_id,),
        ).fetchone()

    assert row["title"] == "New Conversation"


def test_save_user_message(test_db):
    conversation_id = database.create_conversation()

    database.save_message(
        conversation_id,
        "user",
        "Hello assistant",
    )

    history = database.get_conversation_history(conversation_id)

    assert len(history) == 1
    assert history[0]["role"] == "user"
    assert history[0]["content"] == "Hello assistant"


def test_save_assistant_message(test_db):
    conversation_id = database.create_conversation()

    database.save_message(
        conversation_id,
        "assistant",
        "Hello! How can I help?",
    )

    history = database.get_conversation_history(conversation_id)

    assert len(history) == 1
    assert history[0]["role"] == "assistant"


def test_conversation_history_is_ordered(test_db):
    conversation_id = database.create_conversation()

    database.save_message(conversation_id, "user", "First")
    database.save_message(conversation_id, "assistant", "Second")
    database.save_message(conversation_id, "user", "Third")

    history = database.get_conversation_history(conversation_id)

    assert [message["content"] for message in history] == [
        "First",
        "Second",
        "Third",
    ]


def test_conversation_history_contains_required_fields(test_db):
    conversation_id = database.create_conversation()

    database.save_message(conversation_id, "user", "Test message")

    message = database.get_conversation_history(conversation_id)[0]

    assert set(message.keys()) == {"role", "content", "created_at"}


def test_empty_conversation_history(test_db):
    conversation_id = database.create_conversation()

    assert database.get_conversation_history(conversation_id) == []


def test_conversation_exists_returns_false_for_unknown_id(test_db):
    assert database.conversation_exists(99999) is False


def test_messages_cannot_reference_unknown_conversation(test_db):
    with pytest.raises(sqlite3.IntegrityError):
        database.save_message(99999, "user", "Invalid message")


@pytest.mark.parametrize("invalid_role", ["system", "tool", "invalid"])
def test_invalid_message_role_is_rejected(test_db, invalid_role):
    conversation_id = database.create_conversation()

    with pytest.raises(sqlite3.IntegrityError):
        database.save_message(
            conversation_id,
            invalid_role,
            "This should fail",
        )


def test_conversation_deletion_cascades_to_messages(test_db):
    conversation_id = database.create_conversation()

    database.save_message(conversation_id, "user", "Test message")

    with database.get_db_connection() as connection:
        connection.execute(
            "DELETE FROM conversations WHERE id = ?",
            (conversation_id,),
        )

    assert database.conversation_exists(conversation_id) is False
    assert database.get_conversation_history(conversation_id) == []
