import sqlite3
from pathlib import Path
from contextlib import contextmanager


# Project root directory
BASE_DIR = Path(__file__).resolve().parents[2]

# Database location
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)

DATABASE_PATH = DATA_DIR / "assistant.db"


@contextmanager
def get_db_connection():
    """
    Creates and manages a SQLite database connection.
    Automatically closes the connection after use.
    """

    connection = sqlite3.connect(DATABASE_PATH)

    connection.execute("PRAGMA foreign_keys = ON")
    
    connection.row_factory = sqlite3.Row

    try:
        yield connection
        connection.commit()

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


def initialize_database():
    """
    Creates the required database tables if they do not exist.
    """

    with get_db_connection() as connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL DEFAULT 'New Conversation',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id INTEGER NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                content TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

                FOREIGN KEY (conversation_id)
                REFERENCES conversations(id)
                ON DELETE CASCADE
            )
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS semantic_memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                content TEXT NOT NULL,
                embedding TEXT NOT NULL,
                source_conversation_id INTEGER,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)


        connection.execute("""
            CREATE INDEX IF NOT EXISTS
            idx_messages_conversation
            ON messages(conversation_id, id)
        """)


def create_conversation(title: str = "New Conversation") -> int:
    """
    Creates a conversation and returns its ID.
    """

    with get_db_connection() as connection:

        cursor = connection.execute(
            "INSERT INTO conversations (title) VALUES (?)",
            (title,)
        )

        return cursor.lastrowid


def save_message(
    conversation_id: int,
    role: str,
    content: str
):
    """
    Saves a user or assistant message.
    """

    with get_db_connection() as connection:

        connection.execute(
            """
            INSERT INTO messages
            (conversation_id, role, content)
            VALUES (?, ?, ?)
            """,
            (conversation_id, role, content)
        )


def get_conversation_history(conversation_id: int):
    """
    Retrieves all messages belonging to a conversation.
    """

    with get_db_connection() as connection:

        rows = connection.execute(
            """
            SELECT role, content, created_at
            FROM messages
            WHERE conversation_id = ?
            ORDER BY id ASC
            """,
            (conversation_id,)
        ).fetchall()

        return [dict(row) for row in rows]

def conversation_exists(conversation_id: int) -> bool:
    with get_db_connection() as connection:
        row = connection.execute(
            "SELECT id FROM conversations WHERE id = ?",
            (conversation_id,)
        ).fetchone()

        return row is not None


def get_all_conversations():
    """
    Retrieves all conversations, ordered by most recently updated.
    Includes the timestamp of the latest message.
    """

    with get_db_connection() as connection:

        rows = connection.execute(
            """
            SELECT
                c.id,
                c.title,
                c.created_at,
                COALESCE(
                    MAX(m.created_at),
                    c.created_at
                ) AS updated_at
            FROM conversations c
            LEFT JOIN messages m
                ON c.id = m.conversation_id
            GROUP BY c.id
            ORDER BY updated_at DESC, c.id DESC
            """
        ).fetchall()

        return [dict(row) for row in rows]

def rename_conversation(conversation_id: int, new_title: str):
    """Rename an existing conversation."""

    with get_db_connection() as connection:
        cursor = connection.execute(
            """
            UPDATE conversations
            SET title = ?
            WHERE id = ?
            """,
            (new_title.strip(), conversation_id)
        )

        return cursor.rowcount > 0


def delete_conversation(conversation_id: int):
    """Delete a conversation and its associated messages."""

    with get_db_connection() as connection:
        cursor = connection.execute(
            "DELETE FROM conversations WHERE id = ?",
            (conversation_id,)
        )

        return cursor.rowcount > 0
