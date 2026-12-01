import os
import re
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


def _database_path() -> Path:
    configured_path = os.environ.get("NEXORA_MEMORY_DB")
    if configured_path:
        return Path(configured_path).expanduser()
    return Path.home() / ".nexora-ai" / "memory.sqlite3"


def _connect(database_path: Path | None = None) -> sqlite3.Connection:
    path = database_path or _database_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS conversation_messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
            content TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    connection.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_conversation_messages_session
        ON conversation_messages (session_id, id)
        """
    )
    return connection


@contextmanager
def _connection(database_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    connection = _connect(database_path)
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def get_recent_messages(
    session_id: str,
    limit: int = 20,
    database_path: Path | None = None,
) -> list[tuple[str, str]]:
    with _connection(database_path) as connection:
        rows = connection.execute(
            """
            SELECT role, content
            FROM conversation_messages
            WHERE session_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (session_id, limit),
        ).fetchall()
    return list(reversed(rows))


def search_memories(
    session_id: str,
    query: str,
    limit: int = 5,
    database_path: Path | None = None,
) -> list[tuple[str, str]]:
    terms = [term for term in re.findall(r"\w+", query.lower()) if len(term) >= 3]
    if not terms:
        return []

    predicates = ["content LIKE ?"] + ["content LIKE ?" for _ in terms[:8]]
    parameters = [session_id, f"%{query.strip()}%"]
    parameters.extend(f"%{term}%" for term in terms[:8])

    with _connection(database_path) as connection:
        rows = connection.execute(
            f"""
            SELECT role, content
            FROM conversation_messages
            WHERE session_id = ? AND ({' OR '.join(predicates)})
            ORDER BY id DESC
            LIMIT ?
            """,
            (*parameters, limit),
        ).fetchall()
    return rows


def save_conversation_turn(
    session_id: str,
    user_message: str,
    assistant_message: str,
    database_path: Path | None = None,
) -> None:
    with _connection(database_path) as connection:
        connection.executemany(
            """
            INSERT INTO conversation_messages (session_id, role, content)
            VALUES (?, ?, ?)
            """,
            [
                (session_id, "user", user_message),
                (session_id, "assistant", assistant_message),
            ],
        )


def clear_conversation(
    session_id: str,
    database_path: Path | None = None,
) -> None:
    with _connection(database_path) as connection:
        connection.execute(
            "DELETE FROM conversation_messages WHERE session_id = ?",
            (session_id,),
        )
