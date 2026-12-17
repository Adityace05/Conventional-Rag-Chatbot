import logging
import os
import sqlite3

from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

# ============================================================
# 1. DATABASE CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATABASE_PATH_ENV = os.getenv("DATABASE_PATH", "").strip()

DB_NAME = (
    Path(DATABASE_PATH_ENV).expanduser()
    if DATABASE_PATH_ENV
    else BASE_DIR / "rag_app.db"
)

DB_NAME.parent.mkdir(parents=True, exist_ok=True)

logger = logging.getLogger(__name__)

DATABASE_TIMEOUT = float(os.getenv("DATABASE_TIMEOUT", "30"))

if DATABASE_TIMEOUT <= 0:
    raise ValueError("DATABASE_TIMEOUT must be greater than zero.")

if DB_NAME.exists() and DB_NAME.is_dir():
    raise ValueError(f"Database path points to a directory: {DB_NAME}")

BUSY_TIMEOUT_MS = int(DATABASE_TIMEOUT * 1000)


# ============================================================
# 2. DATABASE CONNECTION MANAGEMENT
# ============================================================


@contextmanager
def get_db_connection() -> Iterator[sqlite3.Connection]:
    """
    Create and manage a SQLite database connection.

    Features:
    - Configurable connection timeout.
    - Foreign key enforcement.
    - WAL-compatible connection settings.
    - Automatic transaction commit.
    - Automatic rollback on failure.
    - Guaranteed connection closure.
    """

    conn = None

    try:
        conn = sqlite3.connect(
            str(DB_NAME),
            timeout=DATABASE_TIMEOUT,
        )

        conn.row_factory = sqlite3.Row

        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS}")
        conn.execute("PRAGMA synchronous = NORMAL")

        yield conn

        conn.commit()

    except Exception:
        if conn is not None:
            conn.rollback()

        logger.exception("Database transaction failed.")
        raise

    finally:
        if conn is not None:
            conn.close()


# ============================================================
# 3. DATABASE INITIALIZATION
# ============================================================


def initialize_database() -> None:
    """
    Initialize database tables and indexes.

    Also applies lightweight schema migrations for
    previously created databases.
    """

    with get_db_connection() as conn:

        # WAL improves read/write concurrency.
        conn.execute("PRAGMA journal_mode = WAL")

        # ----------------------------------------------------
        # Chat sessions
        # ----------------------------------------------------

        conn.execute("""
            CREATE TABLE IF NOT EXISTS chat_sessions (
                session_id TEXT PRIMARY KEY,
                title TEXT DEFAULT 'New Conversation',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # ----------------------------------------------------
        # Conversation logs
        # ----------------------------------------------------

        conn.execute("""
            CREATE TABLE IF NOT EXISTS application_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                user_query TEXT NOT NULL,
                gpt_response TEXT NOT NULL,
                model TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

                FOREIGN KEY(session_id)
                REFERENCES chat_sessions(session_id)
                ON DELETE CASCADE
            )
        """)

        # ----------------------------------------------------
        # Document records
        # ----------------------------------------------------

        conn.execute("""
            CREATE TABLE IF NOT EXISTS document_store (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                file_hash TEXT UNIQUE,
                file_size INTEGER DEFAULT 0,
                upload_timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                total_chunks INTEGER DEFAULT 0,
                status TEXT DEFAULT 'processing'
            )
        """)

        # ----------------------------------------------------
        # Schema migrations
        # ----------------------------------------------------

        document_columns = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(document_store)").fetchall()
        }

        if "file_size" not in document_columns:
            conn.execute("""
                ALTER TABLE document_store
                ADD COLUMN file_size INTEGER DEFAULT 0
            """)

        # ----------------------------------------------------
        # Database indexes
        # ----------------------------------------------------

        indexes = [
            """
            CREATE INDEX IF NOT EXISTS
            idx_application_logs_session
            ON application_logs(session_id)
            """,
            """
            CREATE INDEX IF NOT EXISTS
            idx_application_logs_created
            ON application_logs(created_at)
            """,
            """
            CREATE INDEX IF NOT EXISTS
            idx_document_store_filename
            ON document_store(filename)
            """,
            """
            CREATE INDEX IF NOT EXISTS
            idx_document_store_status
            ON document_store(status)
            """,
        ]

        for index_query in indexes:
            conn.execute(index_query)

    logger.info(
        "Database initialized successfully | Path: %s",
        DB_NAME,
    )


# ============================================================
# 4. CHAT SESSION MANAGEMENT
# ============================================================


def create_chat_session(
    session_id: str,
    title: str = "New Conversation",
) -> str:
    """Create a new chat session if it does not already exist."""

    if not isinstance(session_id, str) or not session_id.strip():
        raise ValueError("session_id cannot be empty.")

    if not isinstance(title, str) or not title.strip():
        title = "New Conversation"

    session_id = session_id.strip()
    title = title.strip()

    with get_db_connection() as conn:

        conn.execute(
            """
            INSERT OR IGNORE INTO chat_sessions (
                session_id,
                title
            )
            VALUES (?, ?)
            """,
            (session_id, title),
        )

    return session_id


def get_all_chat_sessions() -> List[Dict[str, Any]]:
    """Retrieve all chat sessions, newest activity first."""

    with get_db_connection() as conn:

        rows = conn.execute("""
            SELECT *
            FROM chat_sessions
            ORDER BY updated_at DESC
        """).fetchall()

    return [dict(row) for row in rows]


def get_chat_session(
    session_id: str,
) -> Optional[Dict[str, Any]]:
    """Retrieve a particular chat session."""

    if not session_id:
        return None

    with get_db_connection() as conn:

        row = conn.execute(
            """
            SELECT *
            FROM chat_sessions
            WHERE session_id = ?
            """,
            (session_id,),
        ).fetchone()

    return dict(row) if row else None


def delete_chat_session(
    session_id: str,
) -> bool:
    """Delete a chat session and its associated conversation logs."""

    if not session_id:
        return False

    with get_db_connection() as conn:

        cursor = conn.execute(
            """
            DELETE FROM chat_sessions
            WHERE session_id = ?
            """,
            (session_id,),
        )

        return cursor.rowcount > 0


def update_chat_session_title(
    session_id: str,
    title: str,
) -> bool:
    """Update a chat session's title."""

    if not isinstance(title, str) or not title.strip():
        raise ValueError("Session title cannot be empty.")

    if not session_id:
        return False

    with get_db_connection() as conn:

        cursor = conn.execute(
            """
            UPDATE chat_sessions
            SET title = ?,
                updated_at = CURRENT_TIMESTAMP
            WHERE session_id = ?
            """,
            (title.strip(), session_id),
        )

        return cursor.rowcount > 0


# ============================================================
# 5. CONVERSATION MANAGEMENT
# ============================================================


def insert_application_logs(
    session_id: str,
    user_query: str,
    gpt_response: str,
    model: str,
) -> None:
    """
    Save a user query and its corresponding AI response.

    The session and conversation log are handled
    in a single database transaction.
    """

    if not isinstance(session_id, str) or not session_id.strip():
        raise ValueError("session_id cannot be empty.")

    if not isinstance(user_query, str) or not user_query.strip():
        raise ValueError("user_query cannot be empty.")

    if not isinstance(gpt_response, str):
        raise ValueError("gpt_response must be a string.")

    if not gpt_response.strip():
        raise ValueError("gpt_response cannot be empty.")

    session_id = session_id.strip()

    with get_db_connection() as conn:

        # Create session if it does not exist.
        conn.execute(
            """
            INSERT OR IGNORE INTO chat_sessions (session_id)
            VALUES (?)
            """,
            (session_id,),
        )

        # Store conversation exchange.
        conn.execute(
            """
            INSERT INTO application_logs (
                session_id,
                user_query,
                gpt_response,
                model
            )
            VALUES (?, ?, ?, ?)
            """,
            (
                session_id,
                user_query,
                gpt_response,
                model,
            ),
        )

        # Update session activity.
        conn.execute(
            """
            UPDATE chat_sessions
            SET updated_at = CURRENT_TIMESTAMP
            WHERE session_id = ?
            """,
            (session_id,),
        )


def get_chat_history(
    session_id: str,
    limit: int = 20,
) -> List[Dict[str, str]]:
    """
    Retrieve recent conversation exchanges.

    limit represents the number of exchanges,
    not the number of individual messages.

    Results are returned in chronological order.
    """

    if not isinstance(limit, int) or isinstance(limit, bool):
        raise ValueError("limit must be an integer.")

    if limit <= 0:
        return []

    if not session_id:
        return []

    with get_db_connection() as conn:

        rows = conn.execute(
            """
            SELECT user_query, gpt_response
            FROM application_logs
            WHERE session_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (session_id, limit),
        ).fetchall()

    # Reverse newest-first database results.
    # The LLM receives conversation history chronologically.
    rows = list(reversed(rows))

    messages = []

    for row in rows:

        messages.extend(
            [
                {
                    "role": "human",
                    "content": row["user_query"],
                },
                {
                    "role": "ai",
                    "content": row["gpt_response"],
                },
            ]
        )

    return messages


def get_session_message_count(
    session_id: str,
) -> int:
    """Return the number of conversation exchanges in a session."""

    if not session_id:
        return 0

    with get_db_connection() as conn:

        row = conn.execute(
            """
            SELECT COUNT(*) AS total
            FROM application_logs
            WHERE session_id = ?
            """,
            (session_id,),
        ).fetchone()

    return int(row["total"])


# ============================================================
# 6. DOCUMENT MANAGEMENT
# ============================================================


def insert_document_record(
    filename: str,
    file_hash: Optional[str] = None,
    file_size: int = 0,
) -> int:
    """
    Create a document record before vector indexing begins.

    file_hash is unique and helps prevent duplicate uploads.
    """

    if not isinstance(filename, str) or not filename.strip():
        raise ValueError("filename cannot be empty.")

    if not isinstance(file_size, int) or isinstance(file_size, bool):
        raise ValueError("file_size must be an integer.")

    if file_size < 0:
        raise ValueError("file_size cannot be negative.")

    if file_hash is not None:
        if not isinstance(file_hash, str) or not file_hash.strip():
            raise ValueError("file_hash must be a non-empty string.")

    with get_db_connection() as conn:

        cursor = conn.execute(
            """
            INSERT INTO document_store (
                filename,
                file_hash,
                file_size,
                status
            )
            VALUES (?, ?, ?, 'processing')
            """,
            (
                filename.strip(),
                file_hash,
                file_size,
            ),
        )

        file_id = cursor.lastrowid

        if file_id is None:
            raise RuntimeError("Failed to create document record.")

        return int(file_id)


def update_document_status(
    file_id: int,
    status: str,
    total_chunks: Optional[int] = None,
) -> bool:
    """Update document processing status and chunk count."""

    allowed_statuses = {
        "processing",
        "completed",
        "failed",
    }

    if not isinstance(file_id, int) or isinstance(file_id, bool):
        raise ValueError("file_id must be an integer.")

    if file_id <= 0:
        raise ValueError("file_id must be positive.")

    if status not in allowed_statuses:
        raise ValueError("Invalid document status.")

    if total_chunks is not None:

        if not isinstance(total_chunks, int) or isinstance(total_chunks, bool):
            raise ValueError("total_chunks must be an integer.")

        if total_chunks < 0:
            raise ValueError("total_chunks cannot be negative.")

    with get_db_connection() as conn:

        if total_chunks is None:

            cursor = conn.execute(
                """
                UPDATE document_store
                SET status = ?
                WHERE id = ?
                """,
                (status, file_id),
            )

        else:

            cursor = conn.execute(
                """
                UPDATE document_store
                SET status = ?,
                    total_chunks = ?
                WHERE id = ?
                """,
                (
                    status,
                    total_chunks,
                    file_id,
                ),
            )

        return cursor.rowcount > 0


def delete_document_record(
    file_id: int,
) -> bool:
    """Delete a document's database record."""

    if not isinstance(file_id, int) or isinstance(file_id, bool):
        raise ValueError("file_id must be an integer.")

    if file_id <= 0:
        return False

    with get_db_connection() as conn:

        cursor = conn.execute(
            """
            DELETE FROM document_store
            WHERE id = ?
            """,
            (file_id,),
        )

        return cursor.rowcount > 0


def get_document_by_id(
    file_id: int,
) -> Optional[Dict[str, Any]]:
    """Retrieve a document using its database ID."""

    if not isinstance(file_id, int) or isinstance(file_id, bool):
        return None

    with get_db_connection() as conn:

        row = conn.execute(
            """
            SELECT *
            FROM document_store
            WHERE id = ?
            """,
            (file_id,),
        ).fetchone()

    return dict(row) if row else None


def get_document_by_hash(
    file_hash: str,
) -> Optional[Dict[str, Any]]:
    """Retrieve a document using its SHA-256 hash."""

    if not file_hash:
        return None

    with get_db_connection() as conn:

        row = conn.execute(
            """
            SELECT *
            FROM document_store
            WHERE file_hash = ?
            """,
            (file_hash,),
        ).fetchone()

    return dict(row) if row else None


def get_all_documents() -> List[Dict[str, Any]]:
    """Retrieve all uploaded document records."""

    with get_db_connection() as conn:

        rows = conn.execute("""
            SELECT
                id,
                filename,
                file_hash,
                file_size,
                upload_timestamp,
                total_chunks,
                status
            FROM document_store
            ORDER BY upload_timestamp DESC, id DESC
        """).fetchall()

    return [dict(row) for row in rows]


def list_documents() -> List[Dict[str, Any]]:
    """Return all stored document records."""

    return get_all_documents()


# ============================================================
# 7. INITIALIZE DATABASE
# ============================================================

initialize_database()
