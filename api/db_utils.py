import logging
import os
import sqlite3

from pathlib import Path
from contextlib import contextmanager
from typing import Optional, List, Dict, Any, Iterator

# ============================================================
# 1. DATABASE CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

# Handle missing or empty DATABASE_PATH correctly.
DATABASE_PATH_ENV = os.getenv("DATABASE_PATH", "").strip()

DB_NAME = (
    Path(DATABASE_PATH_ENV).expanduser()
    if DATABASE_PATH_ENV
    else BASE_DIR / "rag_app.db"
)

# Create the parent directory if it does not exist.
DB_NAME.parent.mkdir(parents=True, exist_ok=True)

logger = logging.getLogger(__name__)

DATABASE_TIMEOUT = float(os.getenv("DATABASE_TIMEOUT", "30"))

if DATABASE_TIMEOUT <= 0:
    raise ValueError("DATABASE_TIMEOUT must be greater than zero.")

if DB_NAME.exists() and DB_NAME.is_dir():
    raise ValueError(f"Database path points to a directory, not a file: {DB_NAME}")


# ============================================================
# 2. DATABASE CONNECTION
# ============================================================


@contextmanager
def get_db_connection() -> Iterator[sqlite3.Connection]:
    """
    Create a database connection and manage transactions.

    Automatically commits successful operations and rolls back
    transactions when an exception occurs.
    """

    conn = sqlite3.connect(
        str(DB_NAME),
        timeout=DATABASE_TIMEOUT,
    )

    conn.row_factory = sqlite3.Row

    try:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute(f"PRAGMA busy_timeout = {int(DATABASE_TIMEOUT * 1000)}")

        yield conn

        conn.commit()

    except Exception:
        conn.rollback()
        logger.exception("Database transaction failed.")
        raise

    finally:
        conn.close()


# ============================================================
# 3. DATABASE INITIALIZATION
# ============================================================


def initialize_database():
    """Create database tables and apply required migrations."""

    with get_db_connection() as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS chat_sessions (
                session_id TEXT PRIMARY KEY,
                title TEXT DEFAULT 'New Conversation',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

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

        # Schema migration for existing databases.
        document_columns = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(document_store)").fetchall()
        }

        if "file_size" not in document_columns:
            conn.execute("""
                ALTER TABLE document_store
                ADD COLUMN file_size INTEGER DEFAULT 0
            """)

        # Indexes for frequently queried columns.
        conn.execute("""
            CREATE INDEX IF NOT EXISTS
            idx_application_logs_session
            ON application_logs(session_id)
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS
            idx_application_logs_created
            ON application_logs(created_at)
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS
            idx_document_store_filename
            ON document_store(filename)
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS
            idx_document_store_status
            ON document_store(status)
        """)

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

    if not session_id or not session_id.strip():
        raise ValueError("session_id cannot be empty.")

    if not title or not title.strip():
        title = "New Conversation"

    with get_db_connection() as conn:

        conn.execute(
            """
            INSERT OR IGNORE INTO chat_sessions (
                session_id,
                title
            )
            VALUES (?, ?)
            """,
            (session_id, title.strip()),
        )

    return session_id


def get_all_chat_sessions() -> List[Dict[str, Any]]:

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

    if not title or not title.strip():
        raise ValueError("Session title cannot be empty.")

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
):
    """Save a user query and its assistant response."""

    if not session_id or not session_id.strip():
        raise ValueError("session_id cannot be empty.")

    if not user_query or not user_query.strip():
        raise ValueError("user_query cannot be empty.")

    if gpt_response is None:
        raise ValueError("gpt_response cannot be None.")

    with get_db_connection() as conn:

        conn.execute(
            """
            INSERT OR IGNORE INTO chat_sessions (session_id)
            VALUES (?)
            """,
            (session_id,),
        )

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
    Retrieve the latest conversation exchanges.

    limit represents the number of exchanges, not individual messages.
    """

    if limit <= 0:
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
    """Create a document record before indexing begins."""

    if not filename or not filename.strip():
        raise ValueError("filename cannot be empty.")

    if file_size < 0:
        raise ValueError("file_size cannot be negative.")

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

        return cursor.lastrowid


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

    if status not in allowed_statuses:
        raise ValueError("Invalid document status.")

    if file_id <= 0:
        raise ValueError("file_id must be positive.")

    if total_chunks is not None and total_chunks < 0:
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
            ORDER BY upload_timestamp DESC
        """).fetchall()

    return [dict(row) for row in rows]


def list_documents() -> List[Dict[str, Any]]:
    """Return all stored document records."""

    return get_all_documents()


# ============================================================
# 7. DATABASE INITIALIZATION
# ============================================================

initialize_database()
