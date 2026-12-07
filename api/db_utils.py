import sqlite3
import logging

from pathlib import Path
from contextlib import contextmanager
from typing import Optional, List, Dict, Any

# ============================================================
# 1. DATABASE CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DB_NAME = BASE_DIR / "rag_app.db"

logger = logging.getLogger(__name__)


# ============================================================
# 2. DATABASE CONNECTION
# ============================================================


@contextmanager
def get_db_connection():

    conn = sqlite3.connect(DB_NAME, timeout=30)
    conn.row_factory = sqlite3.Row

    try:
        conn.execute("PRAGMA foreign_keys = ON")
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

        # Migrate existing database if file_size is missing.
        columns = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(document_store)").fetchall()
        }

        if "file_size" not in columns:
            conn.execute("""
                ALTER TABLE document_store
                ADD COLUMN file_size INTEGER DEFAULT 0
            """)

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

    logger.info("Database initialized successfully.")


# ============================================================
# 4. CHAT SESSION MANAGEMENT
# ============================================================


def create_chat_session(session_id: str, title: str = "New Conversation"):

    with get_db_connection() as conn:

        conn.execute(
            """
            INSERT OR IGNORE INTO chat_sessions (
                session_id, title
            )
            VALUES (?, ?)
            """,
            (session_id, title),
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


def get_chat_session(session_id: str) -> Optional[Dict[str, Any]]:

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


def delete_chat_session(session_id: str) -> bool:

    with get_db_connection() as conn:

        cursor = conn.execute(
            """
            DELETE FROM chat_sessions
            WHERE session_id = ?
            """,
            (session_id,),
        )

        return cursor.rowcount > 0


def update_chat_session_title(session_id: str, title: str):

    with get_db_connection() as conn:

        conn.execute(
            """
            UPDATE chat_sessions
            SET title = ?,
                updated_at = CURRENT_TIMESTAMP
            WHERE session_id = ?
            """,
            (title, session_id),
        )


# ============================================================
# 5. CONVERSATION MANAGEMENT
# ============================================================


def insert_application_logs(
    session_id: str, user_query: str, gpt_response: str, model: str
):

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
            (session_id, user_query, gpt_response, model),
        )

        conn.execute(
            """
            UPDATE chat_sessions
            SET updated_at = CURRENT_TIMESTAMP
            WHERE session_id = ?
            """,
            (session_id,),
        )


def get_chat_history(session_id: str, limit: int = 20) -> List[Dict[str, str]]:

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


def get_session_message_count(session_id: str) -> int:

    with get_db_connection() as conn:

        row = conn.execute(
            """
            SELECT COUNT(*) AS total
            FROM application_logs
            WHERE session_id = ?
            """,
            (session_id,),
        ).fetchone()

    return row["total"]


# ============================================================
# 6. DOCUMENT MANAGEMENT
# ============================================================


def insert_document_record(
    filename: str, file_hash: Optional[str] = None, file_size: int = 0
) -> int:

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
            (filename, file_hash, file_size),
        )

        return cursor.lastrowid


def update_document_status(
    file_id: int, status: str, total_chunks: Optional[int] = None
):

    allowed_statuses = {
        "processing",
        "completed",
        "failed",
    }

    if status not in allowed_statuses:
        raise ValueError("Invalid document status.")

    with get_db_connection() as conn:

        if total_chunks is None:

            conn.execute(
                """
                UPDATE document_store
                SET status = ?
                WHERE id = ?
                """,
                (status, file_id),
            )

        else:

            conn.execute(
                """
                UPDATE document_store
                SET status = ?,
                    total_chunks = ?
                WHERE id = ?
                """,
                (status, total_chunks, file_id),
            )


def delete_document_record(file_id: int) -> bool:

    with get_db_connection() as conn:

        cursor = conn.execute(
            """
            DELETE FROM document_store
            WHERE id = ?
            """,
            (file_id,),
        )

        return cursor.rowcount > 0


def get_document_by_id(file_id: int) -> Optional[Dict[str, Any]]:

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


def get_document_by_hash(file_hash: str) -> Optional[Dict[str, Any]]:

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
    return get_all_documents()


# ============================================================
# 7. DATABASE INITIALIZATION
# ============================================================

initialize_database()
