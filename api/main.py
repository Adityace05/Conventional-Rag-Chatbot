import hashlib
import logging
import os
import sqlite3
import tempfile
import uuid

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool

from .pydantic_models import (
    QueryInput,
    QueryResponse,
    DocumentInfo,
    DeleteFileRequest,
    DocumentUploadResponse,
)

from .langchain_utils import execute_rag

from .db_utils import (
    create_chat_session,
    get_chat_history,
    insert_application_logs,
    list_documents,
    insert_document_record,
    update_document_status,
    delete_document_record,
    get_document_by_hash,
    get_document_by_id,
)

from .chroma_utils import (
    index_document_to_chroma,
    delete_doc_from_chroma,
    get_document_chunk_count,
)

# ============================================================
# 1. CONFIGURATION
# ============================================================

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

UPLOAD_DIR = BASE_DIR / "uploads"

UPLOAD_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

ALLOWED_EXTENSIONS = {
    ".pdf",
    ".docx",
    ".html",
}

MAX_FILE_SIZE = int(
    os.getenv(
        "MAX_FILE_SIZE",
        str(20 * 1024 * 1024),
    )
)

API_VERSION = "2.4.0"

# Configure allowed frontend origins.
CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "CORS_ORIGINS",
        "http://localhost:8501,http://127.0.0.1:8501",
    ).split(",")
    if origin.strip()
]

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format=("%(asctime)s | %(levelname)s | " "%(name)s | %(message)s"),
    handlers=[
        logging.FileHandler(
            BASE_DIR / "app.log",
            encoding="utf-8",
        ),
        logging.StreamHandler(),
    ],
)

logger = logging.getLogger(__name__)

if MAX_FILE_SIZE <= 0:
    raise ValueError("MAX_FILE_SIZE must be positive.")


# ============================================================
# 2. APPLICATION LIFECYCLE
# ============================================================


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application startup and shutdown."""

    logger.info("Conventional RAG Chatbot API starting.")

    logger.info(
        "Upload directory: %s",
        UPLOAD_DIR,
    )

    logger.info(
        "Maximum upload size: %d bytes",
        MAX_FILE_SIZE,
    )

    yield

    logger.info("Conventional RAG Chatbot API shutting down.")


# ============================================================
# 3. FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="Conventional RAG Chatbot API",
    description=(
        "Conversational Retrieval-Augmented Generation API "
        "powered by Gemini, LangChain, and ChromaDB."
    ),
    version=API_VERSION,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type", "Authorization"],
)


# ============================================================
# 4. HELPER FUNCTIONS
# ============================================================


def get_safe_filename(filename: str) -> str:
    """Remove directory components from an uploaded filename."""

    filename = filename.replace("\\", "/")

    safe_name = Path(filename).name

    if not safe_name or safe_name in {".", ".."}:
        raise HTTPException(
            status_code=400,
            detail="Invalid filename.",
        )

    return safe_name


def calculate_file_hash(file_path: Path) -> str:
    """Calculate the SHA-256 hash of a file."""

    hasher = hashlib.sha256()

    with file_path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            hasher.update(chunk)

    return hasher.hexdigest()


def validate_file(file: UploadFile) -> str:
    """Validate uploaded filename and extension."""

    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="Filename is required.",
        )

    filename = get_safe_filename(file.filename)

    extension = Path(filename).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:

        raise HTTPException(
            status_code=400,
            detail=(
                "Unsupported file type. Allowed types: "
                f"{', '.join(sorted(ALLOWED_EXTENSIONS))}"
            ),
        )

    return filename


async def save_uploaded_file(
    file: UploadFile,
) -> Path:
    """
    Save an uploaded file in chunks.

    Enforces the maximum upload size without
    loading the complete file into memory.
    """

    suffix = Path(file.filename or "").suffix.lower()

    temp_file = tempfile.NamedTemporaryFile(
        delete=False,
        suffix=suffix,
        dir=UPLOAD_DIR,
    )

    temp_path = Path(temp_file.name)

    total_size = 0

    try:

        with temp_file:

            while True:

                chunk = await file.read(1024 * 1024)

                if not chunk:
                    break

                total_size += len(chunk)

                if total_size > MAX_FILE_SIZE:

                    raise HTTPException(
                        status_code=413,
                        detail=(
                            f"File size exceeds the "
                            f"{MAX_FILE_SIZE // (1024 * 1024)} MB limit."
                        ),
                    )

                temp_file.write(chunk)

    except Exception:

        temp_path.unlink(missing_ok=True)

        raise

    finally:
        await file.close()

    if total_size == 0:

        temp_path.unlink(missing_ok=True)

        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty.",
        )

    return temp_path


def cleanup_document_chunks(
    file_id: int,
) -> bool:
    """Attempt to remove partially indexed ChromaDB chunks."""

    try:

        success = delete_doc_from_chroma(file_id)

        if not success:

            logger.warning(
                "ChromaDB cleanup could not be confirmed | " "Document ID: %s",
                file_id,
            )

        return success

    except Exception:

        logger.exception(
            "Failed to clean up ChromaDB chunks | " "Document ID: %s",
            file_id,
        )

        return False


# ============================================================
# 5. HEALTH CHECK ENDPOINTS
# ============================================================


@app.get("/")
def root():
    """Return basic API information."""

    return {
        "message": "Conventional RAG Chatbot API is running.",
        "status": "healthy",
        "version": API_VERSION,
    }


@app.get("/health")
def health_check():
    """Check API availability."""

    return {
        "status": "healthy",
        "service": "conventional-rag-chatbot",
        "version": API_VERSION,
    }


# ============================================================
# 6. CHAT ENDPOINT
# ============================================================


@app.post(
    "/chat",
    response_model=QueryResponse,
)
def chat(
    query_input: QueryInput,
):
    """
    Generate an answer using the conversational RAG pipeline.

    Workflow:
        1. Create or identify chat session.
        2. Retrieve conversation history.
        3. Execute the RAG pipeline.
        4. Save the conversation.
        5. Return the generated answer and sources.
    """

    session_id = query_input.session_id or str(uuid.uuid4())

    try:

        # ----------------------------------------------------
        # STEP 1: Create session if necessary
        # ----------------------------------------------------

        create_chat_session(session_id)

        # ----------------------------------------------------
        # STEP 2: Retrieve conversation history
        # ----------------------------------------------------

        chat_history = get_chat_history(
            session_id,
        )

        # ----------------------------------------------------
        # STEP 3: Execute RAG pipeline
        # ----------------------------------------------------

        result = execute_rag(
            question=query_input.question,
            chat_history=chat_history,
            model=query_input.model.value,
            retrieval_strategy=query_input.retrieval_strategy,
            top_k=query_input.top_k,
            metadata_filter=query_input.metadata_filter,
        )

        answer = result.get("answer")

        if not answer or not isinstance(answer, str):

            raise RuntimeError("The RAG pipeline returned an invalid answer.")

        sources = result.get(
            "sources",
            [],
        )

        retrieved_chunks = result.get(
            "retrieved_chunks",
            0,
        )

        # ----------------------------------------------------
        # STEP 4: Save conversation
        # ----------------------------------------------------

        insert_application_logs(
            session_id=session_id,
            user_query=query_input.question,
            gpt_response=answer,
            model=query_input.model.value,
        )

        # ----------------------------------------------------
        # STEP 5: Log successful execution
        # ----------------------------------------------------

        logger.info(
            "Chat completed | "
            "Session: %s | "
            "Model: %s | "
            "Strategy: %s | "
            "Retrieved chunks: %d",
            session_id,
            query_input.model.value,
            query_input.retrieval_strategy,
            retrieved_chunks,
        )

        # ----------------------------------------------------
        # STEP 6: Return structured response
        # ----------------------------------------------------

        return QueryResponse(
            answer=answer,
            session_id=session_id,
            model=query_input.model,
            sources=sources,
            retrieved_chunks=retrieved_chunks,
            retrieval_strategy=query_input.retrieval_strategy,
        )

    except HTTPException:
        raise

    except Exception:

        logger.exception(
            "Chat request failed | Session: %s",
            session_id,
        )

        raise HTTPException(
            status_code=500,
            detail=("Failed to process the chat request. " "Please try again."),
        )


# ============================================================
# 7. DOCUMENT PROCESSING
# ============================================================


def process_uploaded_document(
    temp_path: Path,
    original_filename: str,
) -> DocumentUploadResponse:
    """
    Process an uploaded document.

    This synchronous function is executed in a worker thread
    so indexing does not block the asynchronous event loop.
    """

    file_id: Optional[int] = None

    try:

        # ----------------------------------------------------
        # STEP 1: Calculate document metadata
        # ----------------------------------------------------

        file_hash = calculate_file_hash(temp_path)

        file_size = temp_path.stat().st_size

        # ----------------------------------------------------
        # STEP 2: Check duplicate documents
        # ----------------------------------------------------

        existing_document = get_document_by_hash(
            file_hash,
        )

        if existing_document:

            raise HTTPException(
                status_code=409,
                detail=("This document has already been uploaded."),
            )

        # ----------------------------------------------------
        # STEP 3: Create database record
        # ----------------------------------------------------

        try:

            file_id = insert_document_record(
                filename=original_filename,
                file_hash=file_hash,
                file_size=file_size,
            )

        except sqlite3.IntegrityError:

            # Another request may have uploaded the same
            # document after our initial duplicate check.
            existing_document = get_document_by_hash(
                file_hash,
            )

            if existing_document:

                raise HTTPException(
                    status_code=409,
                    detail=("This document has already been uploaded."),
                )

            raise

        logger.info(
            "Document processing started | " "ID: %s | Filename: %s | Size: %d bytes",
            file_id,
            original_filename,
            file_size,
        )

        # ----------------------------------------------------
        # STEP 4: Index document in ChromaDB
        # ----------------------------------------------------

        indexing_success = index_document_to_chroma(
            file_path=str(temp_path),
            file_id=file_id,
            original_filename=original_filename,
        )

        if not indexing_success:

            raise RuntimeError("Document indexing failed.")

        # ----------------------------------------------------
        # STEP 5: Verify indexed chunks
        # ----------------------------------------------------

        total_chunks = get_document_chunk_count(
            file_id,
        )

        if total_chunks <= 0:

            raise RuntimeError(
                "Document indexing completed without " "storing any chunks."
            )

        # ----------------------------------------------------
        # STEP 6: Update document status
        # ----------------------------------------------------

        status_updated = update_document_status(
            file_id,
            "completed",
            total_chunks=total_chunks,
        )

        if not status_updated:

            raise RuntimeError("Could not update document processing status.")

        logger.info(
            "Document indexed successfully | " "ID: %s | Chunks: %d",
            file_id,
            total_chunks,
        )

        return DocumentUploadResponse(
            message="Document uploaded and indexed successfully.",
            file_id=file_id,
            filename=original_filename,
            status="completed",
            total_chunks=total_chunks,
        )

    except HTTPException:
        raise

    except Exception:

        logger.exception(
            "Document upload failed | Filename: %s",
            original_filename,
        )

        if file_id is not None:

            cleanup_document_chunks(file_id)

            try:

                update_document_status(
                    file_id,
                    "failed",
                )

            except Exception:

                logger.exception(
                    "Could not update failed document status | " "ID: %s",
                    file_id,
                )

        raise HTTPException(
            status_code=500,
            detail=("Document upload or indexing failed. " "Please try again."),
        )


# ============================================================
# 8. DOCUMENT UPLOAD ENDPOINT
# ============================================================


@app.post(
    "/upload-doc",
    response_model=DocumentUploadResponse,
)
async def upload_and_index_document(
    file: UploadFile = File(...),
):
    """
    Upload and index a document.

    Workflow:
        1. Validate file extension.
        2. Save file temporarily.
        3. Calculate SHA-256 hash.
        4. Check duplicate documents.
        5. Create database record.
        6. Generate embeddings and index chunks.
        7. Verify indexing.
        8. Update document status.
    """

    original_filename = validate_file(file)

    temp_path: Optional[Path] = None

    try:

        # ----------------------------------------------------
        # STEP 1: Save uploaded file
        # ----------------------------------------------------

        temp_path = await save_uploaded_file(file)

        # ----------------------------------------------------
        # STEP 2: Process document in a worker thread
        # ----------------------------------------------------

        result = await run_in_threadpool(
            process_uploaded_document,
            temp_path,
            original_filename,
        )

        return result

    finally:

        if temp_path and temp_path.exists():

            temp_path.unlink(
                missing_ok=True,
            )


# ============================================================
# 9. LIST DOCUMENTS
# ============================================================


@app.get(
    "/list-docs",
    response_model=list[DocumentInfo],
)
def get_documents():
    """Return all uploaded document records."""

    try:

        documents = list_documents()

        return documents

    except Exception:

        logger.exception("Could not retrieve uploaded documents.")

        raise HTTPException(
            status_code=500,
            detail="Failed to retrieve documents.",
        )


# ============================================================
# 10. DELETE DOCUMENT
# ============================================================


@app.post("/delete-doc")
def delete_document(
    request: DeleteFileRequest,
):
    """
    Delete a document and its indexed chunks.

    Workflow:
        1. Verify document exists.
        2. Remove its ChromaDB chunks.
        3. Remove its SQLite record.
    """

    file_id = request.file_id

    try:

        # ----------------------------------------------------
        # STEP 1: Check database record
        # ----------------------------------------------------

        document = get_document_by_id(
            file_id,
        )

        if not document:

            raise HTTPException(
                status_code=404,
                detail="Document not found.",
            )

        # ----------------------------------------------------
        # STEP 2: Delete vector database chunks
        # ----------------------------------------------------

        chunks_deleted = delete_doc_from_chroma(
            file_id,
        )

        expected_chunks = document.get(
            "total_chunks",
            0,
        )

        if not chunks_deleted and expected_chunks > 0:

            raise HTTPException(
                status_code=500,
                detail=(
                    "Could not delete document chunks " "from the vector database."
                ),
            )

        # ----------------------------------------------------
        # STEP 3: Delete SQLite record
        # ----------------------------------------------------

        database_success = delete_document_record(
            file_id,
        )

        if not database_success:

            logger.error(
                "ChromaDB chunks deleted but SQLite record "
                "could not be removed | ID: %s",
                file_id,
            )

            raise HTTPException(
                status_code=500,
                detail=(
                    "Vector data was deleted, but the "
                    "document database record could not be removed."
                ),
            )

        logger.info(
            "Document deleted successfully | ID: %s",
            file_id,
        )

        return {
            "message": "Document deleted successfully.",
            "file_id": file_id,
        }

    except HTTPException:
        raise

    except Exception:

        logger.exception(
            "Document deletion failed | ID: %s",
            file_id,
        )

        raise HTTPException(
            status_code=500,
            detail="Failed to delete the document.",
        )
