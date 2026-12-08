import hashlib
import logging
import tempfile
import uuid

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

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

MAX_FILE_SIZE = 20 * 1024 * 1024

API_VERSION = "2.3.0"

logging.basicConfig(
    level=logging.INFO,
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


# ============================================================
# 2. APPLICATION LIFECYCLE
# ============================================================


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Conventional RAG Chatbot API starting.")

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
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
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
    """Validate the uploaded filename and extension."""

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
    """Save an uploaded file while enforcing the size limit."""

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
                        detail=("File size exceeds the 20 MB limit."),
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
) -> None:
    """Attempt to remove partially indexed chunks."""

    try:
        delete_doc_from_chroma(file_id)

    except Exception:
        logger.exception(
            "Failed to clean up ChromaDB chunks " "for document ID %s.",
            file_id,
        )


# ============================================================
# 5. HEALTH CHECK ENDPOINTS
# ============================================================


@app.get("/")
def root():
    return {
        "message": "Conventional RAG Chatbot API is running.",
        "status": "healthy",
        "version": API_VERSION,
    }


@app.get("/health")
def health_check():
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
    """Generate an answer using the conversational RAG pipeline."""

    session_id = query_input.session_id or str(uuid.uuid4())

    try:
        if not query_input.session_id:
            create_chat_session(session_id)

        chat_history = get_chat_history(session_id)

        result = execute_rag(
            question=query_input.question,
            chat_history=chat_history,
            model=query_input.model.value,
            retrieval_strategy=query_input.retrieval_strategy,
            top_k=query_input.top_k,
            metadata_filter=query_input.metadata_filter,
        )

        answer = result.get("answer")

        if not answer:
            raise RuntimeError("The RAG pipeline returned an empty answer.")

        sources = result.get("sources", [])
        retrieved_chunks = result.get(
            "retrieved_chunks",
            0,
        )

        insert_application_logs(
            session_id=session_id,
            user_query=query_input.question,
            gpt_response=answer,
            model=query_input.model.value,
        )

        logger.info(
            "Chat completed | Session: %s | " "Model: %s | Retrieved chunks: %d",
            session_id,
            query_input.model.value,
            retrieved_chunks,
        )

        return QueryResponse(
            answer=answer,
            session_id=session_id,
            model=query_input.model,
            sources=sources,
            retrieved_chunks=retrieved_chunks,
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
# 7. DOCUMENT UPLOAD AND INDEXING
# ============================================================


@app.post(
    "/upload-doc",
    response_model=DocumentUploadResponse,
)
async def upload_and_index_document(
    file: UploadFile = File(...),
):
    """Upload, validate, and index a document."""

    original_filename = validate_file(file)

    temp_path: Optional[Path] = None
    file_id: Optional[int] = None

    try:
        # Save uploaded file.
        temp_path = await save_uploaded_file(file)

        file_hash = calculate_file_hash(temp_path)
        file_size = temp_path.stat().st_size

        # Check for duplicate documents.
        existing_document = get_document_by_hash(file_hash)

        if existing_document:
            raise HTTPException(
                status_code=409,
                detail=("This document has already been uploaded."),
            )

        # Create database record.
        file_id = insert_document_record(
            filename=original_filename,
            file_hash=file_hash,
            file_size=file_size,
        )

        update_document_status(
            file_id,
            "processing",
        )

        logger.info(
            "Document processing started | " "ID: %s | Filename: %s | Size: %d bytes",
            file_id,
            original_filename,
            file_size,
        )

        # Index document in ChromaDB.
        indexing_success = index_document_to_chroma(
            file_path=str(temp_path),
            file_id=file_id,
            original_filename=original_filename,
        )

        if not indexing_success:
            raise RuntimeError("Document indexing failed.")

        # Verify indexed chunks.
        total_chunks = get_document_chunk_count(file_id)

        if total_chunks <= 0:
            raise RuntimeError(
                "Document indexing completed without " "storing any chunks."
            )

        # Mark indexing as completed.
        update_document_status(
            file_id,
            "completed",
            total_chunks=total_chunks,
        )

        logger.info(
            "Document indexed successfully | " "ID: %s | Chunks: %d",
            file_id,
            total_chunks,
        )

        return DocumentUploadResponse(
            message=("Document uploaded and indexed successfully."),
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
                    "Could not update failed document status " "| ID: %s",
                    file_id,
                )

        raise HTTPException(
            status_code=500,
            detail=("Document upload or indexing failed. " "Please try again."),
        )

    finally:
        if temp_path and temp_path.exists():
            temp_path.unlink(missing_ok=True)


# ============================================================
# 8. LIST DOCUMENTS
# ============================================================


@app.get(
    "/list-docs",
    response_model=list[DocumentInfo],
)
def get_documents():
    """Return the list of uploaded documents."""

    try:
        return list_documents()

    except Exception:
        logger.exception("Could not retrieve uploaded documents.")

        raise HTTPException(
            status_code=500,
            detail="Failed to retrieve documents.",
        )


# ============================================================
# 9. DELETE DOCUMENT
# ============================================================


@app.post("/delete-doc")
def delete_document(
    request: DeleteFileRequest,
):
    """Delete a document and its indexed chunks."""

    file_id = request.file_id

    try:
        document = get_document_by_id(file_id)

        if not document:
            raise HTTPException(
                status_code=404,
                detail="Document not found.",
            )

        # Remove indexed chunks.
        chunks_deleted = delete_doc_from_chroma(file_id)

        # A failed or partially processed document may
        # have no chunks.
        if not chunks_deleted and document.get("total_chunks", 0) > 0:
            raise HTTPException(
                status_code=500,
                detail=(
                    "Could not delete document chunks " "from the vector database."
                ),
            )

        # Remove document database record.
        database_success = delete_document_record(file_id)

        if not database_success:
            raise HTTPException(
                status_code=500,
                detail=("Could not delete the document " "database record."),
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
