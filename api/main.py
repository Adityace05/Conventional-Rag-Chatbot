import hashlib
import logging
import os
import tempfile
import uuid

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
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".html"}

MAX_FILE_SIZE = 20 * 1024 * 1024

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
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
# 2. FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="Conventional RAG Chatbot API",
    description=(
        "Document-based conversational RAG API " "powered by Gemini and ChromaDB."
    ),
    version="2.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# 3. HELPER FUNCTIONS
# ============================================================


def get_safe_filename(filename: str) -> str:
    """
    Extract a safe filename without directory components.
    Handles both Windows and POSIX path separators.
    """

    filename = filename.replace("\\", "/")

    safe_name = Path(filename).name

    if not safe_name or safe_name in {".", ".."}:
        raise HTTPException(
            status_code=400,
            detail="Invalid filename.",
        )

    return safe_name


def calculate_file_hash(file_path: Path) -> str:

    hasher = hashlib.sha256()

    with file_path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            hasher.update(chunk)

    return hasher.hexdigest()


def validate_file(file: UploadFile) -> str:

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


async def save_uploaded_file(file: UploadFile) -> Path:

    suffix = Path(file.filename).suffix.lower()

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
                        detail="File size exceeds the 20 MB limit.",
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


# ============================================================
# 4. HEALTH CHECK
# ============================================================


@app.get("/")
def root():

    return {
        "message": "Conventional RAG Chatbot API is running.",
        "status": "healthy",
        "version": "2.1.0",
    }


@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "service": "conventional-rag-chatbot",
    }


# ============================================================
# 5. CHAT ENDPOINT
# ============================================================


@app.post("/chat", response_model=QueryResponse)
def chat(query_input: QueryInput):

    try:

        session_id = query_input.session_id or str(uuid.uuid4())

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

        answer = result["answer"]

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

        return QueryResponse(
            answer=answer,
            session_id=session_id,
            model=query_input.model,
            sources=sources,
            retrieved_chunks=retrieved_chunks,
        )

    except HTTPException:
        raise

    except Exception as error:

        logger.exception("Chat endpoint failed")

        raise HTTPException(
            status_code=500,
            detail=f"Failed to process query: {str(error)}",
        )


# ============================================================
# 6. DOCUMENT UPLOAD AND INDEXING
# ============================================================


@app.post(
    "/upload-doc",
    response_model=DocumentUploadResponse,
)
async def upload_and_index_document(
    file: UploadFile = File(...),
):

    original_filename = validate_file(file)

    temp_path: Optional[Path] = None

    file_id = None

    try:

        # ----------------------------------------------------
        # Save uploaded file
        # ----------------------------------------------------

        temp_path = await save_uploaded_file(file)

        file_hash = calculate_file_hash(temp_path)

        file_size = temp_path.stat().st_size

        # ----------------------------------------------------
        # Check duplicate document
        # ----------------------------------------------------

        existing_document = get_document_by_hash(file_hash)

        if existing_document:

            raise HTTPException(
                status_code=409,
                detail="This document has already been uploaded.",
            )

        # ----------------------------------------------------
        # Insert document record
        # ----------------------------------------------------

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
            "Document upload started | File ID: %s | Filename: %s",
            file_id,
            original_filename,
        )

        # ----------------------------------------------------
        # Index document using original filename metadata
        # ----------------------------------------------------

        success = index_document_to_chroma(
            file_path=str(temp_path),
            file_id=file_id,
            original_filename=original_filename,
        )

        if not success:

            update_document_status(
                file_id,
                "failed",
            )

            raise HTTPException(
                status_code=500,
                detail="Document indexing failed.",
            )

        # ----------------------------------------------------
        # Get actual indexed chunk count
        # ----------------------------------------------------

        total_chunks = get_document_chunk_count(file_id)

        if total_chunks == 0:

            delete_doc_from_chroma(file_id)

            update_document_status(
                file_id,
                "failed",
                total_chunks=0,
            )

            raise HTTPException(
                status_code=500,
                detail="Document indexing completed without storing any chunks.",
            )

        # ----------------------------------------------------
        # Update document status
        # ----------------------------------------------------

        update_document_status(
            file_id,
            "completed",
            total_chunks=total_chunks,
        )

        logger.info(
            "Document upload completed | " "File ID: %s | Filename: %s | Chunks: %d",
            file_id,
            original_filename,
            total_chunks,
        )

        # ----------------------------------------------------
        # Return upload response
        # ----------------------------------------------------

        return DocumentUploadResponse(
            message="Document uploaded and indexed successfully.",
            file_id=file_id,
            filename=original_filename,
            status="completed",
            total_chunks=total_chunks,
        )

    except HTTPException:
        raise

    except Exception as error:

        logger.exception(
            "Document upload failed | Filename: %s",
            original_filename,
        )

        if file_id is not None:

            try:

                update_document_status(
                    file_id,
                    "failed",
                )

            except Exception:

                logger.exception("Failed to update document status.")

        raise HTTPException(
            status_code=500,
            detail=f"Document upload failed: {str(error)}",
        )

    finally:

        if temp_path and temp_path.exists():

            temp_path.unlink(missing_ok=True)


# ============================================================
# 7. LIST DOCUMENTS
# ============================================================


@app.get(
    "/list-docs",
    response_model=list[DocumentInfo],
)
def get_documents():

    try:

        return list_documents()

    except Exception as error:

        logger.exception("Could not retrieve documents.")

        raise HTTPException(
            status_code=500,
            detail=f"Failed to retrieve documents: {str(error)}",
        )


# ============================================================
# 8. DELETE DOCUMENT
# ============================================================


@app.post("/delete-doc")
def delete_document(
    request: DeleteFileRequest,
):

    try:

        # ----------------------------------------------------
        # Delete from ChromaDB
        # ----------------------------------------------------

        deletion_success = delete_doc_from_chroma(request.file_id)

        if not deletion_success:

            raise HTTPException(
                status_code=404,
                detail=("Document chunks were not found " "in the vector database."),
            )

        # ----------------------------------------------------
        # Delete database record
        # ----------------------------------------------------

        database_success = delete_document_record(request.file_id)

        if not database_success:

            raise HTTPException(
                status_code=500,
                detail=(
                    "Document was removed from ChromaDB "
                    "but database deletion failed."
                ),
            )

        logger.info(
            "Document deleted successfully | File ID: %s",
            request.file_id,
        )

        return {
            "message": "Document deleted successfully.",
            "file_id": request.file_id,
        }

    except HTTPException:
        raise

    except Exception as error:

        logger.exception("Document deletion failed.")

        raise HTTPException(
            status_code=500,
            detail=f"Failed to delete document: {str(error)}",
        )


# ============================================================
# 9. APPLICATION STARTUP
# ============================================================


@app.on_event("startup")
def startup_event():

    logger.info("Conventional RAG Chatbot API started.")
