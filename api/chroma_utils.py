import logging
import os
import random
import re
import threading
import time

from pathlib import Path
from typing import Callable, List, Optional

from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    UnstructuredHTMLLoader,
)

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

# ============================================================
# 1. ENVIRONMENT CONFIGURATION
# ============================================================

load_dotenv()

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
CHROMA_DB_PATH = BASE_DIR / "chroma_db"

COLLECTION_NAME = os.getenv(
    "CHROMA_COLLECTION_NAME",
    "rag_documents",
).strip()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "gemini-embedding-001",
).strip()

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))

MAX_EMBEDDING_RETRIES = int(os.getenv("EMBEDDING_MAX_RETRIES", "5"))

RETRY_BASE_DELAY = float(os.getenv("EMBEDDING_RETRY_DELAY", "2"))

EMBEDDING_BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH_SIZE", "10"))

EMBEDDING_BATCH_DELAY = float(os.getenv("EMBEDDING_BATCH_DELAY", "2"))

# Protect embedding calls and Chroma write operations.
embedding_lock = threading.RLock()
chroma_write_lock = threading.RLock()


def validate_configuration():
    """Validate environment configuration."""

    if not GOOGLE_API_KEY:
        raise EnvironmentError(
            "GOOGLE_API_KEY not found. Configure it in your .env file."
        )

    if not COLLECTION_NAME:
        raise ValueError("CHROMA_COLLECTION_NAME cannot be empty.")

    if not EMBEDDING_MODEL:
        raise ValueError("EMBEDDING_MODEL cannot be empty.")

    if CHUNK_SIZE <= 0:
        raise ValueError("CHUNK_SIZE must be greater than zero.")

    if CHUNK_OVERLAP < 0 or CHUNK_OVERLAP >= CHUNK_SIZE:
        raise ValueError(
            "CHUNK_OVERLAP must be non-negative and smaller than CHUNK_SIZE."
        )

    if MAX_EMBEDDING_RETRIES <= 0:
        raise ValueError("EMBEDDING_MAX_RETRIES must be greater than zero.")

    if RETRY_BASE_DELAY < 0:
        raise ValueError("EMBEDDING_RETRY_DELAY cannot be negative.")

    if EMBEDDING_BATCH_SIZE <= 0:
        raise ValueError("EMBEDDING_BATCH_SIZE must be greater than zero.")

    if EMBEDDING_BATCH_DELAY < 0:
        raise ValueError("EMBEDDING_BATCH_DELAY cannot be negative.")


validate_configuration()


# ============================================================
# 2. EMBEDDING CONFIGURATION
# ============================================================


class RetryGoogleEmbeddings(Embeddings):
    """
    Gemini embedding wrapper with retry handling
    for temporary API and network failures.
    """

    def __init__(
        self,
        model: str,
        google_api_key: str,
        max_retries: int = MAX_EMBEDDING_RETRIES,
    ):
        if max_retries <= 0:
            raise ValueError("max_retries must be greater than zero.")

        self.client = GoogleGenerativeAIEmbeddings(
            model=model,
            google_api_key=google_api_key,
        )

        self.max_retries = max_retries

    @staticmethod
    def _is_retryable_error(error: Exception) -> bool:
        message = str(error).lower()

        retryable_terms = [
            "429",
            "resource exhausted",
            "rate limit",
            "500",
            "502",
            "503",
            "504",
            "internal",
            "temporarily unavailable",
            "timeout",
            "timed out",
            "connection reset",
            "connection error",
        ]

        return any(term in message for term in retryable_terms)

    @staticmethod
    def _get_server_retry_delay(error: Exception) -> float:
        message = str(error)

        patterns = [
            r"retry in\s+(\d+(?:\.\d+)?)s",
            r"retryDelay['\"]?\s*:\s*['\"](\d+(?:\.\d+)?)s",
        ]

        delays = []

        for pattern in patterns:
            matches = re.findall(
                pattern,
                message,
                re.IGNORECASE,
            )

            delays.extend(float(value) for value in matches)

        return max(delays, default=0.0)

    def _run_with_retry(
        self,
        operation: Callable,
        operation_name: str,
    ):
        for attempt in range(
            1,
            self.max_retries + 1,
        ):

            try:
                with embedding_lock:
                    return operation()

            except Exception as error:

                retryable = self._is_retryable_error(error)

                if attempt >= self.max_retries or not retryable:
                    logger.exception(
                        "Embedding operation failed | " "Operation: %s | Attempt: %d",
                        operation_name,
                        attempt,
                    )
                    raise

                exponential_delay = RETRY_BASE_DELAY * (2 ** (attempt - 1))

                server_delay = self._get_server_retry_delay(error)

                delay = max(
                    exponential_delay,
                    server_delay,
                )

                delay += random.uniform(0, 1)

                logger.warning(
                    "Temporary embedding failure | "
                    "Operation: %s | Attempt: %d/%d | "
                    "Retrying in %.2f seconds",
                    operation_name,
                    attempt,
                    self.max_retries,
                    delay,
                )

                time.sleep(delay)

        raise RuntimeError("Embedding retry limit exceeded.")

    def embed_documents(
        self,
        texts: List[str],
    ) -> List[List[float]]:

        if not texts:
            return []

        return self._run_with_retry(
            lambda: self.client.embed_documents(texts),
            "embed_documents",
        )

    def embed_query(
        self,
        text: str,
    ) -> List[float]:

        if not text or not text.strip():
            raise ValueError("Query text cannot be empty.")

        return self._run_with_retry(
            lambda: self.client.embed_query(text),
            "embed_query",
        )


embedding_function = RetryGoogleEmbeddings(
    model=EMBEDDING_MODEL,
    google_api_key=GOOGLE_API_KEY,
)


# ============================================================
# 3. CHROMADB INITIALIZATION
# ============================================================

CHROMA_DB_PATH.mkdir(
    parents=True,
    exist_ok=True,
)

vectorstore = Chroma(
    collection_name=COLLECTION_NAME,
    persist_directory=str(CHROMA_DB_PATH),
    embedding_function=embedding_function,
)


# ============================================================
# 4. TEXT SPLITTER
# ============================================================


def get_text_splitter(
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
):
    size = chunk_size if chunk_size is not None else CHUNK_SIZE

    overlap = chunk_overlap if chunk_overlap is not None else CHUNK_OVERLAP

    if size <= 0:
        raise ValueError("Chunk size must be greater than zero.")

    if overlap < 0 or overlap >= size:
        raise ValueError(
            "Chunk overlap must be non-negative " "and smaller than chunk size."
        )

    return RecursiveCharacterTextSplitter(
        chunk_size=size,
        chunk_overlap=overlap,
        length_function=len,
        separators=[
            "\n\n",
            "\n",
            ". ",
            " ",
            "",
        ],
    )


# ============================================================
# 5. DOCUMENT LOADING
# ============================================================


def load_document(
    file_path: str,
) -> List[Document]:
    """Load supported document formats."""

    path = Path(file_path).expanduser()

    if not path.exists():
        raise FileNotFoundError(f"Document not found: {path}")

    if not path.is_file():
        raise ValueError(f"Provided path is not a file: {path}")

    extension = path.suffix.lower()

    loaders = {
        ".pdf": PyPDFLoader,
        ".docx": Docx2txtLoader,
        ".html": UnstructuredHTMLLoader,
    }

    loader_class = loaders.get(extension)

    if loader_class is None:
        raise ValueError(f"Unsupported file format: {extension}")

    loader = loader_class(str(path))
    documents = loader.load()

    if not documents:
        raise ValueError("No content could be extracted from the document.")

    # Normalize PDF page numbers to one-based numbering.
    for document in documents:

        if "page" in document.metadata:

            try:
                document.metadata["page"] = int(document.metadata["page"]) + 1

            except (TypeError, ValueError):
                logger.warning(
                    "Could not normalize page number: %s",
                    document.metadata.get("page"),
                )

    usable_documents = [
        document
        for document in documents
        if document.page_content and document.page_content.strip()
    ]

    if not usable_documents:
        raise ValueError("The document contains no extractable text.")

    logger.info(
        "Document loaded | Filename: %s | Pages: %d",
        path.name,
        len(usable_documents),
    )

    return usable_documents


# ============================================================
# 6. DOCUMENT CHUNKING
# ============================================================


def load_and_split_document(
    file_path: str,
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
) -> List[Document]:
    """Load and split a document into text chunks."""

    documents = load_document(file_path)

    splitter = get_text_splitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    chunks = splitter.split_documents(documents)

    chunks = [
        chunk for chunk in chunks if chunk.page_content and chunk.page_content.strip()
    ]

    if not chunks:
        raise ValueError("Document splitting generated no usable chunks.")

    logger.info(
        "Document split completed | " "File: %s | Pages: %d | Chunks: %d",
        file_path,
        len(documents),
        len(chunks),
    )

    return chunks


# ============================================================
# 7. DOCUMENT INDEXING
# ============================================================


def index_document_to_chroma(
    file_path: str,
    file_id: int,
    original_filename: Optional[str] = None,
) -> bool:
    """
    Load, split, and index a document into ChromaDB.

    Deterministic chunk IDs help avoid creating duplicate
    chunk records when indexing is retried.
    """

    if not isinstance(file_id, int) or isinstance(file_id, bool) or file_id <= 0:
        logger.error(
            "Invalid file_id supplied for indexing: %s",
            file_id,
        )
        return False

    try:
        chunks = load_and_split_document(file_path)

        source_filename = original_filename or Path(file_path).name

        for index, chunk in enumerate(chunks):

            chunk.metadata.update(
                {
                    "file_id": file_id,
                    "source": source_filename,
                    "chunk_index": index,
                }
            )

        total_chunks = len(chunks)

        total_batches = (
            total_chunks + EMBEDDING_BATCH_SIZE - 1
        ) // EMBEDDING_BATCH_SIZE

        logger.info(
            "Starting document indexing | "
            "File ID: %s | Chunks: %d | "
            "Batch size: %d | Batches: %d",
            file_id,
            total_chunks,
            EMBEDDING_BATCH_SIZE,
            total_batches,
        )

        for batch_number, start in enumerate(
            range(
                0,
                total_chunks,
                EMBEDDING_BATCH_SIZE,
            ),
            start=1,
        ):

            end = min(
                start + EMBEDDING_BATCH_SIZE,
                total_chunks,
            )

            batch = chunks[start:end]

            batch_ids = [
                f"document_{file_id}_chunk_{index}" for index in range(start, end)
            ]

            logger.info(
                "Indexing batch %d/%d | " "File ID: %s | Chunk range: %d-%d",
                batch_number,
                total_batches,
                file_id,
                start,
                end - 1,
            )

            with chroma_write_lock:
                vectorstore.add_documents(
                    documents=batch,
                    ids=batch_ids,
                )

            logger.info(
                "Batch indexed successfully | " "File ID: %s | Batch: %d/%d",
                file_id,
                batch_number,
                total_batches,
            )

            if batch_number < total_batches and EMBEDDING_BATCH_DELAY > 0:
                time.sleep(EMBEDDING_BATCH_DELAY)

        logger.info(
            "Document indexed successfully | "
            "File ID: %s | Filename: %s | Chunks: %d",
            file_id,
            source_filename,
            total_chunks,
        )

        return True

    except Exception:

        logger.exception(
            "Document indexing failed | File ID: %s",
            file_id,
        )

        # Attempt to remove partially indexed chunks.
        try:
            delete_doc_from_chroma(file_id)

            logger.warning(
                "Rollback attempted for File ID: %s",
                file_id,
            )

        except Exception:
            logger.exception(
                "Rollback failed | File ID: %s",
                file_id,
            )

        return False


# ============================================================
# 8. DELETE DOCUMENT FROM CHROMADB
# ============================================================


def delete_doc_from_chroma(
    file_id: int,
) -> bool:
    """Delete all chunks belonging to a document."""

    if not isinstance(file_id, int) or isinstance(file_id, bool) or file_id <= 0:
        logger.error(
            "Invalid file_id supplied for deletion: %s",
            file_id,
        )
        return False

    try:
        with chroma_write_lock:

            existing_documents = vectorstore.get(
                where={"file_id": file_id},
                include=["metadatas"],
            )

            document_ids = existing_documents.get(
                "ids",
                [],
            )

            if not document_ids:
                logger.warning(
                    "No chunks found for File ID: %s",
                    file_id,
                )
                return False

            vectorstore.delete(
                ids=document_ids,
            )

        logger.info(
            "Document deleted from ChromaDB | " "File ID: %s | Chunks deleted: %d",
            file_id,
            len(document_ids),
        )

        return True

    except Exception:

        logger.exception(
            "Document deletion failed | File ID: %s",
            file_id,
        )

        return False


# ============================================================
# 9. DOCUMENT CHUNK COUNT
# ============================================================


def get_document_chunk_count(
    file_id: int,
) -> int:
    """Return the number of indexed chunks for a document."""

    if not isinstance(file_id, int) or isinstance(file_id, bool) or file_id <= 0:
        return 0

    try:
        result = vectorstore.get(
            where={"file_id": file_id},
            include=["metadatas"],
        )

        return len(result.get("ids", []))

    except Exception:

        logger.exception(
            "Could not retrieve chunk count | File ID: %s",
            file_id,
        )

        return 0
