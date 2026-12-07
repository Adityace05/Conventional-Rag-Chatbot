import os
import logging
import time
import threading
import re

from pathlib import Path
from typing import List, Optional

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

BASE_DIR = Path(__file__).resolve().parent
CHROMA_DB_PATH = BASE_DIR / "chroma_db"

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "gemini-embedding-001",
)

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 1000))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 200))

COLLECTION_NAME = "rag_documents"

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    raise EnvironmentError("GOOGLE_API_KEY not found. Configure it in your .env file.")

MAX_EMBEDDING_RETRIES = int(os.getenv("EMBEDDING_MAX_RETRIES", 5))

RETRY_BASE_DELAY = float(os.getenv("EMBEDDING_RETRY_DELAY", 2))

EMBEDDING_BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH_SIZE", 10))

EMBEDDING_BATCH_DELAY = float(os.getenv("EMBEDDING_BATCH_DELAY", 2))


# ============================================================
# 2. LOGGING
# ============================================================

logger = logging.getLogger(__name__)

embedding_lock = threading.RLock()


# ============================================================
# 3. TEXT SPLITTER
# ============================================================


def get_text_splitter(
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
):
    size = chunk_size if chunk_size is not None else CHUNK_SIZE
    overlap = chunk_overlap if chunk_overlap is not None else CHUNK_OVERLAP

    if size <= 0:
        raise ValueError("CHUNK_SIZE must be positive.")

    if overlap < 0 or overlap >= size:
        raise ValueError(
            "CHUNK_OVERLAP must be non-negative and smaller than CHUNK_SIZE."
        )

    return RecursiveCharacterTextSplitter(
        chunk_size=size,
        chunk_overlap=overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )


# ============================================================
# 4. GEMINI EMBEDDINGS WITH RATE-LIMIT HANDLING
# ============================================================


class RetryGoogleEmbeddings(Embeddings):

    def __init__(
        self,
        model: str,
        google_api_key: str,
        max_retries: int = MAX_EMBEDDING_RETRIES,
    ):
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

        delays = []

        # Example: retry in 5.8s
        matches = re.findall(
            r"retry in\s+(\d+(?:\.\d+)?)s",
            message,
            re.IGNORECASE,
        )

        delays.extend(float(value) for value in matches)

        # Example: 'retryDelay': '56s'
        matches = re.findall(
            r"retryDelay['\"]?\s*:\s*['\"](\d+(?:\.\d+)?)s",
            message,
            re.IGNORECASE,
        )

        delays.extend(float(value) for value in matches)

        return max(delays, default=0.0)

    def _run_with_retry(self, operation, operation_name: str):

        for attempt in range(1, self.max_retries + 1):

            try:
                with embedding_lock:
                    return operation()

            except Exception as error:

                if attempt >= self.max_retries or not self._is_retryable_error(error):
                    logger.exception(
                        "Gemini embedding failed | Operation: %s | Attempt: %d",
                        operation_name,
                        attempt,
                    )
                    raise

                exponential_delay = RETRY_BASE_DELAY * (2 ** (attempt - 1))

                server_delay = self._get_server_retry_delay(error)

                delay = (
                    max(
                        exponential_delay,
                        server_delay,
                    )
                    + 1
                )

                logger.warning(
                    "Embedding API temporarily unavailable | "
                    "Operation: %s | Attempt: %d/%d | "
                    "Waiting %.1f seconds | Error: %s",
                    operation_name,
                    attempt,
                    self.max_retries,
                    delay,
                    error,
                )

                time.sleep(delay)

        raise RuntimeError("Gemini embedding retry limit exceeded.")

    def embed_documents(
        self,
        texts: List[str],
    ) -> List[List[float]]:

        return self._run_with_retry(
            lambda: self.client.embed_documents(texts),
            "embed_documents",
        )

    def embed_query(self, text: str) -> List[float]:

        return self._run_with_retry(
            lambda: self.client.embed_query(text),
            "embed_query",
        )


embedding_function = RetryGoogleEmbeddings(
    model=EMBEDDING_MODEL,
    google_api_key=GOOGLE_API_KEY,
)


# ============================================================
# 5. CHROMADB VECTOR DATABASE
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
# 6. DOCUMENT LOADER
# ============================================================


def load_document(file_path: str) -> List[Document]:

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"Document not found: {file_path}")

    extension = file_path.suffix.lower()

    if extension == ".pdf":
        loader = PyPDFLoader(str(file_path))

    elif extension == ".docx":
        loader = Docx2txtLoader(str(file_path))

    elif extension == ".html":
        loader = UnstructuredHTMLLoader(str(file_path))

    else:
        raise ValueError(f"Unsupported file format: {extension}")

    documents = loader.load()

    if not documents:
        raise ValueError("No content extracted from document.")

    # Convert PDF page numbers to one-based numbering.
    for document in documents:

        if "page" in document.metadata:

            try:
                document.metadata["page"] = int(document.metadata["page"]) + 1

            except (TypeError, ValueError):
                pass

    logger.info(
        "Document loaded | File: %s | Pages: %d",
        file_path.name,
        len(documents),
    )

    return documents


# ============================================================
# 7. DOCUMENT CHUNKING
# ============================================================


def load_and_split_document(
    file_path: str,
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
) -> List[Document]:

    documents = load_document(file_path)

    splitter = get_text_splitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    chunks = splitter.split_documents(documents)

    if not chunks:
        raise ValueError("Document splitting generated no chunks.")

    logger.info(
        "Document processed | File: %s | Pages: %d | Chunks: %d",
        file_path,
        len(documents),
        len(chunks),
    )

    return chunks


# ============================================================
# 8. BATCH-WISE DOCUMENT INDEXING
# ============================================================


def index_document_to_chroma(
    file_path: str,
    file_id: int,
    original_filename: Optional[str] = None,
) -> bool:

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

        batch_size = EMBEDDING_BATCH_SIZE

        if batch_size <= 0:
            raise ValueError("EMBEDDING_BATCH_SIZE must be positive.")

        total_batches = (total_chunks + batch_size - 1) // batch_size

        logger.info(
            "Starting batch indexing | File ID: %s | "
            "Total chunks: %d | Batch size: %d | Batches: %d",
            file_id,
            total_chunks,
            batch_size,
            total_batches,
        )

        for batch_number, start in enumerate(
            range(0, total_chunks, batch_size),
            start=1,
        ):

            end = min(
                start + batch_size,
                total_chunks,
            )

            batch = chunks[start:end]

            # Deterministic IDs prevent duplicate chunks
            # if an upload is retried after partial success.
            batch_ids = [
                f"document_{file_id}_chunk_{index}" for index in range(start, end)
            ]

            logger.info(
                "Indexing batch %d/%d | File ID: %s | " "Chunks: %d-%d",
                batch_number,
                total_batches,
                file_id,
                start,
                end - 1,
            )

            vectorstore.add_documents(
                documents=batch,
                ids=batch_ids,
            )

            logger.info(
                "Batch completed | File ID: %s | " "Batch: %d/%d",
                file_id,
                batch_number,
                total_batches,
            )

            if batch_number < total_batches:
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

        return False


# ============================================================
# 9. DELETE DOCUMENT FROM CHROMADB
# ============================================================


def delete_doc_from_chroma(file_id: int) -> bool:

    try:

        existing_documents = vectorstore.get(where={"file_id": file_id})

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

        vectorstore.delete(ids=document_ids)

        logger.info(
            "Document deleted | File ID: %s | Chunks: %d",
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
# 10. DOCUMENT CHUNK COUNT
# ============================================================


def get_document_chunk_count(file_id: int) -> int:

    try:

        result = vectorstore.get(
            where={"file_id": file_id},
            include=[],
        )

        return len(result.get("ids", []))

    except Exception:

        logger.exception(
            "Could not retrieve chunk count | File ID: %s",
            file_id,
        )

        return 0
