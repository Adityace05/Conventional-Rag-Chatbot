import logging
import os

from typing import Any, Optional
from urllib.parse import urlsplit

import requests
import streamlit as st

from dotenv import load_dotenv

# ============================================================
# 1. CONFIGURATION
# ============================================================

load_dotenv()

logger = logging.getLogger(__name__)

API_BASE_URL = (
    os.getenv(
        "API_BASE_URL",
        "http://localhost:8000",
    )
    .strip()
    .rstrip("/")
)

API_CONNECT_TIMEOUT = int(os.getenv("API_CONNECT_TIMEOUT", "5"))

API_READ_TIMEOUT = int(os.getenv("API_READ_TIMEOUT", "180"))

REQUEST_TIMEOUT = (
    API_CONNECT_TIMEOUT,
    API_READ_TIMEOUT,
)

SUPPORTED_RETRIEVAL_STRATEGIES = {
    "similarity",
    "mmr",
    "similarity_score_threshold",
    "hybrid",
}

MIN_TOP_K = 1
MAX_TOP_K = 20


def validate_configuration() -> None:
    """Validate frontend API configuration."""

    if not API_BASE_URL:
        raise ValueError("API_BASE_URL cannot be empty.")

    parsed_url = urlsplit(API_BASE_URL)

    if parsed_url.scheme not in {"http", "https"}:
        raise ValueError("API_BASE_URL must use HTTP or HTTPS.")

    if not parsed_url.netloc:
        raise ValueError("API_BASE_URL must contain a valid host.")

    if API_CONNECT_TIMEOUT <= 0:
        raise ValueError("API_CONNECT_TIMEOUT must be positive.")

    if API_READ_TIMEOUT <= 0:
        raise ValueError("API_READ_TIMEOUT must be positive.")


validate_configuration()


# ============================================================
# 2. RESPONSE HANDLING
# ============================================================


def _extract_error_detail(
    response: requests.Response,
) -> str:
    """Extract a readable error message from an API response."""

    try:
        payload = response.json()

        if isinstance(payload, dict):

            detail = payload.get(
                "detail",
                payload.get("message"),
            )

            if detail is not None:

                if isinstance(detail, (dict, list)):
                    return str(detail)

                return str(detail)

    except ValueError:
        pass

    text = response.text.strip()

    if text:
        return text[:1000]

    return "No additional error information was provided."


def _handle_response(
    response: requests.Response,
) -> Optional[Any]:
    """
    Validate an HTTP response and return its JSON payload.

    Returns None when the backend reports an error
    or returns an invalid JSON response.
    """

    try:

        response.raise_for_status()

    except requests.exceptions.HTTPError:

        error_detail = _extract_error_detail(response)

        logger.error(
            "API request failed | Status: %s | Detail: %s",
            response.status_code,
            error_detail,
        )

        st.error(f"API error ({response.status_code}): {error_detail}")

        return None

    try:

        return response.json()

    except ValueError:

        logger.error(
            "Backend returned invalid JSON | Status: %s",
            response.status_code,
        )

        st.error("The backend returned an invalid JSON response.")

        return None


def _handle_request_error(
    error: requests.exceptions.RequestException,
) -> None:
    """Display user-friendly messages for HTTP request failures."""

    if isinstance(error, requests.exceptions.Timeout):

        logger.warning(
            "API request timed out: %s",
            error,
        )

        st.error(
            "The request timed out. The backend may still be "
            "processing your request. Please try again."
        )

    elif isinstance(error, requests.exceptions.ConnectionError):

        logger.error(
            "Backend connection failed: %s",
            error,
        )

        st.error(
            "Could not connect to the backend. "
            "Make sure the FastAPI server is running."
        )

    else:

        logger.exception(
            "Unexpected API request error.",
            exc_info=error,
        )

        st.error("An unexpected communication error occurred. " "Please try again.")


# ============================================================
# 3. REQUEST VALIDATION
# ============================================================


def _validate_top_k(
    top_k: int,
) -> bool:
    """Validate the number of retrieved chunks."""

    if (
        not isinstance(top_k, int)
        or isinstance(top_k, bool)
        or not MIN_TOP_K <= top_k <= MAX_TOP_K
    ):

        st.error(f"top_k must be an integer between " f"{MIN_TOP_K} and {MAX_TOP_K}.")

        return False

    return True


def _validate_retrieval_strategy(
    retrieval_strategy: str,
) -> bool:
    """Validate the requested retrieval strategy."""

    if retrieval_strategy not in SUPPORTED_RETRIEVAL_STRATEGIES:

        st.error(f"Unsupported retrieval strategy: {retrieval_strategy}")

        return False

    return True


# ============================================================
# 4. CHAT API
# ============================================================


def get_api_response(
    question: str,
    session_id: Optional[str],
    model: str,
    retrieval_strategy: str = "mmr",
    top_k: int = 4,
) -> Optional[dict]:
    """
    Send a conversational query to the FastAPI backend.

    Supports:
    - Multiple Gemini model selections.
    - Conversation session IDs.
    - Configurable retrieval strategies.
    - Configurable retrieval result count.
    """

    # --------------------------------------------------------
    # STEP 1: Validate input
    # --------------------------------------------------------

    if not isinstance(question, str) or not question.strip():

        st.warning("Please enter a question.")

        return None

    if not isinstance(model, str) or not model.strip():

        st.error("Please select a valid language model.")

        return None

    if not _validate_retrieval_strategy(retrieval_strategy):
        return None

    if not _validate_top_k(top_k):
        return None

    # --------------------------------------------------------
    # STEP 2: Prepare request payload
    # --------------------------------------------------------

    payload = {
        "question": question.strip(),
        "model": model.strip(),
        "retrieval_strategy": retrieval_strategy,
        "top_k": top_k,
    }

    if session_id and session_id.strip():

        payload["session_id"] = session_id.strip()

    # --------------------------------------------------------
    # STEP 3: Send API request
    # --------------------------------------------------------

    try:

        response = requests.post(
            f"{API_BASE_URL}/chat",
            json=payload,
            headers={
                "Accept": "application/json",
            },
            timeout=REQUEST_TIMEOUT,
        )

        result = _handle_response(response)

        if result is not None and not isinstance(result, dict):

            logger.error(
                "Unexpected chat response type: %s",
                type(result).__name__,
            )

            st.error("Unexpected response received from the chat API.")

            return None

        return result

    except requests.exceptions.RequestException as error:

        _handle_request_error(error)

        return None


# ============================================================
# 5. DOCUMENT UPLOAD
# ============================================================


def upload_document(
    file,
) -> Optional[dict]:
    """
    Upload a document to FastAPI for processing and indexing.

    The backend handles:
    - File validation.
    - Duplicate detection.
    - Text extraction.
    - Chunking.
    - Embedding generation.
    - ChromaDB indexing.
    """

    if file is None:

        st.warning("Please select a document.")

        return None

    try:

        # Reset file pointer before uploading.
        file.seek(0)

        files = {
            "file": (
                file.name,
                file,
                file.type or "application/octet-stream",
            )
        }

        response = requests.post(
            f"{API_BASE_URL}/upload-doc",
            files=files,
            headers={
                "Accept": "application/json",
            },
            timeout=REQUEST_TIMEOUT,
        )

        result = _handle_response(response)

        if result is not None and not isinstance(result, dict):

            logger.error("Unexpected document upload response type.")

            st.error("Unexpected response received during document upload.")

            return None

        return result

    except requests.exceptions.RequestException as error:

        _handle_request_error(error)

        return None

    except (OSError, ValueError) as error:

        logger.exception("Could not read selected document.")

        st.error(f"Could not read the selected file: {error}")

        return None


# ============================================================
# 6. LIST DOCUMENTS
# ============================================================


def list_documents() -> list:
    """
    Retrieve uploaded document records from FastAPI.

    Returns an empty list if the request fails.
    """

    try:

        response = requests.get(
            f"{API_BASE_URL}/list-docs",
            headers={
                "Accept": "application/json",
            },
            timeout=REQUEST_TIMEOUT,
        )

        result = _handle_response(response)

        if result is None:
            return []

        if not isinstance(result, list):

            logger.error(
                "Unexpected document list response type: %s",
                type(result).__name__,
            )

            st.error("Unexpected response received while fetching documents.")

            return []

        return result

    except requests.exceptions.RequestException as error:

        _handle_request_error(error)

        return []


# ============================================================
# 7. DELETE DOCUMENT
# ============================================================


def delete_document(
    file_id: int,
) -> Optional[dict]:
    """
    Delete a document and its associated vector chunks.

    The backend removes:
    1. ChromaDB chunks.
    2. SQLite document record.
    """

    try:

        # ----------------------------------------------------
        # STEP 1: Validate document ID
        # ----------------------------------------------------

        if isinstance(file_id, bool):

            st.error("Invalid document ID.")

            return None

        file_id = int(file_id)

        if file_id <= 0:

            st.error("Document ID must be positive.")

            return None

        # ----------------------------------------------------
        # STEP 2: Send deletion request
        # ----------------------------------------------------

        response = requests.post(
            f"{API_BASE_URL}/delete-doc",
            json={
                "file_id": file_id,
            },
            headers={
                "Accept": "application/json",
            },
            timeout=REQUEST_TIMEOUT,
        )

        result = _handle_response(response)

        if result is not None and not isinstance(result, dict):

            st.error("Unexpected response received during document deletion.")

            return None

        return result

    except (TypeError, ValueError, OverflowError):

        st.error("Invalid document ID.")

        return None

    except requests.exceptions.RequestException as error:

        _handle_request_error(error)

        return None
