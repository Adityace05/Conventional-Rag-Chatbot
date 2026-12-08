import os
from typing import Any, Optional

import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

API_BASE_URL = os.getenv(
    "API_BASE_URL",
    "http://localhost:8000",
).rstrip("/")

REQUEST_TIMEOUT = (
    int(os.getenv("API_CONNECT_TIMEOUT", "5")),
    int(os.getenv("API_READ_TIMEOUT", "120")),
)


def _handle_response(response: requests.Response) -> Optional[Any]:
    """Validate an API response and return its JSON payload."""

    try:
        response.raise_for_status()
        return response.json()

    except requests.exceptions.HTTPError:
        try:
            error_detail = response.json().get("detail", response.text)
        except (ValueError, AttributeError):
            error_detail = response.text

        st.error(f"API error ({response.status_code}): {error_detail}")
        return None

    except ValueError:
        st.error("The API returned an invalid JSON response.")
        return None


def _handle_request_error(error: requests.exceptions.RequestException) -> None:
    """Display a user-friendly message for request failures."""

    if isinstance(error, requests.exceptions.Timeout):
        st.error(
            "The request timed out. The server may still be processing "
            "your request. Please try again."
        )

    elif isinstance(error, requests.exceptions.ConnectionError):
        st.error(
            "Could not connect to the backend. "
            "Make sure the FastAPI server is running."
        )

    else:
        st.error(f"Request failed: {error}")


def get_api_response(
    question: str,
    session_id: Optional[str],
    model: str,
) -> Optional[dict]:
    """Send a chat query to the RAG backend."""

    if not question or not question.strip():
        st.warning("Please enter a question.")
        return None

    payload = {
        "question": question.strip(),
        "model": model,
    }

    if session_id:
        payload["session_id"] = session_id

    try:
        response = requests.post(
            f"{API_BASE_URL}/chat",
            json=payload,
            headers={"Accept": "application/json"},
            timeout=REQUEST_TIMEOUT,
        )

        return _handle_response(response)

    except requests.exceptions.RequestException as error:
        _handle_request_error(error)
        return None


def upload_document(file) -> Optional[dict]:
    """Upload a document to the backend for indexing."""

    if file is None:
        st.warning("Please select a document.")
        return None

    try:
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
            timeout=REQUEST_TIMEOUT,
        )

        return _handle_response(response)

    except requests.exceptions.RequestException as error:
        _handle_request_error(error)
        return None

    except (OSError, ValueError) as error:
        st.error(f"Could not read the selected file: {error}")
        return None


def list_documents() -> list:
    """Retrieve all uploaded documents from the backend."""

    try:
        response = requests.get(
            f"{API_BASE_URL}/list-docs",
            headers={"Accept": "application/json"},
            timeout=REQUEST_TIMEOUT,
        )

        result = _handle_response(response)

        if result is None:
            return []

        if not isinstance(result, list):
            st.error("Unexpected response received while fetching documents.")
            return []

        return result

    except requests.exceptions.RequestException as error:
        _handle_request_error(error)
        return []


def delete_document(file_id: int) -> Optional[dict]:
    """Delete a document from the backend."""

    try:
        file_id = int(file_id)

        if file_id <= 0:
            st.error("Invalid document ID.")
            return None

        response = requests.post(
            f"{API_BASE_URL}/delete-doc",
            json={"file_id": file_id},
            headers={"Accept": "application/json"},
            timeout=REQUEST_TIMEOUT,
        )

        return _handle_response(response)

    except (TypeError, ValueError):
        st.error("Invalid document ID.")
        return None

    except requests.exceptions.RequestException as error:
        _handle_request_error(error)
        return None
