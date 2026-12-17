import logging

import streamlit as st

from api_utils import (
    upload_document,
    list_documents,
    delete_document,
)

logger = logging.getLogger(__name__)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

MAX_FILE_SIZE_MB = 20
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024

RETRIEVAL_OPTIONS = {
    "MMR": "mmr",
    "Similarity": "similarity",
    "Similarity Score Threshold": "similarity_score_threshold",
    "Hybrid (Semantic + BM25)": "hybrid",
}

RETRIEVAL_DESCRIPTIONS = {
    "mmr": "Balances relevance and diversity in retrieved chunks.",
    "similarity": "Retrieves chunks most similar to your question.",
    "similarity_score_threshold": ("Retrieves chunks above a similarity threshold."),
    "hybrid": ("Combines semantic search with keyword-based BM25 retrieval."),
}


# --------------------------------------------------
# DOCUMENT HELPERS
# --------------------------------------------------


def refresh_documents():
    """Fetch the latest document list from the backend."""

    try:
        documents = list_documents()

        if not isinstance(documents, list):
            logger.warning("Backend returned an invalid document list.")
            st.session_state.documents = []
            return False

        st.session_state.documents = [
            document for document in documents if isinstance(document, dict)
        ]

        return True

    except Exception:
        logger.exception("Failed to refresh documents.")
        return False


def display_document_details(document):
    """Display metadata for an individual document."""

    document_id = document.get("id", "N/A")
    status = document.get("status", "Unknown")
    total_chunks = document.get("total_chunks", 0)
    file_size = document.get("file_size")

    st.write(f"Document ID: {document_id}")
    st.write(f"Status: {status}")
    st.write(f"Chunks: {total_chunks}")

    if file_size is not None:

        try:
            size_mb = float(file_size) / (1024 * 1024)
            st.write(f"Size: {size_mb:.2f} MB")

        except (TypeError, ValueError):
            logger.warning(
                "Invalid file size for document ID %s.",
                document_id,
            )


# --------------------------------------------------
# MODEL CONFIGURATION
# --------------------------------------------------


def display_model_configuration():
    """Render language model selection."""

    st.sidebar.subheader("Language Model")

    st.sidebar.selectbox(
        "Select LLM",
        options=["gemini-2.5-flash"],
        key="model",
    )


# --------------------------------------------------
# RETRIEVAL CONFIGURATION
# --------------------------------------------------


def display_retrieval_configuration():
    """Render retrieval strategy and Top-K controls."""

    st.sidebar.subheader("Retrieval Configuration")

    retrieval_values = list(RETRIEVAL_OPTIONS.values())

    current_strategy = st.session_state.get(
        "retrieval_strategy",
        "mmr",
    )

    if current_strategy not in retrieval_values:
        current_strategy = "mmr"
        st.session_state.retrieval_strategy = current_strategy

    selected_label = st.sidebar.selectbox(
        "Retrieval Strategy",
        options=list(RETRIEVAL_OPTIONS.keys()),
        index=retrieval_values.index(current_strategy),
    )

    selected_strategy = RETRIEVAL_OPTIONS[selected_label]

    st.session_state.retrieval_strategy = selected_strategy

    st.sidebar.caption(RETRIEVAL_DESCRIPTIONS[selected_strategy])

    # Validate Top-K before rendering the slider.

    try:
        current_top_k = int(st.session_state.get("top_k", 4))

    except (TypeError, ValueError):
        current_top_k = 4

    current_top_k = max(1, min(20, current_top_k))

    st.session_state.top_k = current_top_k

    st.sidebar.slider(
        "Number of chunks (Top-K)",
        min_value=1,
        max_value=20,
        key="top_k",
        help=("Number of document chunks retrieved " "for generating an answer."),
    )


# --------------------------------------------------
# DOCUMENT UPLOAD
# --------------------------------------------------


def display_document_upload():
    """Handle document upload and backend indexing."""

    st.sidebar.subheader("Upload Documents")

    uploaded_file = st.sidebar.file_uploader(
        "Choose a document",
        type=["pdf", "docx", "html"],
        help=(
            f"Supported formats: PDF, DOCX and HTML. "
            f"Maximum size: {MAX_FILE_SIZE_MB} MB."
        ),
    )

    if uploaded_file is None:
        return

    file_size = uploaded_file.size

    # Check file size before sending it to the backend.

    if file_size > MAX_FILE_SIZE_BYTES:

        st.sidebar.error(f"File exceeds the {MAX_FILE_SIZE_MB} MB upload limit.")

        return

    st.sidebar.caption(
        f"Selected file: {uploaded_file.name} " f"({file_size / (1024 * 1024):.2f} MB)"
    )

    if st.sidebar.button(
        "Upload Document",
        use_container_width=True,
        type="primary",
    ):

        try:

            with st.spinner("Processing and indexing document..."):

                upload_response = upload_document(uploaded_file)

            if not upload_response:

                st.sidebar.error(
                    "Upload failed. Check the backend logs " "and try again."
                )

                return

            st.sidebar.success("Document uploaded successfully.")

            filename = upload_response.get(
                "filename",
                uploaded_file.name,
            )

            st.sidebar.caption(f"Uploaded: {filename}")

            refresh_documents()

            st.rerun()

        except Exception:

            logger.exception("Document upload failed.")

            st.sidebar.error("An unexpected error occurred during upload.")


# --------------------------------------------------
# DOCUMENT LISTING
# --------------------------------------------------


def display_document_list():
    """Render uploaded documents and their metadata."""

    st.sidebar.subheader("Document Management")

    if st.sidebar.button(
        "Refresh Documents",
        use_container_width=True,
    ):

        if refresh_documents():
            st.sidebar.success("Document list refreshed.")
        else:
            st.sidebar.error("Unable to retrieve documents from the backend.")

    if "documents" not in st.session_state:
        refresh_documents()

    documents = st.session_state.get("documents", [])

    if not isinstance(documents, list):
        documents = []

    if not documents:

        st.sidebar.info("No documents uploaded yet.")
        return

    st.sidebar.caption(f"Total documents: {len(documents)}")

    for index, document in enumerate(documents):

        filename = document.get(
            "filename",
            "Unknown document",
        )

        with st.sidebar.expander(filename):

            display_document_details(document)

    display_document_deletion(documents)


# --------------------------------------------------
# DOCUMENT DELETION
# --------------------------------------------------


def display_document_deletion(documents):
    """Allow users to select and confirm document deletion."""

    document_options = {}

    for document in documents:

        document_id = document.get("id")

        if document_id is None:
            continue

        filename = document.get(
            "filename",
            "Unknown document",
        )

        label = f"{filename} (ID: {document_id})"

        document_options[label] = document_id

    if not document_options:
        return

    st.sidebar.divider()

    st.sidebar.subheader("Delete Document")

    selected_document = st.sidebar.selectbox(
        "Select document",
        options=list(document_options.keys()),
    )

    selected_file_id = document_options[selected_document]

    confirmation_key = f"confirm_delete_{selected_file_id}"

    confirmed = st.sidebar.checkbox(
        "I confirm that I want to delete this document.",
        key=confirmation_key,
    )

    if st.sidebar.button(
        "Delete Selected Document",
        use_container_width=True,
        disabled=not confirmed,
    ):

        try:

            with st.spinner("Deleting document..."):

                delete_response = delete_document(selected_file_id)

            if not delete_response:

                st.sidebar.error("Document deletion failed. " "Please try again.")

                return

            st.sidebar.success("Document deleted successfully.")

            st.session_state.pop(
                confirmation_key,
                None,
            )

            refresh_documents()

            st.rerun()

        except Exception:

            logger.exception(
                "Failed to delete document ID %s.",
                selected_file_id,
            )

            st.sidebar.error("An unexpected error occurred during deletion.")


# --------------------------------------------------
# SYSTEM INFORMATION
# --------------------------------------------------


def display_system_information():
    """Display the application's technology stack."""

    st.sidebar.subheader("System Information")

    st.sidebar.markdown("""
        **Backend:** FastAPI

        **LLM:** Google Gemini

        **Embeddings:** Gemini Embeddings

        **Vector Database:** ChromaDB

        **Framework:** LangChain

        **Retrieval:** Semantic + Hybrid

        **Reranking:** Cross-Encoder

        **Memory:** SQLite
        """)


# --------------------------------------------------
# MAIN SIDEBAR
# --------------------------------------------------


def display_sidebar():
    """Render all sidebar configuration and management controls."""

    st.sidebar.title("RAG Configuration")

    # 1. Model configuration
    display_model_configuration()

    st.sidebar.divider()

    # 2. Retrieval configuration
    display_retrieval_configuration()

    st.sidebar.divider()

    # 3. Document upload
    display_document_upload()

    st.sidebar.divider()

    # 4. Document management
    display_document_list()

    st.sidebar.divider()

    # 5. System information
    display_system_information()
