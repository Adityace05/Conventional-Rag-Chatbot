import streamlit as st

from api_utils import (
    upload_document,
    list_documents,
    delete_document,
)

RETRIEVAL_OPTIONS = {
    "MMR": "mmr",
    "Similarity": "similarity",
    "Similarity Score Threshold": "similarity_score_threshold",
    "Hybrid (Semantic + BM25)": "hybrid",
}

RETRIEVAL_DESCRIPTIONS = {
    "mmr": "Balances relevance and diversity in retrieved chunks.",
    "similarity": "Retrieves chunks most similar to your question.",
    "similarity_score_threshold": "Retrieves chunks above a similarity threshold.",
    "hybrid": "Combines semantic search with keyword-based BM25 retrieval.",
}


def display_sidebar():
    """Render model, retrieval, upload, and document management controls."""

    st.sidebar.title("RAG Configuration")

    # --------------------------------------------------
    # 1. MODEL SELECTION
    # --------------------------------------------------

    st.sidebar.subheader("Language Model")

    st.sidebar.selectbox(
        "Select LLM",
        options=["gemini-2.5-flash"],
        key="model",
    )

    st.sidebar.divider()

    # --------------------------------------------------
    # 2. RETRIEVAL CONFIGURATION
    # --------------------------------------------------

    st.sidebar.subheader("Retrieval Configuration")

    selected_label = st.sidebar.selectbox(
        "Retrieval Strategy",
        options=list(RETRIEVAL_OPTIONS.keys()),
        index=list(RETRIEVAL_OPTIONS.values()).index(
            st.session_state.get("retrieval_strategy", "mmr")
        ),
    )

    st.session_state.retrieval_strategy = RETRIEVAL_OPTIONS[selected_label]

    st.sidebar.caption(RETRIEVAL_DESCRIPTIONS[st.session_state.retrieval_strategy])

    st.sidebar.slider(
        "Number of chunks (Top-K)",
        min_value=1,
        max_value=20,
        value=int(st.session_state.get("top_k", 4)),
        key="top_k",
        help="Number of retrieved chunks used to generate the answer.",
    )

    st.sidebar.divider()

    # --------------------------------------------------
    # 3. DOCUMENT UPLOAD
    # --------------------------------------------------

    st.sidebar.subheader("Upload Documents")

    uploaded_file = st.sidebar.file_uploader(
        "Choose a document",
        type=["pdf", "docx", "html"],
        help="Supported formats: PDF, DOCX and HTML. Maximum size: 20 MB.",
    )

    if uploaded_file and st.sidebar.button(
        "Upload Document",
        use_container_width=True,
    ):

        with st.spinner("Processing and indexing document..."):
            upload_response = upload_document(uploaded_file)

        if upload_response:
            st.sidebar.success(
                f"Successfully uploaded: "
                f"{upload_response.get('filename', uploaded_file.name)}"
            )

            st.session_state.documents = list_documents()

            st.rerun()

    st.sidebar.divider()

    # --------------------------------------------------
    # 4. DOCUMENT MANAGEMENT
    # --------------------------------------------------

    st.sidebar.subheader("Document Management")

    if st.sidebar.button(
        "Refresh Documents",
        use_container_width=True,
    ):
        st.session_state.documents = list_documents()

    if "documents" not in st.session_state:
        st.session_state.documents = list_documents()

    documents = st.session_state.documents or []

    if documents:

        st.sidebar.caption(f"Total documents: {len(documents)}")

        for document in documents:

            filename = document.get(
                "filename",
                "Unknown document",
            )

            with st.sidebar.expander(filename):

                st.write(f"Document ID: {document.get('id', 'N/A')}")

                st.write(f"Status: {document.get('status', 'Unknown')}")

                st.write(f"Chunks: {document.get('total_chunks', 0)}")

                file_size = document.get("file_size")

                if file_size is not None:
                    try:
                        size_mb = float(file_size) / (1024 * 1024)
                        st.write(f"Size: {size_mb:.2f} MB")
                    except (TypeError, ValueError):
                        pass

        # --------------------------------------------------
        # DOCUMENT DELETION
        # --------------------------------------------------

        document_options = {
            f"{doc.get('filename', 'Unknown')} " f"(ID: {doc.get('id')})": doc["id"]
            for doc in documents
            if doc.get("id") is not None
        }

        if document_options:

            selected_document = st.sidebar.selectbox(
                "Select document to delete",
                options=list(document_options.keys()),
            )

            if st.sidebar.button(
                "Delete Selected Document",
                use_container_width=True,
            ):

                selected_file_id = document_options[selected_document]

                with st.spinner("Deleting document..."):
                    delete_response = delete_document(selected_file_id)

                if delete_response:
                    st.sidebar.success("Document deleted successfully.")

                    st.session_state.documents = list_documents()

                    st.rerun()

    else:
        st.sidebar.info("No documents uploaded yet.")

    st.sidebar.divider()

    # --------------------------------------------------
    # 5. SYSTEM INFORMATION
    # --------------------------------------------------

    st.sidebar.subheader("System Information")

    st.sidebar.markdown("""
        **Backend:** FastAPI

        **LLM:** Google Gemini

        **Vector Database:** ChromaDB

        **Framework:** LangChain

        **Retrieval:** Configurable

        **Reranking:** Cross-Encoder
        """)
