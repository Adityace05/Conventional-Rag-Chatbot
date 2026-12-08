import streamlit as st

from api_utils import (
    upload_document,
    list_documents,
    delete_document,
)


def display_sidebar():

    st.sidebar.title("RAG Configuration")

    # --------------------------------------------------
    # 1. MODEL SELECTION
    # --------------------------------------------------

    model_options = [
        "gemini-2.5-flash",
    ]

    st.sidebar.selectbox(
        "Select LLM",
        options=model_options,
        key="model",
    )

    st.sidebar.divider()

    # --------------------------------------------------
    # 2. DOCUMENT UPLOAD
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
                    f"Successfully uploaded: {upload_response['filename']}"
                )

                st.session_state.documents = list_documents()

    st.sidebar.divider()

    # --------------------------------------------------
    # 3. DOCUMENT MANAGEMENT
    # --------------------------------------------------

    st.sidebar.subheader("Document Management")

    if st.sidebar.button(
        "Refresh Documents",
        use_container_width=True,
    ):

        st.session_state.documents = list_documents()

    if "documents" not in st.session_state:

        st.session_state.documents = list_documents()

    documents = st.session_state.documents

    if documents:

        st.sidebar.caption(f"Total documents: {len(documents)}")

        for document in documents:

            with st.sidebar.expander(document["filename"]):

                st.write(f"Document ID: {document['id']}")

                st.write(f"Status: {document.get('status', 'Unknown')}")

                st.write(f"Chunks: {document.get('total_chunks', 0)}")

        # --------------------------------------------------
        # 4. DOCUMENT DELETION
        # --------------------------------------------------

        document_options = {
            f"{doc['filename']} (ID: {doc['id']})": doc["id"] for doc in documents
        }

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

    else:

        st.sidebar.info("No documents uploaded yet.")

    st.sidebar.divider()

    # --------------------------------------------------
    # 5. RETRIEVAL INFORMATION
    # --------------------------------------------------

    st.sidebar.subheader("System Information")

    st.sidebar.markdown("""
        **Backend:** FastAPI

        **LLM:** Google Gemini

        **Vector Database:** ChromaDB

        **Framework:** LangChain

        **Retrieval:** Hybrid / MMR

        **Reranking:** Cross-Encoder
        """)
