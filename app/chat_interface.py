import logging

import streamlit as st

from api_utils import get_api_response

logger = logging.getLogger(__name__)


# --------------------------------------------------
# CHAT HISTORY
# --------------------------------------------------


def display_chat_history():
    """Render previous messages in the current conversation."""

    messages = st.session_state.get("messages", [])

    for message in messages:

        if not isinstance(message, dict):
            continue

        role = message.get("role")
        content = message.get("content")

        if role not in ("user", "assistant") or not isinstance(content, str):
            continue

        with st.chat_message(role):
            st.markdown(content)


# --------------------------------------------------
# SOURCE DISPLAY
# --------------------------------------------------


def display_sources(sources):
    """Display source documents returned by the RAG backend."""

    if not isinstance(sources, list) or not sources:
        st.info("No source documents were returned.")
        return

    valid_sources = [source for source in sources if isinstance(source, dict)]

    if not valid_sources:
        st.info("No valid source information is available.")
        return

    with st.expander(f"Retrieved Sources ({len(valid_sources)})"):

        for index, source in enumerate(valid_sources, start=1):

            filename = source.get("filename", "Unknown document")
            page = source.get("page")
            chunk_index = source.get("chunk_index")
            content = source.get("content", "")

            title = f"Source {index}: {filename}"

            if page is not None:
                title += f" | Page {page}"

            with st.expander(title):

                metadata = []

                if chunk_index is not None:
                    metadata.append(f"Chunk index: {chunk_index}")

                if metadata:
                    st.caption(" | ".join(metadata))

                if isinstance(content, str) and content.strip():
                    st.text(content)
                else:
                    st.caption("No source content available.")


# --------------------------------------------------
# RESPONSE DETAILS
# --------------------------------------------------


def display_response_details(response):
    """Display technical details about the generated response."""

    if not isinstance(response, dict):
        return

    with st.expander("Response Details"):

        details = {
            "Model Used": response.get("model", "Not available"),
            "Retrieval Strategy": response.get(
                "retrieval_strategy",
                "Not available",
            ),
            "Retrieved Chunks": response.get("retrieved_chunks", 0),
            "Session ID": response.get("session_id", "Not available"),
        }

        for label, value in details.items():

            st.markdown(f"**{label}**")

            if isinstance(value, (dict, list)):
                st.json(value)
            else:
                st.code(str(value))


# --------------------------------------------------
# API RESPONSE HANDLING
# --------------------------------------------------


def generate_answer(
    prompt,
    retrieval_strategy,
    top_k,
):
    """
    Send the user question to the FastAPI backend.

    Returns:
        dict: Backend response when successful.
        None: When the request fails.
    """

    try:

        response = get_api_response(
            question=prompt,
            session_id=st.session_state.get("session_id"),
            model=st.session_state.get(
                "model",
                "gemini-2.5-flash",
            ),
            retrieval_strategy=retrieval_strategy,
            top_k=top_k,
        )

        if not isinstance(response, dict):
            logger.warning("Backend returned an invalid response.")
            return None

        return response

    except Exception:

        logger.exception("Unexpected error while generating the answer.")

        return None


# --------------------------------------------------
# MAIN CHAT INTERFACE
# --------------------------------------------------


def display_chat_interface():
    """Render the conversational RAG chat interface."""

    display_chat_history()

    prompt = st.chat_input("Ask a question about your uploaded documents...")

    if not prompt:
        return

    prompt = prompt.strip()

    if not prompt:
        return

    # --------------------------------------------------
    # 1. SAVE USER MESSAGE
    # --------------------------------------------------

    st.session_state.messages.append(
        {
            "role": "user",
            "content": prompt,
        }
    )

    with st.chat_message("user"):
        st.markdown(prompt)

    # --------------------------------------------------
    # 2. GET RETRIEVAL CONFIGURATION
    # --------------------------------------------------

    retrieval_strategy = st.session_state.get(
        "retrieval_strategy",
        "mmr",
    )

    top_k = st.session_state.get("top_k", 4)

    # --------------------------------------------------
    # 3. GENERATE ANSWER
    # --------------------------------------------------

    with st.chat_message("assistant"):

        with st.spinner(f"Searching documents using {retrieval_strategy} retrieval..."):

            response = generate_answer(
                prompt=prompt,
                retrieval_strategy=retrieval_strategy,
                top_k=top_k,
            )

        # --------------------------------------------------
        # 4. HANDLE API FAILURE
        # --------------------------------------------------

        if response is None:

            st.error(
                "Unable to generate a response. "
                "Please check the backend connection and try again."
            )

            return

        # --------------------------------------------------
        # 5. VALIDATE GENERATED ANSWER
        # --------------------------------------------------

        answer = response.get("answer")

        if not isinstance(answer, str) or not answer.strip():

            st.error("The backend returned an empty or invalid response.")

            return

        answer = answer.strip()

        # --------------------------------------------------
        # 6. UPDATE SESSION
        # --------------------------------------------------

        new_session_id = response.get("session_id")

        if new_session_id:
            st.session_state.session_id = new_session_id

        # --------------------------------------------------
        # 7. DISPLAY ANSWER
        # --------------------------------------------------

        st.markdown(answer)

        # --------------------------------------------------
        # 8. DISPLAY SOURCES
        # --------------------------------------------------

        display_sources(response.get("sources", []))

        # --------------------------------------------------
        # 9. DISPLAY RESPONSE METADATA
        # --------------------------------------------------

        display_response_details(response)

        # --------------------------------------------------
        # 10. SAVE ASSISTANT MESSAGE
        # --------------------------------------------------

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer,
            }
        )
