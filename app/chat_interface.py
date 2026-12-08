import streamlit as st

from api_utils import get_api_response


def display_chat_history():
    """Render previous messages in the current conversation."""

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])


def display_sources(sources):
    """Display source documents returned by the RAG backend."""

    if not sources:
        return

    with st.expander(f"Retrieved Sources ({len(sources)})"):
        for index, source in enumerate(sources, start=1):
            filename = source.get("filename", "Unknown document")
            page = source.get("page")
            chunk_index = source.get("chunk_index")
            content = source.get("content", "")

            title = f"Source {index}: {filename}"

            if page is not None:
                title += f" | Page {page}"

            with st.expander(title):
                if chunk_index is not None:
                    st.caption(f"Chunk index: {chunk_index}")

                if content:
                    st.text(content)
                else:
                    st.caption("No source content available.")


def display_response_details(response):
    """Display technical details about the generated response."""

    with st.expander("Response Details"):
        st.markdown("**Model Used**")
        st.code(response.get("model", "Not available"))

        st.markdown("**Session ID**")
        st.code(response.get("session_id", "Not available"))

        st.markdown("**Retrieved Chunks**")
        st.write(response.get("retrieved_chunks", 0))


def display_chat_interface():
    """Render the conversational RAG chat interface."""

    display_chat_history()

    prompt = st.chat_input("Ask a question about your documents...")

    if not prompt:
        return

    prompt = prompt.strip()

    if not prompt:
        return

    # Display and store the user's message.
    st.session_state.messages.append(
        {
            "role": "user",
            "content": prompt,
        }
    )

    with st.chat_message("user"):
        st.markdown(prompt)

    # Request an answer from the backend.
    with st.chat_message("assistant"):

        with st.spinner("Searching documents and generating an answer..."):

            response = get_api_response(
                question=prompt,
                session_id=st.session_state.session_id,
                model=st.session_state.model,
            )

        if not response:
            st.error("Unable to generate a response. Please try again.")
            return

        answer = response.get("answer")

        if not answer:
            st.error("The backend returned an empty response.")
            return

        # Update the conversation session.
        st.session_state.session_id = response.get(
            "session_id",
            st.session_state.session_id,
        )

        # Display the generated answer.
        st.markdown(answer)

        # Display retrieved source information.
        display_sources(response.get("sources", []))

        # Display response metadata.
        display_response_details(response)

        # Save the assistant response to chat history.
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer,
            }
        )
