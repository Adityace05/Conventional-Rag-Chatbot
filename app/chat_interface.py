import streamlit as st

from api_utils import get_api_response


def display_chat_history():
    """Render previous messages in the current conversation."""

    messages = st.session_state.get("messages", [])

    for message in messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])


def display_sources(sources):
    """Display source documents returned by the RAG backend."""

    if not sources:
        st.info("No source documents were returned.")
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

        st.markdown("**Retrieval Strategy**")
        st.code(response.get("retrieval_strategy", "Not available"))

        st.markdown("**Retrieved Chunks**")
        st.write(response.get("retrieved_chunks", 0))

        st.markdown("**Session ID**")
        st.code(response.get("session_id", "Not available"))


def display_chat_interface():
    """Render the conversational RAG chat interface."""

    display_chat_history()

    prompt = st.chat_input("Ask a question about your uploaded documents...")

    if not prompt:
        return

    prompt = prompt.strip()

    if not prompt:
        return

    # Store and display the user's message.
    st.session_state.messages.append(
        {
            "role": "user",
            "content": prompt,
        }
    )

    with st.chat_message("user"):
        st.markdown(prompt)

    # Read the selected retrieval configuration.
    retrieval_strategy = st.session_state.get(
        "retrieval_strategy",
        "mmr",
    )

    top_k = st.session_state.get("top_k", 4)

    # Generate the response.
    with st.chat_message("assistant"):

        with st.spinner(f"Searching documents using {retrieval_strategy} retrieval..."):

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

        if not response:
            st.error(
                "Unable to generate a response. "
                "Check the backend connection and try again."
            )
            return

        answer = response.get("answer")

        if not answer:
            st.error("The backend returned an empty response.")
            return

        # Update the conversation session.
        st.session_state.session_id = response.get(
            "session_id",
            st.session_state.get("session_id"),
        )

        # Display the generated answer.
        st.markdown(answer)

        # Display retrieved sources.
        display_sources(response.get("sources", []))

        # Display response metadata.
        display_response_details(response)

        # Save the assistant response.
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer,
            }
        )
