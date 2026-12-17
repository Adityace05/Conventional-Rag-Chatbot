import logging

import streamlit as st
from dotenv import load_dotenv

# --------------------------------------------------
# ENVIRONMENT CONFIGURATION
# --------------------------------------------------

# Load environment variables before importing application modules.
load_dotenv()


# --------------------------------------------------
# APPLICATION IMPORTS
# --------------------------------------------------

from sidebar import display_sidebar
from chat_interface import display_chat_interface

# --------------------------------------------------
# LOGGING CONFIGURATION
# --------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

logger = logging.getLogger(__name__)


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Conversational RAG Chatbot",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --------------------------------------------------
# APPLICATION CONSTANTS
# --------------------------------------------------

APP_TITLE = "Conversational RAG Chatbot"

DEFAULT_MODEL = "gemini-2.5-flash"

SUPPORTED_MODELS = [
    "gemini-2.5-flash",
]

SUPPORTED_RETRIEVAL_STRATEGIES = [
    "mmr",
    "similarity",
    "similarity_score_threshold",
    "hybrid",
]

DEFAULT_TOP_K = 4

MIN_TOP_K = 1

MAX_TOP_K = 20


# --------------------------------------------------
# SESSION STATE INITIALIZATION
# --------------------------------------------------


def initialize_session_state():
    """
    Initialize and validate Streamlit session state.

    Session state preserves application data across
    Streamlit reruns for the current user session.
    """

    defaults = {
        "messages": [],
        "session_id": None,
        "model": DEFAULT_MODEL,
        "documents": [],
        "retrieval_strategy": "mmr",
        "top_k": DEFAULT_TOP_K,
    }

    # Initialize missing keys.
    for key, default_value in defaults.items():

        if key not in st.session_state:
            st.session_state[key] = default_value

    # Validate conversation history.
    if not isinstance(st.session_state.messages, list):
        logger.warning("Invalid messages state. Resetting conversation.")
        st.session_state.messages = []

    # Validate document list.
    if not isinstance(st.session_state.documents, list):
        logger.warning("Invalid documents state. Resetting document list.")
        st.session_state.documents = []

    # Validate model selection.
    if st.session_state.model not in SUPPORTED_MODELS:
        logger.warning("Unsupported model selected. Using default model.")
        st.session_state.model = DEFAULT_MODEL

    # Validate retrieval strategy.
    if st.session_state.retrieval_strategy not in SUPPORTED_RETRIEVAL_STRATEGIES:
        logger.warning("Invalid retrieval strategy. Using MMR.")

        st.session_state.retrieval_strategy = "mmr"

    # Validate Top-K.
    try:
        top_k = int(st.session_state.top_k)

    except (TypeError, ValueError):
        top_k = DEFAULT_TOP_K

    st.session_state.top_k = max(
        MIN_TOP_K,
        min(MAX_TOP_K, top_k),
    )

    # Validate session ID.
    session_id = st.session_state.session_id

    if session_id is not None and not isinstance(session_id, str):
        st.session_state.session_id = None


# --------------------------------------------------
# APPLICATION HEADER
# --------------------------------------------------


def display_header():
    """Render the application title and description."""

    st.title("📚 Conversational RAG Chatbot")

    st.markdown("""
        Upload your documents and interact with them using
        Retrieval-Augmented Generation (RAG).

        Ask questions, explore retrieved sources, and compare
        different retrieval strategies.
        """)

    st.divider()


# --------------------------------------------------
# APPLICATION FOOTER
# --------------------------------------------------


def display_footer():
    """Render application technology information."""

    st.divider()

    st.caption("Powered by Gemini • LangChain • ChromaDB • FastAPI")


# --------------------------------------------------
# MAIN APPLICATION
# --------------------------------------------------


def main():
    """Initialize and execute the Streamlit application."""

    initialize_session_state()

    display_header()

    # Render sidebar controls.
    display_sidebar()

    # Render conversational interface.
    display_chat_interface()

    display_footer()


# --------------------------------------------------
# APPLICATION ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":
    main()
