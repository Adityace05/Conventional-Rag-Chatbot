import streamlit as st
from dotenv import load_dotenv

from sidebar import display_sidebar
from chat_interface import display_chat_interface

load_dotenv()

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Conversational RAG Chatbot",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------
# SESSION STATE INITIALIZATION
# --------------------------------------------------

DEFAULT_SESSION_STATE = {
    "messages": [],
    "session_id": None,
    "model": "gemini-2.5-flash",
    "documents": [],
}

for key, default_value in DEFAULT_SESSION_STATE.items():
    if key not in st.session_state:
        st.session_state[key] = default_value

# --------------------------------------------------
# APPLICATION HEADER
# --------------------------------------------------

st.title("📚 Conversational RAG Chatbot")

st.caption(
    "Ask questions about your uploaded documents "
    "using Retrieval-Augmented Generation."
)

st.divider()

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

display_sidebar()

# --------------------------------------------------
# CHAT INTERFACE
# --------------------------------------------------

display_chat_interface()

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption("Powered by Gemini • LangChain • ChromaDB • FastAPI")
