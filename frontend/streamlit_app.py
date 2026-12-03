import os

import requests
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")
CHAT_ENDPOINT = f"{BACKEND_URL}/chat"
REQUEST_TIMEOUT = 180  # local LLMs can be slow, especially on the first request
MAX_HISTORY_SENT = 10

st.set_page_config(page_title="Document AI Assistant", page_icon="💬", layout="centered")
st.title("💬 Document AI Assistant")
st.caption("Ask questions about the company documents.")

if "messages" not in st.session_state:
    st.session_state.messages = []

# ---------- Sidebar ----------
with st.sidebar:
    st.header("Options")
    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    st.caption(f"Backend: {BACKEND_URL}")


def ask_backend(message: str, history: list[dict]) -> str:
    """Call FastAPI. Returns the answer or raises RuntimeError with a friendly message."""
    try:
        response = requests.post(
            CHAT_ENDPOINT,
            json={"message": message, "history": history[-MAX_HISTORY_SENT:]},
            timeout=REQUEST_TIMEOUT,
        )
    except requests.exceptions.ConnectionError:
        raise RuntimeError(
            f"Cannot connect to the backend at {BACKEND_URL}. Is FastAPI running?"
        )
    except requests.exceptions.Timeout:
        raise RuntimeError("The request timed out. The model may still be loading; try again.")
    except requests.exceptions.RequestException as exc:
        raise RuntimeError(f"Request failed: {exc}")

    if response.status_code != 200:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        if isinstance(detail, list):  # FastAPI validation errors
            detail = "; ".join(str(d.get("msg", d)) for d in detail)
        raise RuntimeError(f"Backend error ({response.status_code}): {detail}")

    return response.json()["answer"]


# ---------- Render chat history ----------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ---------- Input ----------
user_input = st.chat_input("Type your question and press Enter...")

if user_input:
    history_before = list(st.session_state.messages)  # history WITHOUT the new message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                answer = ask_backend(user_input, history_before)
                st.markdown(answer)
                st.session_state.messages.append({"role": "assistant", "content": answer})
            except RuntimeError as exc:
                st.error(str(exc))
                # Drop the unanswered user message so the history stays consistent
                st.session_state.messages.pop()