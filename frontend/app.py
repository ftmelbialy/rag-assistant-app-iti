"""Streamlit chat interface for the AI/ML Study Assistant."""
from html import escape

import streamlit as st

from api_client import APIClient, APIError
from styles import CSS

EXAMPLES = [
    "How does the k-means clustering algorithm work?",
    "What is intersection over union in object detection?",
    "How does a recurrent neural network process a sequence?",
    "What is the ROC curve?",
]

TOPICS = [
    ("🧠 Machine learning", "Supervised and unsupervised learning, evaluation metrics."),
    ("👁️ Vision and language", "CNNs, GANs, segmentation, RNNs and transformers."),
    ("🔍 Cited answers", "Each answer lists the passages it is based on."),
]


def card(title: str, body: str) -> str:
    return (
        f'<div class="card"><div class="title">{escape(title)}</div>'
        f'<div class="body">{escape(body)}</div></div>'
    )


st.set_page_config(page_title="AI/ML Study Assistant", page_icon="📚", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)

try:
    client = APIClient()
except APIError as exc:
    st.error(str(exc))
    st.stop()

st.session_state.setdefault("messages", [])

with st.sidebar:
    st.markdown("## 📚 Study Assistant")
    st.caption("Your AI and machine learning notes companion")
    st.divider()

    try:
        health = client.health()
        ready = health["llm_available"]
        model_status = f"{'🟢' if ready else '🔴'} {health['llm_model']} · Ollama"
        st.markdown(
            card("Language model", model_status)
            + card("Embedding model", "all-MiniLM-L6-v2")
            + card("Vector database", f"ChromaDB · {health['chunks']} passages"),
            unsafe_allow_html=True,
        )
        if not ready:
            st.warning("The model is unavailable. Start Ollama and pull it.")
    except APIError as exc:
        st.error(str(exc))

    st.divider()
    if st.button("🗑️ Clear conversation", width="stretch"):
        st.session_state.messages = []
    st.caption("Each question is answered on its own; earlier messages are not used as context.")

st.markdown(
    '<div class="hero"><div class="tag">✦ RETRIEVAL-AUGMENTED LEARNING</div>'
    "<h1>AI/ML Study Assistant</h1>"
    "<p>Answers come from the CS229 cheatsheets and Microsoft AI-For-Beginners notes, "
    "with citations.</p></div>",
    unsafe_allow_html=True,
)

question = st.chat_input("Ask a question about AI or machine learning", max_chars=1000)

welcome = st.empty()
if not st.session_state.messages and not question:
    with welcome.container():
        for column, (title, body) in zip(st.columns(len(TOPICS)), TOPICS):
            column.markdown(card(title, body), unsafe_allow_html=True)
        st.markdown('<div class="section">💡 Try asking</div>', unsafe_allow_html=True)
        columns = st.columns(2)
        for index, example in enumerate(EXAMPLES):
            if columns[index % 2].button(example, width="stretch"):
                question = example


def show(message: dict) -> None:
    avatar = "🧑‍💻" if message["role"] == "user" else "🤖"
    with st.chat_message(message["role"], avatar=avatar):
        if message.get("error"):
            st.error(message["content"])
            return
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander(f"📚 Sources ({len(message['sources'])})", expanded=True):
                st.markdown(
                    "".join(f'<div class="source">{escape(s)}</div>' for s in message["sources"]),
                    unsafe_allow_html=True,
                )


for message in st.session_state.messages:
    show(message)

if question:
    welcome.empty()
    user_message = {"role": "user", "content": question}
    st.session_state.messages.append(user_message)
    show(user_message)

    with st.spinner("🔍 Searching the notes and writing an answer..."):
        try:
            result = client.query(question)
            reply = {"role": "assistant", "content": result["answer"], "sources": result["sources"]}
        except APIError as exc:
            reply = {"role": "assistant", "content": str(exc), "error": True}
    st.session_state.messages.append(reply)
    show(reply)
