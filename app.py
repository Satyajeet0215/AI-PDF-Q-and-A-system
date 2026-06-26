import streamlit as st

from rag_engine import (
    MIN_RELEVANCE_SCORE,
    REJECTION_MESSAGE,
    TOP_K,
    generate_answer,
    process_pdf_upload,
)

st.set_page_config(page_title="AI PDF Chatbot", layout="wide")

st.title("📄 AI PDF Chatbot")
st.caption(
    f"Strict RAG mode — top-{TOP_K} retrieval, "
    f"min relevance {MIN_RELEVANCE_SCORE}"
)

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if "current_pdf_id" not in st.session_state:
    st.session_state.current_pdf_id = None

if "show_debug" not in st.session_state:
    st.session_state.show_debug = False


def get_pdf_id(uploaded_file):
    return f"{uploaded_file.name}_{uploaded_file.size}"


groq_api_key = st.text_input("Enter Groq API Key", type="password")

uploaded_file = st.file_uploader("Upload PDF", type="pdf")

st.session_state.show_debug = st.checkbox(
    "Show retrieval debug info (chunks & scores)",
    value=st.session_state.show_debug,
)

if uploaded_file and groq_api_key:
    pdf_id = get_pdf_id(uploaded_file)

    if pdf_id != st.session_state.current_pdf_id:
        with st.spinner("Processing PDF..."):
            try:
                st.session_state.vectorstore = process_pdf_upload(uploaded_file.read())
                st.session_state.current_pdf_id = pdf_id
                st.session_state.chat_history = []
            except Exception as e:
                st.error(
                    "Failed to process PDF. If you see a proxy/network error, "
                    "run once with internet to cache the embedding model, then retry."
                )
                st.exception(e)
                st.stop()
        st.success("PDF processed successfully!")

    if st.session_state.chat_history:
        st.subheader("Chat History")
        if st.button("Clear chat history"):
            st.session_state.chat_history = []
            st.rerun()

    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.write(message["content"])
            if message["role"] == "assistant" and message.get("debug") and st.session_state.show_debug:
                with st.expander("Retrieval details"):
                    for chunk in message["debug"]["retrieved_chunks"]:
                        st.markdown(
                            f"**Score: {chunk['relevance_score']}** "
                            f"(page {chunk['page'] + 1 if chunk['page'] is not None else '?'})"
                        )
                        st.text(chunk["content"][:300] + ("..." if len(chunk["content"]) > 300 else ""))

    if query := st.chat_input("Ask a question from the PDF"):
        with st.spinner("Generating answer..."):
            rag_response = generate_answer(
                query,
                st.session_state.vectorstore,
                groq_api_key,
            )

        debug_info = {
            "retrieved_chunks": [
                {
                    "content": c.content,
                    "page": c.page,
                    "relevance_score": c.relevance_score,
                }
                for c in rag_response.retrieved_chunks
            ],
            "rejected": rag_response.rejected,
        }

        st.session_state.chat_history.append({"role": "user", "content": query})
        st.session_state.chat_history.append(
            {
                "role": "assistant",
                "content": rag_response.answer,
                "debug": debug_info,
            }
        )
        st.rerun()

elif uploaded_file and not groq_api_key:
    st.warning("Please enter your Groq API key to start chatting.")

with st.sidebar:
    st.header("How this RAG works")
    st.markdown(
        """
        1. PDF is split into chunks and embedded
        2. Your question retrieves the top similar chunks
        3. Chunks below the relevance threshold are discarded
        4. The LLM answers **only** from those chunks
        5. If nothing relevant is found → rejection message
        """
    )
    st.info(f"Rejection message: \"{REJECTION_MESSAGE}\"")
