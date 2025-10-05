import streamlit as st
import requests
from typing import List, Tuple
from nlp_utils import chunk_text, build_tfidf, answer_question, summarize_text

st.set_page_config(page_title="PDF Doubt Solver", page_icon="📄", layout="wide")

# Sidebar: backend URL config
st.sidebar.header("Settings")
backend_url = st.sidebar.text_input(
    "Flask Backend URL",
    value="http://localhost:5000",
    help="Set to your Flask server address (e.g., http://localhost:5000)"
)

# Session state initialization
if "pdf_text" not in st.session_state:
    st.session_state.pdf_text = ""
if "chunks" not in st.session_state:
    st.session_state.chunks = None
if "vectorizer" not in st.session_state:
    st.session_state.vectorizer = None
if "matrix" not in st.session_state:
    st.session_state.matrix = None
if "messages" not in st.session_state:
    st.session_state.messages = []  # list of {"role": "user"/"assistant", "content": str}

st.title("📄 PDF Doubt Solver")
st.caption("Upload PDFs, extract text, chat with the content, and summarize — all locally.")

# Uploader
uploaded_files = st.file_uploader(
    "Upload one or more PDF files",
    type=["pdf"],
    accept_multiple_files=True
)

col1, col2, col3 = st.columns([1,1,2])
with col1:
    extract_clicked = st.button("Extract Text", type="primary", use_container_width=True)
with col2:
    reset_clicked = st.button("Reset", use_container_width=True)

if reset_clicked:
    st.session_state.pdf_text = ""
    st.session_state.chunks = None
    st.session_state.vectorizer = None
    st.session_state.matrix = None
    st.session_state.messages = []
    st.toast("State cleared.", icon="🧹")

# Extract flow
if extract_clicked:
    if not uploaded_files:
        st.error("Please upload at least one PDF.")
    else:
        try:
            files = []
            for f in uploaded_files:
                files.append(("files", (f.name, f.getvalue(), "application/pdf")))
            with st.spinner("Extracting text from PDFs..."):
                resp = requests.post(f"{backend_url}/extract_text", files=files, timeout=120)
            if resp.status_code != 200:
                st.error(f"Backend error: {resp.text}")
            else:
                data = resp.json()
                st.session_state.pdf_text = data.get("text", "")
                st.session_state.chunks = chunk_text(st.session_state.pdf_text)
                st.session_state.vectorizer, st.session_state.matrix = build_tfidf(st.session_state.chunks)
                st.success(f"Extracted text from {data.get('pages', 0)} pages.")
        except Exception as e:
            st.error(f"Failed to extract text. {e}")

# Preview panel
with st.expander("Show extracted text preview", expanded=False):
    if st.session_state.pdf_text:
        st.text_area(
            "Extracted Text",
            value=st.session_state.pdf_text[:10000],  # limit preview
            height=300
        )
    else:
        st.info("No extracted text yet. Upload PDFs and click 'Extract Text'.")

st.markdown("---")
st.subheader("Chat with your PDF")

# Render chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

prompt = st.chat_input("Ask a question about the document...")
if prompt:
    if not st.session_state.pdf_text:
        st.warning("Please extract text first.")
    else:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.write(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Searching the document..."):
                answer = answer_question(
                    st.session_state.pdf_text,
                    prompt,
                    vectorizer=st.session_state.vectorizer,
                    matrix=st.session_state.matrix,
                    chunks=st.session_state.chunks,
                )
            st.write(answer)
            st.session_state.messages.append({"role": "assistant", "content": answer})

st.markdown("---")
st.subheader("Summarize Document")

colA, colB = st.columns([1,4])
with colA:
    if st.button("Summarize", type="secondary", use_container_width=True):
        if not st.session_state.pdf_text:
            st.warning("Please extract text first.")
        else:
            with st.spinner("Creating summary..."):
                summary = summarize_text(st.session_state.pdf_text, max_sentences=6)
            st.session_state.messages.append({"role": "assistant", "content": f"Summary:\n{summary}"})
            st.success("Summary generated. See chat for the result.")

with colB:
    st.info("Click 'Summarize' to generate an extractive summary. The summary is added to the chat.")
