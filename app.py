"""
How to run locally (single app, no Flask):
1) Create/activate a Python 3.10+ environment
2) Install dependencies:    pip install -r scripts/requirements.txt
3) Start the app:           streamlit run app.py
"""

import io
import math
import re
from collections import Counter
from typing import List, Tuple, Dict, Any

import streamlit as st
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# -----------------------------
# Minimal NLP helpers (inlined)
# -----------------------------
_SENT_SPLIT = re.compile(r'(?<=[\.\?\!])\s+')
_WORD = re.compile(r"[A-Za-z0-9']+")

STOPWORDS = set("""
a an the and or but if then else when while is are was were be been being do does did doing have has had having
i me my myself we our ours ourselves you your yours yourself yourselves he him his himself she her hers herself
it its itself they them their theirs themselves what which who whom this that these those am can could should would
will just don don't did not isn't aren't wasn't weren't hasn't haven't hadn't couldn't shouldn't wouldn't won't
of to in for on with as by from at into about over after before under again further than once here there all any both
each few more most other some such no nor not only own same so too very s t m re ve y
""".split())

def split_sentences(text: str) -> List[str]:
    if not text:
        return []
    sents = _SENT_SPLIT.split(text.strip())
    return [s.strip() for s in sents if len(s.strip()) > 0]

def chunk_text(text: str, chunk_size: int = 800, overlap: int = 200) -> List[str]:
    sents = split_sentences(text)
    chunks = []
    buf = ""
    for s in sents:
        if len(buf) + len(s) + 1 <= chunk_size:
            buf = f"{buf} {s}".strip()
        else:
            if buf:
                chunks.append(buf)
            if overlap > 0 and chunks:
                tail = chunks[-1][-overlap:]
                buf = (tail + " " + s).strip()
            else:
                buf = s
    if buf:
        chunks.append(buf)
    return chunks

def build_tfidf(chunks: List[str]):
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(chunks)
    return vectorizer, matrix

def retrieve(chunks: List[str], vectorizer, matrix, query: str, top_k: int = 3) -> List[Tuple[int, float]]:
    if not query.strip():
        return []
    q_vec = vectorizer.transform([query])
    sims = cosine_similarity(q_vec, matrix).flatten()
    ranked = sorted(list(enumerate(sims)), key=lambda x: x[1], reverse=True)
    return ranked[:top_k]

def answer_question(text: str, query: str, vectorizer=None, matrix=None, chunks: List[str] = None) -> str:
    if not text or not query.strip():
        return "Please provide a question and ensure document text is available."
    chunks = chunks or chunk_text(text)
    if vectorizer is None or matrix is None:
        vectorizer, matrix = build_tfidf(chunks)
    matches = retrieve(chunks, vectorizer, matrix, query, top_k=3)
    if not matches:
        return "I couldn't find relevant information in the document."
    snippets = []
    for idx, score in matches:
        if score <= 0:
            continue
        snippet = chunks[idx]
        snippets.append(f"- {snippet}")
    if not snippets:
        return "I couldn't find relevant information in the document."
    return "Based on the document:\n" + "\n".join(snippets)

def _words(text: str) -> List[str]:
    return [w.lower() for w in _WORD.findall(text)]

def summarize_text(text: str, max_sentences: int = 5) -> str:
    sents = split_sentences(text)
    if not sents:
        return "No text to summarize."
    words = _words(text)
    freqs = Counter(w for w in words if w not in STOPWORDS)
    if not freqs:
        return " ".join(sents[:max_sentences])
    scores = []
    for i, s in enumerate(sents):
        sw = _words(s)
        if not sw:
            scores.append((i, 0.0))
            continue
        score = sum(freqs.get(w, 0) for w in sw) / max(1.0, math.sqrt(len(sw)))
        scores.append((i, score))
    top = sorted(scores, key=lambda x: x[1], reverse=True)[:max_sentences]
    selected_idxs = sorted(i for i, _ in top)
    summary = " ".join(sents[i] for i in selected_idxs)
    return summary


# -----------------------------
# PDF utils (inlined)
# -----------------------------
def extract_text_and_metadata_from_pdf(file_bytes: bytes) -> Tuple[str, Dict[str, Any]]:
    """
    Returns (text, metadata) where metadata includes pages and doc info.
    """
    reader = PdfReader(io.BytesIO(file_bytes))
    pages = len(reader.pages)
    texts = []
    for i in range(pages):
        try:
            txt = reader.pages[i].extract_text() or ""
        except Exception:
            txt = ""
        texts.append(txt)
    full_text = "\n".join(texts)

    doc_meta = reader.metadata or {}
    meta_out = {
        "pages": pages,
        "title": getattr(doc_meta, "title", None) or getattr(doc_meta, "/Title", None),
        "author": getattr(doc_meta, "author", None) or getattr(doc_meta, "/Author", None),
        "subject": getattr(doc_meta, "subject", None) or getattr(doc_meta, "/Subject", None),
        "creator": getattr(doc_meta, "creator", None) or getattr(doc_meta, "/Creator", None),
        "producer": getattr(doc_meta, "producer", None) or getattr(doc_meta, "/Producer", None),
        "creation_date": getattr(doc_meta, "creation_date", None) or getattr(doc_meta, "/CreationDate", None),
        "mod_date": getattr(doc_meta, "mod_date", None) or getattr(doc_meta, "/ModDate", None),
    }
    return full_text, meta_out


# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="PDF Doubt Solver", page_icon="📄", layout="wide")

# Session state
if "pdf_text" not in st.session_state:
    st.session_state.pdf_text = ""
if "chunks" not in st.session_state:
    st.session_state.chunks = None
if "vectorizer" not in st.session_state:
    st.session_state.vectorizer = None
if "matrix" not in st.session_state:
    st.session_state.matrix = None
if "messages" not in st.session_state:
    st.session_state.messages = []  # list of dicts: {"role": "user"/"assistant", "content": str}
if "metadata" not in st.session_state:
    st.session_state.metadata = []   # list of dicts per file

st.title("📄 PDF Doubt Solver")
st.caption("Upload PDFs, extract text, chat with the content, and summarize — single-file Streamlit app.")

# Upload PDFs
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
    st.session_state.metadata = []
    st.toast("State cleared.", icon="🧹")

if extract_clicked:
    if not uploaded_files:
        st.error("Please upload at least one PDF.")
    else:
        all_texts = []
        all_meta = []
        with st.spinner("Extracting text from PDFs..."):
            for f in uploaded_files:
                try:
                    file_bytes = f.getvalue()
                    text, meta = extract_text_and_metadata_from_pdf(file_bytes)
                    meta["filename"] = f.name
                    all_texts.append(text)
                    all_meta.append(meta)
                except Exception as e:
                    st.error(f"Failed to extract {f.name}: {e}")
        combined_text = "\n\n".join(t for t in all_texts if t)
        st.session_state.pdf_text = combined_text
        st.session_state.metadata = all_meta
        if combined_text.strip():
            st.session_state.chunks = chunk_text(combined_text)
            st.session_state.vectorizer, st.session_state.matrix = build_tfidf(st.session_state.chunks)
            total_pages = sum(m.get("pages", 0) for m in all_meta)
            st.success(f"Extracted text from {len(all_meta)} file(s), {total_pages} total page(s).")
        else:
            st.warning("No extractable text found. The PDFs may be scanned images without OCR.")

# Preview
with st.expander("Show extracted text preview", expanded=False):
    if st.session_state.pdf_text:
        st.text_area("Extracted Text", value=st.session_state.pdf_text[:10000], height=300)
    else:
        st.info("No extracted text yet. Upload PDFs and click 'Extract Text'.")

st.markdown("---")
st.subheader("Chat with your PDF")

# Chat history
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
st.subheader("Summarize and Metadata")

colA, colB, colC = st.columns([1,1,4])

with colA:
    if st.button("Summarize PDF", type="secondary", use_container_width=True):
        if not st.session_state.pdf_text:
            st.warning("Please extract text first.")
        else:
            with st.spinner("Creating summary..."):
                summary = summarize_text(st.session_state.pdf_text, max_sentences=6)
            st.session_state.messages.append({"role": "assistant", "content": f"Summary:\n{summary}"})
            st.success("Summary generated. See chat for the result.")

with colB:
    if st.button("Show Metadata", use_container_width=True):
        if not st.session_state.metadata:
            st.info("No metadata available. Upload and extract PDFs first.")
        else:
            st.session_state.messages.append({
                "role": "assistant",
                "content": "Document Metadata:\n" + "\n".join(
                    f"- {m.get('filename', 'Unnamed')} | pages: {m.get('pages', 0)}"
                    + (f" | title: {m.get('title')}" if m.get('title') else "")
                    + (f" | author: {m.get('author')}" if m.get('author') else "")
                    for m in st.session_state.metadata
                )
            })
            with st.expander("Metadata Details", expanded=True):
                for m in st.session_state.metadata:
                    st.json(m)

with colC:
    st.info("Use 'Summarize PDF' to generate an extractive summary and 'Show Metadata' to inspect PDF info.")
