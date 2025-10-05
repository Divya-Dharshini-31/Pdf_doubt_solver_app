from typing import List, Tuple
import re
import math
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

_SENT_SPLIT = re.compile(r'(?<=[\.\?\!])\s+')
_WORD = re.compile(r"[A-Za-z0-9']+")

# Minimal English stopword set to avoid heavy downloads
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
    # Clean & filter extremely short sentences
    return [s.strip() for s in sents if len(s.strip()) > 0]

def chunk_text(text: str, chunk_size: int = 800, overlap: int = 200) -> List[str]:
    """
    Naive chunking by sentences, approx chunk_size characters with overlap.
    """
    sents = split_sentences(text)
    chunks = []
    buf = ""
    for s in sents:
        if len(buf) + len(s) + 1 <= chunk_size:
            buf = f"{buf} {s}".strip()
        else:
            if buf:
                chunks.append(buf)
            # start new buffer with overlap from tail of previous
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
    """
    Retrieval-based answer: returns top matching snippets stitched together.
    """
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
    """
    Simple frequency-based extractive summarization.
    """
    sents = split_sentences(text)
    if not sents:
        return "No text to summarize."
    words = _words(text)
    freqs = Counter(w for w in words if w not in STOPWORDS)
    if not freqs:
        # fallback: take first N sentences
        return " ".join(sents[:max_sentences])

    # sentence scores: sum of word frequencies normalized by sentence length
    scores = []
    for i, s in enumerate(sents):
        sw = _words(s)
        if not sw:
            scores.append((i, 0.0))
            continue
        score = sum(freqs.get(w, 0) for w in sw) / math.sqrt(len(sw))
        scores.append((i, score))

    # pick top sentences, preserve original order
    top = sorted(scores, key=lambda x: x[1], reverse=True)[:max_sentences]
    selected_idxs = sorted(i for i, _ in top)
    summary = " ".join(sents[i] for i in selected_idxs)
    return summary
