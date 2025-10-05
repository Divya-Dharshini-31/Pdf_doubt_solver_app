# PDF Doubt Solver

A minimal two-part app to upload PDF files, extract text, chat with the content, and summarize it.

- Backend (Flask): robust PDF text extraction with CORS.
- Frontend (Streamlit): upload UI, chat (retrieval-based, no external LLM), and summarization.

## Files
- scripts/backend.py — Flask server exposing `/extract_text`
- scripts/app.py — Streamlit UI
- scripts/nlp_utils.py — Retrieval and summarization helpers
- scripts/requirements.txt — Python dependencies

## How to run locally
1) Create a Python 3.10+ environment and install dependencies:
   - pip install -r scripts/requirements.txt
2) Start the Flask backend:
   - python scripts/backend.py
3) In a separate terminal, start the Streamlit app:
   - streamlit run scripts/app.py

In the Streamlit sidebar, ensure the Backend URL matches your Flask server (e.g., http://localhost:5000). Upload one or more PDFs, click "Extract Text", then ask questions or generate a summary.

## Notes
- This demo uses TF‑IDF retrieval and extractive summarization (no external APIs).
- For production, restrict CORS and add file validation/limits and persistent storage as needed.
