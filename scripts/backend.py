from flask import Flask, request, jsonify
from flask_cors import CORS
from pypdf import PdfReader
import io
import werkzeug

app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*"}})  # open CORS for simplicity; tighten for production

def extract_text_from_pdf(file_storage: werkzeug.datastructures.FileStorage) -> dict:
    """
    Extract text and basic metadata from a PDF FileStorage.
    Returns dict with keys: "text", "pages".
    """
    file_bytes = file_storage.read()
    reader = PdfReader(io.BytesIO(file_bytes))
    pages = len(reader.pages)
    texts = []
    for i in range(pages):
        try:
            txt = reader.pages[i].extract_text() or ""
        except Exception as e:
            txt = ""
        texts.append(txt)
    full_text = "\n".join(texts)
    return {"text": full_text, "pages": pages}

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})

@app.route("/extract_text", methods=["POST"])
def extract_text_route():
    """
    Accepts multi-file form-data field "files" (one or more PDFs).
    Returns combined text and total pages.
    """
    if "files" not in request.files:
        return jsonify({"error": "No files uploaded. Use form-data field 'files'."}), 400

    files = request.files.getlist("files")
    combined_text = []
    total_pages = 0

    for f in files:
        if not f or not f.filename.lower().endswith(".pdf"):
            return jsonify({"error": f"Invalid file '{getattr(f, 'filename', '')}'. Only PDFs are allowed."}), 400
        try:
            result = extract_text_from_pdf(f)
            combined_text.append(result["text"])
            total_pages += result["pages"]
        except Exception as e:
            return jsonify({"error": f"Failed to extract text from {f.filename}: {str(e)}"}), 500

    return jsonify({
        "text": "\n\n".join(t for t in combined_text if t),
        "pages": total_pages
    })

if __name__ == "__main__":
    # Use a non-privileged default port; override via env if needed
    print("[v0] Starting Flask backend on http://localhost:5000")
    app.run(host="0.0.0.0", port=5000, debug=False)
