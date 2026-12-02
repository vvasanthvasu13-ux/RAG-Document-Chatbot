import os
import uuid

from flask import Flask, request, render_template_string
from werkzeug.utils import secure_filename

from src.document_loader import load_document
from src.text_splitter import split_text
from src.vector_store import store_chunks, search_chunks
from src.generator import generate_answer

app = Flask(__name__)

UPLOAD_FOLDER = "data/uploads"
ALLOWED_EXTENSIONS = {"pdf", "txt"}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

HTML = """
<!DOCTYPE html>
<html>
<head>
    <title>RAG Phase 1</title>
</head>
<body>
    <h1>RAG Document Upload</h1>

    <form method="POST" enctype="multipart/form-data">
        <input type="file" name="file" accept=".pdf,.txt" required>
        <button type="submit" name="action" value="upload">
    Upload & Process
</button>
    </form>
<hr>
<h2>Ask Your Document</h2>

<form method="POST">
    <input type="text" name="question"
           placeholder="Ask your question..." required>
    <button type="submit" name="action" value="ask">
        Ask
    </button>
</form>
    <p>{{ message }}</p>
    <h3>Answer:</h3>
<p>{{ answer }}</p>
</body>
</html>
"""

def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )

@app.route("/", methods=["GET", "POST"])
def home():

    message = ""
    answer = ""

    if request.method == "POST" and request.form.get("action") == "upload":

        file = request.files.get("file")

        if not file or file.filename == "":
            message = "Please select a file."

        elif not allowed_file(file.filename):
            message = "Only PDF and TXT files are allowed."

        else:
            filename = secure_filename(file.filename)

            unique_id = uuid.uuid4().hex[:8]
            stored_filename = f"{unique_id}_{filename}"

            file_path = os.path.join(
                UPLOAD_FOLDER, stored_filename
            )

            file.save(file_path)

            try:
                # 1. Extract text
                text = load_document(file_path)

                if not text.strip():
                    message = "No readable text found in document."

                else:
                    # 2. Split text into chunks
                    chunks = split_text(text)

                    # 3. Generate embeddings and store in ChromaDB
                    count = store_chunks(
                        chunks,
                        unique_id
                    )

                    message = (
                        f"Success! {count} chunks stored "
                        "in ChromaDB."
                    )

            except Exception as e:
                message = f"Processing error: {e}"
    if request.form.get("action") == "ask":

        question = request.form.get("question", "").strip()

        if question:

            chunks = search_chunks(question)

            context = "\n\n".join(chunks)

            answer = generate_answer(question, context)
    return render_template_string(
    HTML,
    message=message,
    answer=answer
)

if __name__ == "__main__":
    app.run(debug=True)
