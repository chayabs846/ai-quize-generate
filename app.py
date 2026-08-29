import os
import uuid
import logging
from flask import Flask, render_template, request, jsonify, session, redirect, url_for
from werkzeug.utils import secure_filename
from dotenv import load_dotenv

from services.pdf_processor import PDFProcessor, PDFProcessingError
from services.vector_store import VectorStoreService, VectorStoreError
from services.quiz_generator import QuizGenerator, OllamaServiceError, QuizGenerationError

# Load environment variables
load_dotenv()

# Setup logging format
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.secret_key = os.getenv("SECRET_KEY", "ai-quiz-generator-assignment-secret-key-2026")

# Global CORS Headers middleware
@app.after_request
def add_cors_headers(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return response

# Upload Directory setup
UPLOAD_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB max upload limit

# Active document session store
DOCUMENT_STORE = {}

@app.route("/")
def index():
    """Render home page with upload form and Ollama status."""
    ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    default_model = os.getenv("OLLAMA_MODEL", "llama3.2:1b")
    
    ollama_online = QuizGenerator.check_ollama_status(ollama_url)
    if ollama_online:
        logger.info("[INFO] Ollama connection successful")
    else:
        logger.warning("[WARNING] Ollama connection failed")

    available_models = QuizGenerator.get_available_models(ollama_url) if ollama_online else []

    return render_template(
        "index.html",
        ollama_online=ollama_online,
        available_models=available_models,
        default_model=default_model
    )

@app.route("/api/generate-quiz", methods=["POST", "OPTIONS"])
def api_generate_quiz():
    """
    Unified API endpoint for PDF processing, LangChain chunking, FAISS Vector DB retrieval, and Ollama MCQ generation.
    """
    if request.method == "OPTIONS":
        return jsonify({"status": "ok"}), 200

    logger.info("[INFO] PDF received")

    try:
        # Step 1: PDF File Validation
        if "pdf_file" not in request.files:
            logger.error("[ERROR] Upload failed: No PDF file attached in request")
            return jsonify({"success": False, "error": "No PDF file attached in request. Please select a PDF."}), 400

        file = request.files["pdf_file"]
        if not file or file.filename == "":
            logger.error("[ERROR] Upload failed: Blank file submitted")
            return jsonify({"success": False, "error": "No file selected. Please choose a valid PDF file."}), 400

        if not file.filename.lower().endswith(".pdf"):
            logger.error(f"[ERROR] Upload failed: Invalid file extension ({file.filename})")
            return jsonify({"success": False, "error": "Invalid file type. Only .pdf files are supported."}), 400

        # Form Parameters
        num_questions = int(request.form.get("num_questions", 10))
        selected_model = request.form.get("model_name", os.getenv("OLLAMA_MODEL", "llama3.2:1b"))
        ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

        # Session tracking
        if "user_id" not in session:
            session["user_id"] = str(uuid.uuid4())
        user_id = session["user_id"]

        # Save PDF file safely (handles filenames with spaces like 'ML ASSIG.pdf')
        cleaned_filename = secure_filename(file.filename) or "uploaded_doc.pdf"
        safe_filename = f"{uuid.uuid4().hex[:8]}_{cleaned_filename}"
        file_path = os.path.join(app.config["UPLOAD_FOLDER"], safe_filename)
        file.save(file_path)

        # Step 2: Extract Text from PDF
        doc_info = PDFProcessor.validate_and_extract(file_path)
        logger.info(f"[INFO] PDF text extracted ({doc_info['char_count']} characters, {doc_info['word_count']} words)")

        # Step 3: Split text into LangChain Document Chunks
        chunks = VectorStoreService.split_text_into_chunks(doc_info["text"])
        logger.info(f"[INFO] Chunks created ({len(chunks)} chunks)")

        # Step 4: Create Embeddings & FAISS Vector Database
        logger.info("[INFO] Creating embeddings")
        vector_store = VectorStoreService.create_vector_store(
            documents=chunks,
            ollama_base_url=ollama_url,
            model_name=selected_model
        )
        logger.info("[INFO] FAISS index created")

        # Step 5: Retrieve Relevant Document Context
        logger.info("[INFO] Retrieving document context")
        retrieved_context = VectorStoreService.get_relevant_context(
            vector_store=vector_store,
            query="key concepts definitions summary questions answers",
            k=6
        )

        # Step 6: Call Ollama LLM
        logger.info(f"[INFO] Calling Ollama model '{selected_model}' for {num_questions} questions")
        quiz_data = QuizGenerator.generate_quiz(
            context_text=retrieved_context,
            num_questions=num_questions,
            model_name=selected_model,
            base_url=ollama_url
        )
        logger.info("[INFO] Ollama response received")
        logger.info(f"[INFO] Quiz validated ({len(quiz_data)} questions)")
        logger.info("[INFO] Returning quiz")

        # Store in session state for /quiz template
        DOCUMENT_STORE[user_id] = {
            "filename": file.filename,
            "file_path": file_path,
            "context": retrieved_context,
            "doc_info": doc_info,
            "model_name": selected_model,
            "quiz": quiz_data
        }

        return jsonify({
            "success": True,
            "message": f"Successfully generated {len(quiz_data)} questions!",
            "quiz": quiz_data,
            "questions": quiz_data,
            "filename": file.filename,
            "count": len(quiz_data)
        })

    except PDFProcessingError as e:
        logger.error(f"[ERROR] PDF text extraction failed: {e}")
        return jsonify({"success": False, "error": f"PDF text extraction failed: {str(e)}"}), 400
    except VectorStoreError as e:
        logger.error(f"[ERROR] FAISS initialization failed: {e}")
        return jsonify({"success": False, "error": f"FAISS initialization failed: {str(e)}"}), 500
    except OllamaServiceError as e:
        logger.error(f"[ERROR] Ollama request failed: {e}")
        return jsonify({"success": False, "error": str(e)}), 503
    except QuizGenerationError as e:
        logger.error(f"[ERROR] Quiz generation failed: {e}")
        return jsonify({"success": False, "error": f"Quiz generation error: {str(e)}"}), 500
    except Exception as e:
        logger.error(f"[ERROR] Internal server error: {e}", exc_info=True)
        return jsonify({"success": False, "error": f"Flask backend error: {str(e)}"}), 500

@app.route("/upload", methods=["POST"])
def upload_pdf():
    """Legacy route forwarding to /api/generate-quiz."""
    return api_generate_quiz()

@app.route("/generate", methods=["POST"])
def generate_quiz():
    """Legacy route forwarding to /api/generate-quiz."""
    user_id = session.get("user_id")
    if user_id and user_id in DOCUMENT_STORE and DOCUMENT_STORE[user_id].get("quiz"):
        data = DOCUMENT_STORE[user_id]
        return jsonify({
            "success": True,
            "quiz": data["quiz"],
            "questions": data["quiz"],
            "filename": data["filename"],
            "count": len(data["quiz"])
        })
    return api_generate_quiz()

@app.route("/quiz")
def view_quiz():
    """Render quiz view page with generated questions."""
    user_id = session.get("user_id")
    if not user_id or user_id not in DOCUMENT_STORE or not DOCUMENT_STORE[user_id].get("quiz"):
        return redirect(url_for("index"))

    data = DOCUMENT_STORE[user_id]
    return render_template(
        "quiz.html",
        quiz=data["quiz"],
        filename=data["filename"],
        doc_info=data["doc_info"],
        model_name=data.get("model_name", "llama3.2:1b")
    )

@app.route("/api/status")
def api_status():
    """Health check endpoint for application and Ollama status."""
    ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    online = QuizGenerator.check_ollama_status(ollama_url)
    models = QuizGenerator.get_available_models(ollama_url) if online else []
    
    return jsonify({
        "status": "ok",
        "ollama_online": online,
        "ollama_url": ollama_url,
        "available_models": models
    })

@app.errorhandler(413)
def request_entity_too_large(error):
    logger.error("[ERROR] Uploaded file too large (>16MB)")
    return jsonify({"success": False, "error": "Uploaded file is too large. Maximum allowed size is 16MB."}), 413

@app.errorhandler(404)
def page_not_found(error):
    return render_template("index.html", error="Requested page not found."), 404

if __name__ == "__main__":
    port = int(os.getenv("PORT", 5000))
    logger.info(f"[INFO] Flask started - Running on http://127.0.0.1:{port}")
    app.run(host="0.0.0.0", port=port, debug=True, threaded=True)
