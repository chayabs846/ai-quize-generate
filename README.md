# AI-Powered Quiz Generator

An automated academic tool built with **Python, Flask, LangChain, Ollama (Local LLM), and Vector Databases (FAISS/In-Memory)** that analyzes PDF study documents and automatically generates multiple-choice quizzes (MCQs).

---

## 📌 Project Overview
Creating quizzes manually from textbooks or lecture slides is time-consuming for teachers and students. This project automates quiz generation by leveraging **Retrieval-Augmented Generation (RAG)**:
1. **Document Ingestion**: Extracts text from an uploaded PDF.
2. **Chunking & Vector Indexing**: Splits text into chunks and builds a local vector store using **LangChain**.
3. **Local LLM Generation**: Queries a local **Ollama LLM** (`llama3.2` by default) with relevant context chunks to create high-quality multiple-choice questions with 4 options, the correct answer, and detailed explanations.
4. **Interactive Quiz UI**: Displays the quiz on a student-friendly webpage with instant auto-grading.

---

## ✨ Features
- 📄 **PDF Upload & Validation**: Validates PDF file type, checks for 0-byte or corrupted files, and extracts clean text.
- 🔍 **Vector Database Search**: Uses LangChain vector stores (FAISS / InMemory) to retrieve the most relevant sections of the document.
- 🦙 **100% Local & Privacy-Friendly**: Runs entirely locally via Ollama. No API keys or paid services (like OpenAI) required.
- 🎯 **Dynamic Quiz Generation**: Creates unique questions based directly on the uploaded study material.
- 📊 **Instant Grading & Review**: Auto-grades student answers, displays total score, highlights correct/incorrect choices, and provides explanations.
- 🎨 **Responsive Student-Friendly UI**: Clean design built with modern HTML5, CSS3, and JavaScript.

---

## 🛠️ Technologies Used
- **Programming Language**: Python 3.10+
- **Web Framework**: Flask
- **LLM Engine**: Ollama (Local LLM - `llama3.2` / `mistral`)
- **LLM Orchestration**: LangChain (`langchain-ollama`, `langchain-community`, `langchain-core`)
- **Vector Database**: FAISS / In-Memory Vector Store
- **PDF Processing**: PyPDF
- **Frontend**: HTML5, CSS3, JavaScript, FontAwesome

---

## ⚙️ Prerequisites & Requirements
Before running the application, make sure you have:
1. **Python 3.10 or higher** installed on your system.
2. **Ollama** installed locally on your system.
   - Download Ollama from: [https://ollama.com](https://ollama.com)

---

## 🚀 Setup & Installation Instructions

### Step 1: Install & Set Up Ollama
1. Download and install Ollama from [https://ollama.com](https://ollama.com).
2. Start the Ollama server in your terminal:
   ```bash
   ollama serve
   ```
3. Open a new terminal and pull the recommended model (`llama3.2`):
   ```bash
   ollama pull llama3.2
   ```
   *(Alternative lightweight models: `ollama pull mistral` or `ollama pull tinyllama`)*

### Step 2: Clone or Open the Project
Navigate to the project root directory in your terminal:
```bash
cd "a:/AI QU GEN"
```

### Step 3: Create Virtual Environment (Optional but Recommended)
```bash
python -m venv venv
```
Activate the virtual environment:
- **Windows (Command Prompt / PowerShell)**:
  ```powershell
  .\venv\Scripts\activate
  ```
- **Linux / macOS**:
  ```bash
  source venv/bin/activate
  ```

### Step 4: Install Python Dependencies
Install all required packages from `requirements.txt`:
```bash
pip install -r requirements.txt
```

---

## 🏃 Running the Application

1. Make sure **Ollama** is running (`ollama serve`).
2. Start the Flask application:
   ```bash
   python app.py
   ```
3. Open your web browser and navigate to:
   ```
   http://127.0.0.1:5000
   ```

---

## 📖 How to Use the Application

1. **Open Home Page**: Open `http://127.0.0.1:5000` in your web browser.
2. **Check Ollama Status**: Verify that the top badge shows `Connected (Online)`.
3. **Upload PDF**: Click the drop zone or drag and drop your study document (PDF).
4. **Configure Settings**: Select the desired number of questions (e.g., 10 questions) and select the Ollama model.
5. **Click 'Generate Quiz Now'**: The application will process the PDF, index the context into the Vector Store, query Ollama, and generate MCQs.
6. **Attempt Quiz**: On the quiz page, select options A, B, C, or D for each question.
7. **Submit & Review**: Click **Submit Quiz & Grade** to view your score and read explanations.

---

## 📁 Project Architecture & Structure

```
a:/AI QU GEN/
├── app.py                      # Flask main entry point & routing
├── requirements.txt            # Project Python dependencies
├── README.md                   # Comprehensive project documentation
├── .env.example                # Sample environment variables
├── .env                        # Local environment settings
│
├── services/                   # Modular backend services
│   ├── __init__.py
│   ├── pdf_processor.py        # PDF extraction & file validation logic
│   ├── vector_store.py         # Text chunking & vector store indexing
│   └── quiz_generator.py       # Ollama LLM integration & prompt parsing
│
├── templates/                  # HTML templates
│   ├── index.html              # Home page with upload form
│   └── quiz.html               # Interactive quiz page
│
├── static/                     # Static assets
│   └── style.css               # Modern custom styling
│
└── uploads/                    # Temporary storage for uploaded PDFs
```

---

## 🔍 Component Explanation

| Component | File | Function |
|---|---|---|
| **Flask Routes** | `app.py` | Handles incoming HTTP requests (`/upload`, `/generate`, `/quiz`), session state, and exception routing. |
| **PDF Processor** | `services/pdf_processor.py` | Inspects uploaded PDF, checks file constraints, and extracts raw text using `pypdf`. |
| **Vector Store Service** | `services/vector_store.py` | Uses LangChain's `RecursiveCharacterTextSplitter` to chunk document text and builds an in-memory vector database for semantic retrieval. |
| **Quiz Generator** | `services/quiz_generator.py` | Formulates structured JSON prompts for Ollama LLM, sends requests via REST/LangChain, and parses the response into standardized MCQs. |
| **UI Presentation** | `templates/*.html` | Renders a responsive interface with file drag-and-drop, real-time loading feedback, and automatic quiz grading. |

---

## 🎯 Expected Output Example

**Generated Quiz Format**:
```text
Q1. What is Python?
A. Programming Language
B. Database Management System
C. Operating System
D. Web Browser

Correct Answer: A. Programming Language
Explanation: Python is a high-level, interpreted programming language known for readability.
```

---

## 🐛 Common Errors & Troubleshooting

### 1. `Ollama is not running locally at http://localhost:11434`
- **Cause**: The Ollama background process is not running.
- **Solution**: Open terminal and run `ollama serve`.

### 2. `model 'llama3.2' not found`
- **Cause**: The requested model has not been downloaded yet.
- **Solution**: Run `ollama pull llama3.2` in your terminal.

### 3. `No readable text could be extracted from this PDF`
- **Cause**: The uploaded PDF is a scanned image without an OCR text layer or is password protected.
- **Solution**: Upload a PDF that contains selectable text.

### 4. `ModuleNotFoundError` when running `app.py`
- **Cause**: Missing Python dependencies.
- **Solution**: Run `pip install -r requirements.txt`.

---

## 🎓 License & Assignment Notes
This project was developed for a College MCA Assignment demonstrating **AI application development using Flask, RAG (Retrieval-Augmented Generation), LangChain, and Ollama**.
