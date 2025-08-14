
# StudyMate — AI-Powered PDF Q&A (RAG) with Streamlit + FAISS + IBM watsonx

An end-to-end Retrieval-Augmented Generation (RAG) app that lets students upload one or more PDFs,
ask natural-language questions, and get grounded answers with source snippets. Built with Streamlit,
PyMuPDF, SentenceTransformers, FAISS, and IBM watsonx foundation models.

## Features
- Multi-PDF upload
- Robust PDF text extraction (PyMuPDF)
- Overlapping chunking for context continuity
- Semantic embeddings with SentenceTransformers (`all-MiniLM-L6-v2`)
- Fast similarity search using FAISS
- LLM answering via IBM watsonx (`mistralai/mixtral-8x7b-instruct-v01` by default)
- Traceable answers with expandable source excerpts
- Session Q&A history + one-click transcript download

## Quickstart

### 1) Create and activate a virtual environment
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate
```

### 2) Install dependencies
```bash
pip install -r requirements.txt
```

### 3) Configure environment
Copy `.env.example` to `.env` and fill in your IBM watsonx credentials:
```
IBM_API_KEY=your_api_key_here
IBM_PROJECT_ID=your_project_id_here
IBM_URL=https://us-south.ml.cloud.ibm.com
MODEL_ID=mistralai/mixtral-8x7b-instruct-v01
```

### 4) Run the app
```bash
streamlit run streamlit_app.py
```

Open the local URL printed by Streamlit in your browser.

## Notes
- If you upload large PDFs, first run will build embeddings and FAISS index (may take time).
- Answers are **grounded** in the retrieved chunks. Expand "Referenced Paragraphs" to verify.
- To switch models, change `MODEL_ID` in `.env` (e.g., a Granite or Llama variant available in watsonx).

## License
MIT
