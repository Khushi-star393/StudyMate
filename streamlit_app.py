
import io
import time
import streamlit as st
from typing import List, Dict

from studymate.config import settings
from studymate.pdf_loader import extract_text_from_pdf
from studymate.chunker import chunk_text
from studymate.retrieval import Retriever
from studymate.llm_watsonx import generate_answer
from studymate.utils import format_chunks_for_display

st.set_page_config(page_title="StudyMate — PDF Q&A", page_icon="📘", layout="wide")

with open("assets/style.css", "r", encoding="utf-8") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

st.title("📘 StudyMate")
st.caption("Ask questions about your PDFs and get grounded answers with sources.")

# Sidebar: creds status
with st.sidebar:
    st.header("Settings")
    ready = settings.is_watsonx_ready
    st.markdown(f"**watsonx status:** {'✅ configured' if ready else '❌ missing'}")
    st.write("Model:", settings.model_id)
    st.divider()
    st.write("1) Upload PDFs ➜ 2) Ask a question ➜ 3) Expand sources below the answer.")

# Session state
if "retriever" not in st.session_state:
    st.session_state.retriever = None
if "qa_history" not in st.session_state:
    st.session_state.qa_history = []

uploaded_files = st.file_uploader("Upload one or more academic PDFs", type=["pdf"], accept_multiple_files=True)

build_btn = st.button("Build/Search Index", type="primary", disabled=(not uploaded_files))

status = st.empty()
if build_btn and uploaded_files:
    status.info("Extracting and indexing… this may take a bit for large PDFs.")
    all_chunks: List[Dict] = []
    for f in uploaded_files:
        try:
            text = extract_text_from_pdf(f.read())
            doc_chunks = chunk_text(text, chunk_size=500, overlap=100)
            # attach simple provenance
            for c in doc_chunks:
                c["source"] = f.name
            all_chunks.extend(doc_chunks)
        except Exception as e:
            st.error(f"Failed to process {f.name}: {e}")
    if not all_chunks:
        status.error("No text extracted from the PDFs.")
    else:
        retriever = Retriever()
        retriever.build(all_chunks)
        st.session_state.retriever = retriever
        status.success(f"Indexed {len(all_chunks)} chunks from {len(uploaded_files)} PDF(s). You can start asking questions!" )
        time.sleep(0.5)
        status.empty()

st.divider()
q = st.text_input("Your question", placeholder="e.g., What is overfitting? How does PCA work?" )
ask = st.button("Answer from my PDFs", disabled=(st.session_state.retriever is None or not q.strip()))

if ask and q.strip():
    r = st.session_state.retriever.query(q, top_k=3)
    if not r:
        st.warning("No relevant context found in your PDFs.")
    else:
        try:
            answer = generate_answer(q, r)
            st.session_state.qa_history.append({
                "q": q,
                "a": answer,
                "ctx": r,
            })
            with st.container():
                st.subheader("Answer")
                st.markdown(f"<div class='response-card'>{answer}</div>", unsafe_allow_html=True)
                with st.expander("Referenced Paragraphs"):
                    st.text(format_chunks_for_display(r))
        except Exception as e:
            st.error(f"LLM error: {e}")

# History
if st.session_state.qa_history:
    st.divider()
    st.subheader("Q&A History")
    for i, item in enumerate(reversed(st.session_state.qa_history), start=1):
        st.markdown(f"**Q{i}.** {item['q']}")
        st.markdown(f"<div class='response-card'>{item['a']}</div>", unsafe_allow_html=True)
        with st.expander("Referenced Paragraphs"):
            st.text(format_chunks_for_display(item["ctx"]))

    # Download transcript
    transcript = io.StringIO()
    for i, item in enumerate(st.session_state.qa_history, start=1):
        transcript.write(f"Q{i}: {item['q']}\n")
        transcript.write(f"A{i}: {item['a']}\n\n")
    st.download_button("Download Q&A History", transcript.getvalue(), file_name="studymate_transcript.txt")
