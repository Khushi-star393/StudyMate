
from typing import List, Tuple
import fitz  # PyMuPDF

def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Extract clean text from a single PDF (bytes)."""
    text_parts: List[str] = []
    with fitz.open(stream=file_bytes, filetype="pdf") as doc:
        for page in doc:
            # get_text("text") preserves reading order reasonably well
            page_text = page.get_text("text")
            text_parts.append(page_text)
    text = "\n".join(text_parts)
    # Basic cleanup
    text = text.replace("\u00a0", " ").strip()
    return text
