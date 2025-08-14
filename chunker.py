
from typing import List, Dict

def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> List[Dict]:
    """Split text into overlapping word chunks; returns list of dicts with 'text' and 'meta'."""
    words = text.split()
    chunks = []
    i = 0
    chunk_id = 0
    while i < len(words):
        chunk_words = words[i:i+chunk_size]
        chunk_text = " ".join(chunk_words)
        chunks.append({
            "id": chunk_id,
            "text": chunk_text,
        })
        chunk_id += 1
        i += max(1, chunk_size - overlap)
    return chunks
