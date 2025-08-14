
from typing import List, Dict
import numpy as np
from .embeddings import Embeddings
from .indexer import FaissIndex

class Retriever:
    def __init__(self, embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.embedder = Embeddings(embed_model)
        self.index = None

    def build(self, chunks: List[Dict]):
        texts = [c["text"] for c in chunks]
        embs = self.embedder.encode(texts)
        dim = embs.shape[1]
        self.index = FaissIndex(dim)
        # add with metadata
        metas = [{"text": c["text"], "chunk_id": c["id"]} for c in chunks]
        self.index.add(embs, metas)

    def query(self, question: str, top_k: int = 3) -> List[Dict]:
        qvec = self.embedder.encode([question])
        results = self.index.search(qvec, top_k=top_k)
        return results
