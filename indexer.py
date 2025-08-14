
from typing import List, Tuple, Dict, Any
import faiss
import numpy as np

class FaissIndex:
    def __init__(self, dim: int):
        self.index = faiss.IndexFlatIP(dim)  # cosine if vectors are normalized
        self.meta: List[Dict[str, Any]] = []
        self._dim = dim

    def add(self, embeddings: np.ndarray, metas: List[Dict]):
        assert embeddings.shape[0] == len(metas)
        self.index.add(embeddings)
        self.meta.extend(metas)

    def search(self, query_vec: np.ndarray, top_k: int = 3) -> List[Dict]:
        if query_vec.ndim == 1:
            query_vec = query_vec[None, :]
        scores, idxs = self.index.search(query_vec, top_k)
        results: List[Dict] = []
        for rank, (i, score) in enumerate(zip(idxs[0], scores[0])):
            if i == -1:
                continue
            m = self.meta[i].copy()
            m.update({"_score": float(score), "_rank": int(rank), "_index": int(i)})
            results.append(m)
        return results
