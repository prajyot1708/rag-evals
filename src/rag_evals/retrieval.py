"""Hybrid retrieval: BM25-style keyword + simple vector, RRF fusion."""
import math, re
from collections import Counter
from .models import Chunk, Retrieved

def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())

def chunk_text(text: str, source: str, size: int = 500, overlap: int = 80) -> list[Chunk]:
    chunks, start, i = [], 0, 0
    while start < len(text):
        end = start + size
        chunks.append(Chunk(id=f"{source}:{i}", text=text[start:end], source=source))
        if end >= len(text): break
        start = end - overlap; i += 1
    return chunks

class HybridRetriever:
    def __init__(self, chunks: list[Chunk], embedder=None):
        # embedder: real dense model (nomic-embed-text). None = offline TF-IDF
        # fallback for tests only, never claimed as semantic search.
        self.chunks, self.embedder = chunks, embedder
        self.doc_vectors = embedder.embed([c.text for c in chunks]) if embedder else None
        self.tf = [Counter(tokenize(c.text)) for c in chunks]
        self.df = Counter()
        for tf in self.tf:
            for t in tf: self.df[t] += 1
        self.n = len(chunks) or 1

    def _bm25(self, query: str) -> list[float]:
        q = tokenize(query); scores = []
        avg_len = sum(sum(tf.values()) for tf in self.tf) / self.n if self.tf else 1
        for tf in self.tf:
            dl = sum(tf.values()) or 1; s = 0.0
            for t in q:
                if t not in tf: continue
                idf = math.log(1 + (self.n - self.df[t] + 0.5) / (self.df[t] + 0.5))
                f = tf[t]; s += idf * f * 2.2 / (f + 1.2 * (0.25 + 0.75 * dl / avg_len))
            scores.append(s)
        return scores

    def _vector(self, query: str) -> list[float]:
        if self.embedder:  # dense semantic search, cosine similarity
            qv = self.embedder.embed([query])[0]
            qn = math.sqrt(sum(v*v for v in qv)) or 1
            return [sum(a*b for a, b in zip(qv, dv)) /
                    (qn * (math.sqrt(sum(v*v for v in dv)) or 1))
                    for dv in self.doc_vectors]
        # Offline fallback only: TF-IDF cosine for tests without Ollama.
        q = Counter(tokenize(query))
        def vec(tf): return {t: c * math.log(1 + self.n / (1 + self.df.get(t, 0))) for t, c in tf.items()}
        qv = vec(q); qn = math.sqrt(sum(v*v for v in qv.values())) or 1
        out = []
        for tf in self.tf:
            dv = vec(tf); dn = math.sqrt(sum(v*v for v in dv.values())) or 1
            out.append(sum(qv.get(t, 0) * dv.get(t, 0) for t in qv) / (qn * dn))
        return out

    def search(self, query: str, k: int = 5) -> list[Retrieved]:
        rankings = []
        for scores in (self._bm25(query), self._vector(query)):
            rankings.append(sorted(range(len(scores)), key=lambda i: -scores[i]))
        fused: dict[int, float] = {}
        for rank_list in rankings:
            for rank, idx in enumerate(rank_list):
                fused[idx] = fused.get(idx, 0) + 1 / (60 + rank + 1)  # RRF
        top = sorted(fused, key=lambda i: -fused[i])[:k]
        return [Retrieved(self.chunks[i], fused[i]) for i in top if fused[i] > 0]
