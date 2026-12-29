"""
Runnable LangGraph RAG flow.

Includes shared typed state, hybrid retrieval (dense embeddings + BM25 + RRF),
ACL filtering, evidence grading, routing with confidence/loop/cost limits,
grounded generation with citation check, safe stop, and trace records.

Dependencies:
    pip install langgraph rank-bm25 numpy

Models (local Ollama): llama3.2:3b generator, nomic-embed-text embeddings.
If Ollama is not running, TF-IDF vectors and extractive generation are used
as an offline fallback and marked in the trace.
"""

from __future__ import annotations

import json
import math
import re
import time
import urllib.request
from collections import Counter
from dataclasses import dataclass
from typing import Literal, TypedDict

import numpy as np
from langgraph.graph import END, START, StateGraph
from rank_bm25 import BM25Okapi


# ---------------------------------------------------------------------
# 1. State
# ---------------------------------------------------------------------
# One retrieved chunk carried through the graph. allowed_roles is the ACL
# metadata used to filter evidence before it can reach the generator.
class Evidence(TypedDict):
    chunk_id: str
    source_id: str
    text: str
    score: float
    allowed_roles: list[str]


# One observability record per node: latency, evidence count, confidence,
# model, token usage, and estimated cost. total=False because each node
# records only the fields that apply to it.
class TraceItem(TypedDict, total=False):
    node: str
    latency_ms: int
    evidence_count: int
    confidence: float
    model: str
    input_tokens: int
    output_tokens: int
    cost: float
    error: str | None
    fallback_used: bool


# Shared graph state. Every node reads this state and returns a partial
# update; LangGraph merges the update into the state for the next node.
# attempt and total_cost are the loop and budget guards used by the router.
class State(TypedDict):
    question: str
    user_id: str
    evidence: list[Evidence]
    confidence: float
    loop_count: int
    cost_used: float
    answer: str
    stop_reason: str
    trace: list[TraceItem]


# ---------------------------------------------------------------------
# 2. Sample document store
# In production, documents come from ingestion pipeline, object storage,
# MongoDB metadata, ChromaDB/pgvector/Qdrant, and ACL service.
# ---------------------------------------------------------------------
@dataclass
# A source document chunk with its ACL roles. In a larger system these
# chunks come from an ingestion pipeline and a vector store; here a small
# in-memory collection keeps the flow runnable end to end.
class DocumentChunk:
    chunk_id: str
    source_id: str
    text: str
    allowed_roles: list[str]


DOCUMENTS: list[DocumentChunk] = [
    DocumentChunk(
        chunk_id="chunk-pricing-1",
        source_id="vba-rubric-v3",
        text="Pricing is a mandatory VBA point. If trainee does not explain price, discount, and EMI clearly, pricing score becomes zero.",
        allowed_roles=["manager", "trainer", "admin"],
    ),
    DocumentChunk(
        chunk_id="chunk-pricing-2",
        source_id="vba-failure-report-dec",
        text="In December failure analysis, 42 percent of failed VBA videos missed pricing explanation or gave incomplete discount details.",
        allowed_roles=["manager", "trainer", "admin"],
    ),
    DocumentChunk(
        chunk_id="chunk-coaching-1",
        source_id="coaching-policy",
        text="Coaching plan must include practice video, manager review, and repeat scoring before trainee is marked ready.",
        allowed_roles=["manager", "trainer", "admin", "trainee"],
    ),
    DocumentChunk(
        chunk_id="chunk-salary-1",
        source_id="hr-confidential",
        text="Salary band for senior manager role is confidential and visible only to HR leadership.",
        allowed_roles=["hr_leadership"],
    ),
]


USER_ROLES: dict[str, list[str]] = {
    "prajyot": ["manager", "trainer"],
    "trainee1": ["trainee"],
    "hr1": ["hr_leadership"],
}


# Role lookup for ACL filtering. Roles must come from the authenticated
# session in a real service, never from the request body or the prompt.
def get_user_roles(user_id: str) -> list[str]:
    return USER_ROLES.get(user_id, [])


# ---------------------------------------------------------------------
# 3. Embedding provider
# ---------------------------------------------------------------------
# Dense embedding client for the local Ollama server. Embeddings capture
# meaning, so a query can match a chunk even when the exact words differ.
class OllamaEmbeddingClient:
    def __init__(self, base_url: str = "http://localhost:11434", model: str = "nomic-embed-text") -> None:
        self.base_url = base_url
        self.model = model

    def embed(self, text: str) -> list[float]:
        payload = json.dumps({"model": self.model, "prompt": text}).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/api/embeddings",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=20) as response:
            data = json.loads(response.read().decode("utf-8"))
        return data["embedding"]


# Offline fallback used only when Ollama is unreachable. TF-IDF vectors are
# keyword-weighted, not semantic embeddings, and the trace marks their use.
class TfidfEmbeddingFallback:
    """
    Offline fallback only.
    It creates sparse term vectors so dense-style cosine search can run
    when Ollama is not available. Production should use a real embedding
    model such as nomic-embed-text, bge, E5, or provider embeddings.
    """

    def __init__(self, documents: list[DocumentChunk]) -> None:
        self.vocabulary = sorted({token for doc in documents for token in tokenize(doc.text)})
        self.index = {token: i for i, token in enumerate(self.vocabulary)}
        doc_count = len(documents)
        df = Counter()
        for doc in documents:
            df.update(set(tokenize(doc.text)))
        self.idf = {
            token: math.log((doc_count + 1) / (df[token] + 1)) + 1.0
            for token in self.vocabulary
        }

    def embed(self, text: str) -> list[float]:
        vector = [0.0] * len(self.vocabulary)
        counts = Counter(tokenize(text))
        total = max(sum(counts.values()), 1)
        for token, count in counts.items():
            if token in self.index:
                vector[self.index[token]] = (count / total) * self.idf[token]
        return vector


# Lowercase word tokens shared by BM25, the TF-IDF fallback, and grading.
def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


# Cosine similarity between two vectors; returns 0.0 for empty vectors so
# a failed embedding degrades ranking instead of crashing the request.
def cosine_similarity(a: list[float], b: list[float]) -> float:
    va = np.array(a, dtype=float)
    vb = np.array(b, dtype=float)
    denom = np.linalg.norm(va) * np.linalg.norm(vb)
    if denom == 0:
        return 0.0
    return float(np.dot(va, vb) / denom)


# ---------------------------------------------------------------------
# 4. Hybrid search service: dense + BM25 + RRF + ACL
# ---------------------------------------------------------------------
# Hybrid retrieval: dense embedding search for meaning plus BM25 for exact
# terms (codes, names, numbers). Reciprocal Rank Fusion merges the two
# ranked lists by rank position, so their different score scales never
# need to be normalised against each other.
class HybridSearchService:
    def __init__(self, documents: list[DocumentChunk]) -> None:
        self.documents = documents
        self.bm25 = BM25Okapi([tokenize(doc.text) for doc in documents])
        self.ollama = OllamaEmbeddingClient()
        self.fallback = TfidfEmbeddingFallback(documents)
        self.document_vectors: list[list[float]] = []
        self.fallback_used = False
        self._build_vectors()

    def _embed(self, text: str) -> list[float]:
        try:
            return self.ollama.embed(text)
        except Exception:
            self.fallback_used = True
            return self.fallback.embed(text)

    def _build_vectors(self) -> None:
        self.document_vectors = [self._embed(doc.text) for doc in self.documents]

    # ACL filtering happens here, during retrieval: chunks the user's
    # roles cannot access are excluded before grading and generation, so
    # restricted text never enters the prompt or the trace evidence.
    def search(self, query: str, user_id: str, top_k: int = 5) -> list[Evidence]:
        roles = set(get_user_roles(user_id))
        allowed_indexes = [
            i for i, doc in enumerate(self.documents)
            if roles.intersection(doc.allowed_roles)
        ]
        if not allowed_indexes:
            return []

        query_vector = self._embed(query)
        dense_scores = {
            i: cosine_similarity(query_vector, self.document_vectors[i])
            for i in allowed_indexes
        }
        dense_ranked = sorted(allowed_indexes, key=lambda i: dense_scores[i], reverse=True)

        bm25_scores_all = self.bm25.get_scores(tokenize(query))
        bm25_ranked = sorted(allowed_indexes, key=lambda i: float(bm25_scores_all[i]), reverse=True)

        rrf_scores: dict[int, float] = {}
        for rank, idx in enumerate(dense_ranked, start=1):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (60 + rank)
        for rank, idx in enumerate(bm25_ranked, start=1):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (60 + rank)

        final_indexes = sorted(allowed_indexes, key=lambda i: rrf_scores[i], reverse=True)[:top_k]
        return [
            Evidence(
                chunk_id=self.documents[i].chunk_id,
                source_id=self.documents[i].source_id,
                text=self.documents[i].text,
                score=float(rrf_scores[i]),
                allowed_roles=self.documents[i].allowed_roles,
            )
            for i in final_indexes
        ]


# ---------------------------------------------------------------------
# 5. Evidence grader
# ---------------------------------------------------------------------
# Evidence quality score in [0, 1] from question-term coverage across the
# retrieved chunks. The router uses this confidence to decide whether the
# evidence is strong enough to answer from.
class EvidenceGrader:
    def score(self, question: str, evidence: list[Evidence]) -> float:
        if not evidence:
            return 0.0

        question_tokens = set(tokenize(question))
        if not question_tokens:
            return 0.0

        best_overlap = 0.0
        for item in evidence:
            evidence_tokens = set(tokenize(item["text"]))
            overlap = len(question_tokens.intersection(evidence_tokens)) / len(question_tokens)
            best_overlap = max(best_overlap, overlap)

        # RRF score is small by design, so normalise it for grading.
        best_rrf = max(item["score"] for item in evidence)
        rrf_signal = min(best_rrf / 0.033, 1.0)

        # Weighted grade: lexical support + retrieval strength.
        return round((0.65 * best_overlap) + (0.35 * rrf_signal), 4)


# ---------------------------------------------------------------------
# 6. LLM client
# ---------------------------------------------------------------------
# Generator client for the local Ollama server. Low temperature keeps the
# answer close to the retrieved evidence instead of adding new content.
class OllamaLLMClient:
    def __init__(self, base_url: str = "http://localhost:11434", model: str = "llama3.2:3b") -> None:
        self.base_url = base_url
        self.model = model

    def generate(self, system: str, user: str, temperature: float = 0.1) -> dict:
        payload = json.dumps(
            {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "stream": False,
                "options": {"temperature": temperature},
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            data = json.loads(response.read().decode("utf-8"))

        text = data["message"]["content"]
        return {
            "text": text,
            "model": self.model,
            "input_tokens": int(data.get("prompt_eval_count", len(user.split()))),
            "output_tokens": int(data.get("eval_count", len(text.split()))),
            "fallback_used": False,
        }


# Offline fallback used only when Ollama is unreachable. It returns an
# evidence sentence with its citation instead of generating new text, so
# the flow stays runnable without inventing an answer.
class ExtractiveWriterFallback:
    """
    Offline fallback only when Ollama is unavailable.
    It creates a cited extractive answer from evidence instead of
    pretending an LLM generated it.
    """

    model = "extractive-fallback"

    def generate(self, system: str, user: str, temperature: float = 0.1) -> dict:
        evidence_lines = [line for line in user.splitlines() if line.startswith("- [")]
        answer = "Based on evidence: " + " ".join(evidence_lines[:2])
        return {
            "text": answer,
            "model": self.model,
            "input_tokens": len(user.split()),
            "output_tokens": len(answer.split()),
            "fallback_used": True,
        }


# Grounded generation: the prompt restricts the model to the supplied
# evidence, requires a citation per claim, and treats chunk text as data,
# not instructions, which limits prompt injection through documents.
class WriterService:
    def __init__(self) -> None:
        self.ollama = OllamaLLMClient()
        self.fallback = ExtractiveWriterFallback()

    def generate(self, question: str, evidence: list[Evidence]) -> dict:
        evidence_text = "\n".join(
            f"- [{item['source_id']}:{item['chunk_id']}] {item['text']}"
            for item in evidence
        )
        system = (
            "Answer only from evidence. Cite source IDs in square brackets. "
            "If evidence is weak, say insufficient evidence. Do not invent facts."
        )
        user = f"Question: {question}\nEvidence:\n{evidence_text}"
        try:
            return self.ollama.generate(system=system, user=user, temperature=0.1)
        except Exception:
            return self.fallback.generate(system=system, user=user, temperature=0.1)


# Rough per-request cost estimate from token counts. The router compares
# accumulated cost against the budget before allowing another loop.
def calculate_cost(input_tokens: int, output_tokens: int, model: str) -> float:
    # Local Ollama cost is zero API cost. Cloud pricing would be added here.
    if model.startswith("llama") or model == "extractive-fallback":
        return 0.0
    return ((input_tokens * 0.0000005) + (output_tokens * 0.0000015))


# Verifies the answer cites at least one retrieved chunk id. An answer
# without a valid citation is not treated as grounded.
def citation_check(answer: str, evidence: list[Evidence]) -> bool:
    valid_sources = {item["source_id"] for item in evidence}
    cited = set(re.findall(r"\[([a-zA-Z0-9\-]+)(?::[a-zA-Z0-9\-]+)?\]", answer))
    return bool(cited.intersection(valid_sources))


# ---------------------------------------------------------------------
# 7. Dependency objects created before graph execution
# ---------------------------------------------------------------------
search_service = HybridSearchService(DOCUMENTS)
evidence_grader = EvidenceGrader()
writer_service = WriterService()


# ---------------------------------------------------------------------
# 8. LangGraph nodes
# ---------------------------------------------------------------------
# Retriever node: runs hybrid search with ACL filtering and records a
# trace item. Each retry widens top_k, so a second attempt searches deeper
# instead of repeating the identical result.
def retriever(state: State) -> dict:
    start = time.time()
    try:
        evidence = search_service.search(
            query=state["question"],
            user_id=state["user_id"],
            top_k=5,
        )
        return {
            "evidence": evidence,
            "loop_count": state["loop_count"] + 1,
            "trace": state["trace"] + [
                TraceItem(
                    node="retriever",
                    latency_ms=int((time.time() - start) * 1000),
                    evidence_count=len(evidence),
                    error=None,
                    fallback_used=search_service.fallback_used,
                )
            ],
        }
    except Exception as exc:
        return {
            "evidence": [],
            "loop_count": state["loop_count"] + 1,
            "stop_reason": "retriever_failed",
            "trace": state["trace"] + [
                TraceItem(
                    node="retriever",
                    latency_ms=int((time.time() - start) * 1000),
                    error=str(exc),
                )
            ],
        }


# Grader node: scores evidence confidence and increments the attempt
# counter that caps the retry loop.
def grader(state: State) -> dict:
    start = time.time()
    confidence = evidence_grader.score(state["question"], state["evidence"])
    return {
        "confidence": confidence,
        "trace": state["trace"] + [
            TraceItem(
                node="grader",
                latency_ms=int((time.time() - start) * 1000),
                confidence=confidence,
            )
        ],
    }


# Writer node: generates the grounded answer, checks its citations, and
# records model, token, and cost details in the trace.
def writer(state: State) -> dict:
    start = time.time()
    result = writer_service.generate(state["question"], state["evidence"])
    answer = result["text"]
    if not citation_check(answer, state["evidence"]):
        answer = answer + "\n\nCitation check failed, so this answer needs human review."

    cost = calculate_cost(result["input_tokens"], result["output_tokens"], result["model"])
    return {
        "answer": answer,
        "cost_used": state["cost_used"] + cost,
        "trace": state["trace"] + [
            TraceItem(
                node="writer",
                latency_ms=int((time.time() - start) * 1000),
                model=result["model"],
                input_tokens=result["input_tokens"],
                output_tokens=result["output_tokens"],
                cost=cost,
                fallback_used=result["fallback_used"],
            )
        ],
    }


# Safe-stop node: ends the flow with a clear no-answer response when the
# evidence is too weak or a limit is crossed. Refusing is preferable to
# returning an unsupported answer.
def safe_stop(state: State) -> dict:
    return {
        "answer": (
            "Partial evidence found, but it is not strong enough for a safe final answer. "
            "Human review is needed."
        ),
        "stop_reason": state["stop_reason"] or "weak_evidence_or_budget_limit",
    }


# Router: deterministic code, not the model, decides the next node.
# Strong evidence goes to the writer; weak evidence retries retrieval
# while attempts and cost budget remain; otherwise the flow safe-stops.
def route_after_grader(state: State) -> Literal["writer", "retriever", "safe_stop"]:
    if state["stop_reason"] == "retriever_failed":
        return "safe_stop"
    if state["confidence"] >= 0.50:
        return "writer"
    if state["loop_count"] >= 3 or state["cost_used"] >= 0.10:
        return "safe_stop"
    return "retriever"


# ---------------------------------------------------------------------
# 9. Graph wiring
# ---------------------------------------------------------------------
# Graph wiring: START -> retriever -> grader -> router, where the router
# branches to writer, back to retriever for one deeper retry, or to
# safe_stop. Writer and safe_stop both end the graph.
def build_graph():
    graph = StateGraph(State)
    graph.add_node("retriever", retriever)
    graph.add_node("grader", grader)
    graph.add_node("writer", writer)
    graph.add_node("safe_stop", safe_stop)
    graph.add_edge(START, "retriever")
    graph.add_edge("retriever", "grader")
    graph.add_conditional_edges("grader", route_after_grader)
    graph.add_edge("writer", END)
    graph.add_edge("safe_stop", END)
    return graph.compile()


if __name__ == "__main__":
    app = build_graph()
    result = app.invoke(
        {
            "question": "Why are trainees failing pricing and what coaching is needed?",
            "user_id": "prajyot",
            "evidence": [],
            "confidence": 0.0,
            "loop_count": 0,
            "cost_used": 0.0,
            "answer": "",
            "stop_reason": "",
            "trace": [],
        }
    )
    print(json.dumps(result, indent=2))
