"""
Runnable LangGraph RAG flow.

The flow answers a question from a small document collection.
It uses hybrid retrieval, ACL filtering, evidence grading, routing
limits, grounded generation with a citation check, a safe stop, and
trace records for every step.

Dependencies:
    pip install langgraph rank-bm25 numpy

Models (local Ollama):
    Generator: llama3.2:3b
    Embeddings: nomic-embed-text

If Ollama is not running, simple offline fallbacks are used and the
trace marks that a fallback was used.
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
# Evidence is one retrieved chunk.
# allowed_roles says which user roles may see this chunk.
class Evidence(TypedDict):
    chunk_id: str
    source_id: str
    text: str
    score: float
    allowed_roles: list[str]


# TraceItem is one record of what a node did.
# It stores time taken, evidence count, confidence, model name,
# token counts, cost, and whether a fallback was used.
# total=False means a node fills only the fields that apply to it.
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


# State is the shared data passed from node to node.
# Each node reads the state and returns only the fields it changed.
# LangGraph merges those changes into the state.
# loop_count and cost_used are the safety limits used by the router.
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
# 2. Sample documents
# In a larger system, documents come from an ingestion pipeline and a
# vector store. Here a small in-memory list keeps the flow runnable.
# ---------------------------------------------------------------------
@dataclass
class DocumentChunk:
    chunk_id: str
    source_id: str
    text: str
    allowed_roles: list[str]


DOCUMENTS: list[DocumentChunk] = [
    DocumentChunk(
        chunk_id="chunk-refund-1",
        source_id="refund-policy-v2",
        text="Refunds are issued to the original payment method within seven business days after the returned item passes inspection.",
        allowed_roles=["support", "admin"],
    ),
    DocumentChunk(
        chunk_id="chunk-refund-2",
        source_id="support-guide",
        text="If a refund is delayed beyond seven business days, support should check the payment status and escalate to the payments team.",
        allowed_roles=["support", "admin", "viewer"],
    ),
    DocumentChunk(
        chunk_id="chunk-warranty-1",
        source_id="warranty-policy",
        text="The standard warranty covers manufacturing defects for one year from the purchase date and excludes accidental damage.",
        allowed_roles=["support", "admin", "viewer"],
    ),
    DocumentChunk(
        chunk_id="chunk-finance-1",
        source_id="finance-confidential",
        text="Quarterly revenue forecasts are confidential and visible only to finance leadership.",
        allowed_roles=["finance_leadership"],
    ),
]


USER_ROLES: dict[str, list[str]] = {
    "user1": ["support"],
    "user2": ["viewer"],
    "finance1": ["finance_leadership"],
}


# Returns the roles for a user.
# In a real service, roles come from the signed-in session.
# They must never come from the request body or from the prompt.
def get_user_roles(user_id: str) -> list[str]:
    if user_id in USER_ROLES:
        return USER_ROLES[user_id]
    return []


# Splits text into simple lowercase words.
# BM25, the TF-IDF fallback, and the grader all use the same words.
def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return words


# Sends one JSON request and returns the JSON response.
# Both Ollama clients use this helper.
def post_json(url: str, payload: dict, timeout_seconds: int) -> dict:
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
        response_text = response.read().decode("utf-8")
    data = json.loads(response_text)
    return data


# ---------------------------------------------------------------------
# 3. Embedding providers
# ---------------------------------------------------------------------
# Dense embeddings capture meaning.
# A question can match a chunk even when the exact words are different.
class OllamaEmbeddingClient:
    def __init__(self, base_url: str = "http://localhost:11434", model: str = "nomic-embed-text") -> None:
        self.base_url = base_url
        self.model = model

    def embed(self, text: str) -> list[float]:
        payload = {"model": self.model, "prompt": text}
        url = self.base_url + "/api/embeddings"
        data = post_json(url, payload, timeout_seconds=20)
        return data["embedding"]


# Offline fallback, used only when Ollama is not reachable.
# TF-IDF gives each word a weight based on how rare the word is.
# These vectors are keyword based. They are not semantic embeddings.
class TfidfEmbeddingFallback:
    def __init__(self, documents: list[DocumentChunk]) -> None:
        # Step 1: collect every word used in the documents.
        all_words = set()
        for document in documents:
            words = tokenize(document.text)
            for word in words:
                all_words.add(word)

        # Step 2: give every word a fixed position in the vector.
        self.vocabulary = sorted(all_words)
        self.word_index = {}
        position = 0
        for word in self.vocabulary:
            self.word_index[word] = position
            position = position + 1

        # Step 3: count in how many documents each word appears.
        document_count = len(documents)
        word_document_count = Counter()
        for document in documents:
            unique_words = set(tokenize(document.text))
            for word in unique_words:
                word_document_count[word] = word_document_count[word] + 1

        # Step 4: rare words get a higher weight than common words.
        self.word_weight = {}
        for word in self.vocabulary:
            count = word_document_count[word]
            weight = math.log((document_count + 1) / (count + 1)) + 1.0
            self.word_weight[word] = weight

    def embed(self, text: str) -> list[float]:
        # Start with a vector full of zeros.
        vector = []
        for word in self.vocabulary:
            vector.append(0.0)

        # Count how many times each word appears in the text.
        word_counts = Counter(tokenize(text))
        total_words = sum(word_counts.values())
        if total_words == 0:
            total_words = 1

        # Fill the vector position of each known word.
        for word in word_counts:
            if word in self.word_index:
                position = self.word_index[word]
                frequency = word_counts[word] / total_words
                vector[position] = frequency * self.word_weight[word]
        return vector


# Cosine similarity compares the direction of two vectors.
# A higher value means the two texts are more similar.
# Empty vectors return 0.0 instead of raising an error.
def cosine_similarity(vector_a: list[float], vector_b: list[float]) -> float:
    array_a = np.array(vector_a, dtype=float)
    array_b = np.array(vector_b, dtype=float)
    length_a = np.linalg.norm(array_a)
    length_b = np.linalg.norm(array_b)
    if length_a == 0 or length_b == 0:
        return 0.0
    similarity = np.dot(array_a, array_b) / (length_a * length_b)
    return float(similarity)


# ---------------------------------------------------------------------
# 4. Hybrid search: dense search + BM25 + RRF + ACL
# ---------------------------------------------------------------------
# Dense search finds chunks with similar meaning.
# BM25 finds chunks with the exact words, such as codes and numbers.
# Reciprocal Rank Fusion (RRF) merges the two ranked lists.
# RRF uses rank position, so the two score scales do not need to match.
class HybridSearchService:
    def __init__(self, documents: list[DocumentChunk]) -> None:
        self.documents = documents
        self.ollama = OllamaEmbeddingClient()
        self.fallback = TfidfEmbeddingFallback(documents)
        self.fallback_used = False

        # Prepare BM25 with the words of every document.
        tokenized_documents = []
        for document in documents:
            tokenized_documents.append(tokenize(document.text))
        self.bm25 = BM25Okapi(tokenized_documents)

        # Prepare one vector for every document.
        self.document_vectors = []
        for document in documents:
            vector = self.embed_text(document.text)
            self.document_vectors.append(vector)

    # Uses Ollama embeddings first.
    # If Ollama is not reachable, uses the TF-IDF fallback.
    def embed_text(self, text: str) -> list[float]:
        try:
            return self.ollama.embed(text)
        except Exception:
            self.fallback_used = True
            return self.fallback.embed(text)

    # Returns the indexes of documents the user is allowed to see.
    # This ACL check runs during retrieval, before grading and before
    # generation, so restricted text never reaches the model.
    def find_allowed_indexes(self, user_id: str) -> list[int]:
        user_roles = get_user_roles(user_id)
        allowed_indexes = []
        index = 0
        for document in self.documents:
            if self.user_can_see(user_roles, document):
                allowed_indexes.append(index)
            index = index + 1
        return allowed_indexes

    def user_can_see(self, user_roles: list[str], document: DocumentChunk) -> bool:
        for role in user_roles:
            if role in document.allowed_roles:
                return True
        return False

    # Sorts document indexes by score, highest score first.
    def sort_by_score(self, indexes: list[int], scores: dict[int, float]) -> list[int]:
        def score_of(index: int) -> float:
            return scores[index]

        sorted_indexes = sorted(indexes, key=score_of, reverse=True)
        return sorted_indexes

    # Adds RRF points for one ranked list.
    # Rank 1 gets 1/61 points, rank 2 gets 1/62 points, and so on.
    def add_rrf_points(self, ranked_indexes: list[int], rrf_scores: dict[int, float]) -> None:
        rank = 1
        for index in ranked_indexes:
            points = 1.0 / (60 + rank)
            if index in rrf_scores:
                rrf_scores[index] = rrf_scores[index] + points
            else:
                rrf_scores[index] = points
            rank = rank + 1

    def search(self, query: str, user_id: str, top_k: int = 5) -> list[Evidence]:
        # Step 1: keep only the documents this user may see.
        allowed_indexes = self.find_allowed_indexes(user_id)
        if len(allowed_indexes) == 0:
            return []

        # Step 2: dense search. Compare the question vector with
        # every allowed document vector.
        query_vector = self.embed_text(query)
        dense_scores = {}
        for index in allowed_indexes:
            document_vector = self.document_vectors[index]
            dense_scores[index] = cosine_similarity(query_vector, document_vector)
        dense_ranked = self.sort_by_score(allowed_indexes, dense_scores)

        # Step 3: BM25 keyword search over the same allowed documents.
        bm25_all_scores = self.bm25.get_scores(tokenize(query))
        bm25_scores = {}
        for index in allowed_indexes:
            bm25_scores[index] = float(bm25_all_scores[index])
        bm25_ranked = self.sort_by_score(allowed_indexes, bm25_scores)

        # Step 4: merge both rankings with RRF.
        rrf_scores = {}
        self.add_rrf_points(dense_ranked, rrf_scores)
        self.add_rrf_points(bm25_ranked, rrf_scores)

        # Step 5: take the best documents and build evidence items.
        final_ranked = self.sort_by_score(allowed_indexes, rrf_scores)
        best_indexes = final_ranked[:top_k]

        evidence_list = []
        for index in best_indexes:
            document = self.documents[index]
            evidence_item = Evidence(
                chunk_id=document.chunk_id,
                source_id=document.source_id,
                text=document.text,
                score=float(rrf_scores[index]),
                allowed_roles=document.allowed_roles,
            )
            evidence_list.append(evidence_item)
        return evidence_list


# ---------------------------------------------------------------------
# 5. Evidence grader
# ---------------------------------------------------------------------
# The grader gives a confidence score between 0 and 1.
# It checks how many question words appear in the best chunk,
# and it also looks at the retrieval score.
# The router uses this confidence to decide the next step.
class EvidenceGrader:
    def score(self, question: str, evidence: list[Evidence]) -> float:
        if len(evidence) == 0:
            return 0.0

        question_words = set(tokenize(question))
        if len(question_words) == 0:
            return 0.0

        # Find the chunk that covers the most question words.
        best_overlap = 0.0
        best_rrf_score = 0.0
        for item in evidence:
            evidence_words = set(tokenize(item["text"]))
            common_words = question_words.intersection(evidence_words)
            overlap = len(common_words) / len(question_words)
            if overlap > best_overlap:
                best_overlap = overlap
            if item["score"] > best_rrf_score:
                best_rrf_score = item["score"]

        # RRF scores are small numbers, so scale the best one to 0..1.
        rrf_signal = best_rrf_score / 0.033
        if rrf_signal > 1.0:
            rrf_signal = 1.0

        # Word coverage matters more than the retrieval score.
        confidence = (0.65 * best_overlap) + (0.35 * rrf_signal)
        return round(confidence, 4)


# ---------------------------------------------------------------------
# 6. Answer generation
# ---------------------------------------------------------------------
# Generator client for the local Ollama server.
# Low temperature keeps the answer close to the evidence.
class OllamaLLMClient:
    def __init__(self, base_url: str = "http://localhost:11434", model: str = "llama3.2:3b") -> None:
        self.base_url = base_url
        self.model = model

    def generate(self, system: str, user: str, temperature: float = 0.1) -> dict:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "options": {"temperature": temperature},
        }
        url = self.base_url + "/api/chat"
        data = post_json(url, payload, timeout_seconds=60)

        answer_text = data["message"]["content"]

        if "prompt_eval_count" in data:
            input_tokens = int(data["prompt_eval_count"])
        else:
            input_tokens = len(user.split())

        if "eval_count" in data:
            output_tokens = int(data["eval_count"])
        else:
            output_tokens = len(answer_text.split())

        result = {
            "text": answer_text,
            "model": self.model,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "fallback_used": False,
        }
        return result


# Offline fallback, used only when Ollama is not reachable.
# It returns evidence lines with citations.
# It does not invent new text.
class ExtractiveWriterFallback:
    model = "extractive-fallback"

    def generate(self, system: str, user: str, temperature: float = 0.1) -> dict:
        # Evidence lines in the prompt start with "- [".
        evidence_lines = []
        for line in user.splitlines():
            if line.startswith("- ["):
                evidence_lines.append(line)

        first_two_lines = evidence_lines[:2]
        answer_text = "Based on evidence: " + " ".join(first_two_lines)

        result = {
            "text": answer_text,
            "model": self.model,
            "input_tokens": len(user.split()),
            "output_tokens": len(answer_text.split()),
            "fallback_used": True,
        }
        return result


# WriterService builds the grounded prompt and calls the generator.
# The prompt says: answer only from evidence, cite the source,
# and do not invent facts. Chunk text is data, not instructions.
class WriterService:
    def __init__(self) -> None:
        self.ollama = OllamaLLMClient()
        self.fallback = ExtractiveWriterFallback()

    # Formats evidence as lines like:
    # - [refund-policy-v2:chunk-refund-1] Refunds are issued...
    def format_evidence(self, evidence: list[Evidence]) -> str:
        lines = []
        for item in evidence:
            line = "- [" + item["source_id"] + ":" + item["chunk_id"] + "] " + item["text"]
            lines.append(line)
        evidence_text = "\n".join(lines)
        return evidence_text

    def generate(self, question: str, evidence: list[Evidence]) -> dict:
        evidence_text = self.format_evidence(evidence)
        system_prompt = (
            "Answer only from evidence. Cite source IDs in square brackets. "
            "If evidence is weak, say insufficient evidence. Do not invent facts."
        )
        user_prompt = "Question: " + question + "\nEvidence:\n" + evidence_text
        try:
            return self.ollama.generate(
                system=system_prompt,
                user=user_prompt,
                temperature=0.1,
            )
        except Exception:
            return self.fallback.generate(
                system=system_prompt,
                user=user_prompt,
                temperature=0.1,
            )


# Simple cost estimate from token counts.
# Local models cost nothing here. Hosted model rates go in this place.
def calculate_cost(input_tokens: int, output_tokens: int, model: str) -> float:
    if model.startswith("llama"):
        return 0.0
    if model == "extractive-fallback":
        return 0.0
    input_cost = input_tokens * 0.0000005
    output_cost = output_tokens * 0.0000015
    return input_cost + output_cost


# Checks that the answer cites at least one retrieved source.
# An answer with no valid citation is not treated as grounded.
def citation_check(answer: str, evidence: list[Evidence]) -> bool:
    valid_source_ids = set()
    for item in evidence:
        valid_source_ids.add(item["source_id"])

    cited_source_ids = set()
    matches = re.findall(r"\[([a-zA-Z0-9\-]+)(?::[a-zA-Z0-9\-]+)?\]", answer)
    for match in matches:
        cited_source_ids.add(match)

    common_ids = cited_source_ids.intersection(valid_source_ids)
    if len(common_ids) > 0:
        return True
    return False


# ---------------------------------------------------------------------
# 7. Services used by the graph nodes
# ---------------------------------------------------------------------
search_service = HybridSearchService(DOCUMENTS)
evidence_grader = EvidenceGrader()
writer_service = WriterService()


# Builds one trace record for a node.
# latency_ms is how long the node took, in milliseconds.
def make_trace_item(node_name: str, start_time: float) -> TraceItem:
    elapsed_seconds = time.time() - start_time
    trace_item = TraceItem(
        node=node_name,
        latency_ms=int(elapsed_seconds * 1000),
    )
    return trace_item


# Returns a new trace list with one more record added.
# The old list is not changed in place.
def add_trace_item(old_trace: list[TraceItem], new_item: TraceItem) -> list[TraceItem]:
    new_trace = []
    for item in old_trace:
        new_trace.append(item)
    new_trace.append(new_item)
    return new_trace


# ---------------------------------------------------------------------
# 8. Graph nodes
# ---------------------------------------------------------------------
# Retriever node: searches for evidence for the question.
# ACL filtering happens inside the search.
# loop_count increases on every visit, so retries stay limited.
def retriever(state: State) -> dict:
    start_time = time.time()
    try:
        evidence = search_service.search(
            query=state["question"],
            user_id=state["user_id"],
            top_k=5,
        )
        trace_item = make_trace_item("retriever", start_time)
        trace_item["evidence_count"] = len(evidence)
        trace_item["error"] = None
        trace_item["fallback_used"] = search_service.fallback_used

        update = {
            "evidence": evidence,
            "loop_count": state["loop_count"] + 1,
            "trace": add_trace_item(state["trace"], trace_item),
        }
        return update
    except Exception as error:
        trace_item = make_trace_item("retriever", start_time)
        trace_item["error"] = str(error)

        update = {
            "evidence": [],
            "loop_count": state["loop_count"] + 1,
            "stop_reason": "retriever_failed",
            "trace": add_trace_item(state["trace"], trace_item),
        }
        return update


# Grader node: scores how strong the evidence is.
# The score is saved as confidence in the state.
def grader(state: State) -> dict:
    start_time = time.time()
    confidence = evidence_grader.score(state["question"], state["evidence"])

    trace_item = make_trace_item("grader", start_time)
    trace_item["confidence"] = confidence

    update = {
        "confidence": confidence,
        "trace": add_trace_item(state["trace"], trace_item),
    }
    return update


# Writer node: generates the answer from the evidence.
# It also checks citations and records model, tokens, and cost.
def writer(state: State) -> dict:
    start_time = time.time()
    result = writer_service.generate(state["question"], state["evidence"])

    answer = result["text"]
    has_valid_citation = citation_check(answer, state["evidence"])
    if has_valid_citation == False:
        answer = answer + "\n\nCitation check failed, so this answer needs human review."

    cost = calculate_cost(
        result["input_tokens"],
        result["output_tokens"],
        result["model"],
    )

    trace_item = make_trace_item("writer", start_time)
    trace_item["model"] = result["model"]
    trace_item["input_tokens"] = result["input_tokens"]
    trace_item["output_tokens"] = result["output_tokens"]
    trace_item["cost"] = cost
    trace_item["fallback_used"] = result["fallback_used"]

    update = {
        "answer": answer,
        "cost_used": state["cost_used"] + cost,
        "trace": add_trace_item(state["trace"], trace_item),
    }
    return update


# Safe-stop node: ends the flow without a final answer.
# This is used when evidence is weak or a limit is crossed.
# A clear no-answer is better than an unsupported answer.
def safe_stop(state: State) -> dict:
    if state["stop_reason"]:
        stop_reason = state["stop_reason"]
    else:
        stop_reason = "weak_evidence_or_budget_limit"

    update = {
        "answer": (
            "Partial evidence found, but it is not strong enough for a safe final answer. "
            "Human review is needed."
        ),
        "stop_reason": stop_reason,
    }
    return update


# Router: plain code decides the next node. The model does not decide.
# Strong evidence goes to the writer.
# Weak evidence retries retrieval, but only within the limits.
# After the limits, the flow goes to safe stop.
def route_after_grader(state: State) -> Literal["writer", "retriever", "safe_stop"]:
    if state["stop_reason"] == "retriever_failed":
        return "safe_stop"
    if state["confidence"] >= 0.50:
        return "writer"
    if state["loop_count"] >= 3:
        return "safe_stop"
    if state["cost_used"] >= 0.10:
        return "safe_stop"
    return "retriever"


# ---------------------------------------------------------------------
# 9. Graph wiring
# START -> retriever -> grader -> router
# Router sends the flow to writer, back to retriever, or to safe_stop.
# Writer and safe_stop both end the graph.
# ---------------------------------------------------------------------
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

    app = graph.compile()
    return app


if __name__ == "__main__":
    app = build_graph()
    starting_state = {
        "question": "How long does a refund take and what happens if it is delayed?",
        "user_id": "user1",
        "evidence": [],
        "confidence": 0.0,
        "loop_count": 0,
        "cost_used": 0.0,
        "answer": "",
        "stop_reason": "",
        "trace": [],
    }
    result = app.invoke(starting_state)
    print(json.dumps(result, indent=2))
