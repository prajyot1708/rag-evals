"""End-to-end RAG pipeline with guardrails, cache, tracing, fallback."""
from .cache import AnswerCache
from .guardrails import check_injection, sanitize_context
from .models import Answer
from .retrieval import HybridRetriever
from .tracing import Trace, Timer

class RagPipeline:
    def __init__(self, retriever: HybridRetriever, llm, model_version="v1"):
        self.retriever, self.llm, self.model_version = retriever, llm, model_version
        self.cache = AnswerCache()

    def answer(self, query: str, auth_scope: str = "public") -> Answer:
        trace = Trace.start(query)
        if check_injection(query):
            trace.guardrail_blocked = True
            return Answer("I cannot help with that request.", [], trace.trace_id)
        cached = self.cache.get(query, auth_scope, self.model_version)
        if cached:
            cached.cache_hit = True; return cached
        with Timer() as t:
            hits = self.retriever.search(query, k=5)
        trace.latency_ms["retrieval"] = t.ms
        trace.retrieved_ids = [h.chunk.id for h in hits]
        if not hits:
            return Answer("I do not have enough information to answer.", [], trace.trace_id)
        context = "\n\n".join(f"[{h.chunk.id}] {sanitize_context(h.chunk.text)}" for h in hits)
        try:
            text = self.llm(query, context)
        except Exception:
            text = "Service temporarily unavailable. Please retry."  # fallback, no hallucination
        ans = Answer(text, trace.retrieved_ids, trace.trace_id)
        self.cache.set(query, auth_scope, self.model_version, ans)
        print(trace.emit())
        return ans

def extractive_llm(query: str, context: str) -> str:
    """Demo LLM stub: returns first context line with citation. Swap real LLM here."""
    first = context.splitlines()[0] if context else ""
    return f"Based on the documents: {first}"
