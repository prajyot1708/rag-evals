from .pipeline import RagPipeline, extractive_llm
from .providers import OllamaEmbedder, OllamaLLM, EMBED_MODEL, LLM_MODEL
from .retrieval import HybridRetriever, chunk_text

DOCS = [
    ("leave-policy", "Employees get 24 days annual leave. Leave must be approved by manager."),
    ("refund-policy", "Refunds are processed within 7 working days to original payment method."),
]
if __name__ == "__main__":
    chunks = [c for src, txt in DOCS for c in chunk_text(txt, src)]
    try:  # real local models via Ollama
        embedder, llm = OllamaEmbedder(), OllamaLLM()
        retriever = HybridRetriever(chunks, embedder=embedder)
        print(f"Models: embeddings={EMBED_MODEL}, llm={LLM_MODEL} (local Ollama)")
    except Exception as e:
        print(f"Ollama not reachable ({e}); offline fallback, no model claimed.")
        retriever, llm = HybridRetriever(chunks), extractive_llm
    print(RagPipeline(retriever, llm).answer("How many days annual leave?"))
