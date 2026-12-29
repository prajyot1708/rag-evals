# RAG Evals

Retrieval-Augmented Generation with hybrid retrieval, evaluation, guardrails, tracing, and caching.

## Features

- Hybrid retrieval: BM25 + dense embeddings (`nomic-embed-text`), Reciprocal Rank Fusion
- Generator LLM: `llama3.2:3b` via local Ollama, temperature 0.1, grounded prompt with citations
- Offline TF-IDF/extractive fallback for tests without Ollama
- Guardrails: prompt-injection patterns and PII redaction
- Evals: Recall@k, MRR, and faithfulness
- Tracing: structured trace per request
- Cache: TTL, model version in key, auth scope in key
- LangGraph flow in `examples/langgraph_rag.py`: typed state, ACL filtering, evidence grading, routing limits, citation check, traces
- Tests and GitHub Actions CI

## Run

```bash
python -m pytest tests -q
ollama pull nomic-embed-text
ollama pull llama3.2:3b
PYTHONPATH=src python -m rag_evals.demo
pip install langgraph rank-bm25 numpy
python examples/langgraph_rag.py
```
