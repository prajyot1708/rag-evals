# RAG Evals — Senior Applied AI Project

Production-style Retrieval-Augmented Generation with **evals, guardrails, tracing, caching, and failure recovery**.
Built to show senior backend + applied AI engineering, not a demo chatbot.

## Problem companies face
RAG answers look good in demos, then fail in production:
- Hallucinated answers with no source
- Wrong document retrieved (bad chunking / no hybrid search)
- Prompt injection through documents
- No way to measure quality before release
- High latency and cost, no cache
- No trace when a user reports a bad answer

This project solves each one with a measurable control.

## Architecture
```
User Query
  -> Guardrail (injection / PII check)
  -> Cache (exact + semantic, auth-scoped key)
  -> Hybrid Retrieval (BM25 + vector, RRF fusion)
  -> Reranker
  -> Context Builder (citations, token budget)
  -> LLM (provider-agnostic, timeout + retry)
  -> Answer Validator (groundedness, citation check)
  -> Trace (latency, cost, tokens, retrieved ids)
  -> Response with citations
Offline: Eval dataset -> Retrieval metrics + Answer metrics -> CI gate
```

## Features
- Hybrid retrieval: BM25 + dense embeddings (`nomic-embed-text`), Reciprocal Rank Fusion
- Generator LLM: `llama3.2:3b` via local Ollama, temperature 0.1, grounded prompt with citations
- offline TF-IDF/extractive fallback exists only for tests without Ollama and is never claimed as a model
- Chunking with overlap, metadata, source tracking
- Guardrails: prompt-injection patterns, PII redaction
- Groundedness check: answer must cite retrieved chunks
- Evals: Recall@k, MRR, faithfulness, answer relevance (LLM-judge interface)
- Tracing: structured trace per request (OpenTelemetry-ready)
- Cache: TTL, model-version in key, auth scope in key
- Failure recovery: LLM timeout, retry with backoff, fallback answer
- Tests: unit tests for retrieval, guardrails, evals, cache

## Quick start
```bash
python -m pytest tests -q
ollama pull nomic-embed-text && ollama pull llama3.2:3b
PYTHONPATH=src python -m rag_evals.demo
```

## Roadmap
- [x] Skeleton: retrieval, guardrails, evals, cache, tracing, tests
- [x] Real embeddings (`nomic-embed-text`) + real LLM (`llama3.2:3b`) via Ollama
- [ ] Chroma/Qdrant vector database persistence
- [ ] LangGraph agent: rewrite query -> retrieve -> grade -> answer
- [ ] Langfuse / OpenTelemetry exporter
- [ ] FastAPI service + Docker
- [ ] Eval CI gate on GitHub Actions
- [ ] MCP server exposing retrieval/eval tools
- [ ] A2A multi-agent layer

