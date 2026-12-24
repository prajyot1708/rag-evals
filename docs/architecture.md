# Architecture Decisions

## Why hybrid retrieval?
Vector search finds meaning, BM25 finds exact terms (IDs, names, codes).
RRF fusion needs no score normalisation and is robust.

## Why evals first?
Without Recall@k and faithfulness, every prompt change is a guess.
CI gate: fail build if Recall@5 drops below threshold.

## Cache key
`hash(auth_scope + model_version + normalized_query)`
Prevents leaking one user's answer to another, and stale answers after model change.

## Guardrails
Documents are untrusted input. Injection patterns in retrieved text are stripped,
and the system prompt treats context as data, not instructions.

## Tracing
Every request emits: query hash, retrieved chunk ids, latency per stage,
tokens, cost estimate, cache hit/miss, guardrail verdict.
Export to Langfuse/OpenTelemetry in roadmap.
