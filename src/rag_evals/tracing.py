"""Structured tracing, OpenTelemetry/Langfuse-ready."""
import hashlib, json, time, uuid
from dataclasses import dataclass, field, asdict

@dataclass
class Trace:
    trace_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    query_hash: str = ""
    retrieved_ids: list = field(default_factory=list)
    latency_ms: dict = field(default_factory=dict)
    cache_hit: bool = False
    guardrail_blocked: bool = False
    tokens: int = 0
    cost_usd: float = 0.0

    @classmethod
    def start(cls, query: str):
        return cls(query_hash=hashlib.sha256(query.encode()).hexdigest()[:12])

    def emit(self) -> str:
        return json.dumps(asdict(self))

class Timer:
    def __enter__(self): self.t0 = time.time(); return self
    def __exit__(self, *a): self.ms = (time.time() - self.t0) * 1000
