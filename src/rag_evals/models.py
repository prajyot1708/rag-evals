from dataclasses import dataclass, field

@dataclass
class Chunk:
    id: str
    text: str
    source: str
    metadata: dict = field(default_factory=dict)

@dataclass
class Retrieved:
    chunk: Chunk
    score: float

@dataclass
class Answer:
    text: str
    citations: list[str]
    trace_id: str
    cache_hit: bool = False
