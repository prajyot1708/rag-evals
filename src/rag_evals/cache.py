"""Auth-scoped, model-versioned TTL cache."""
import hashlib, time

class AnswerCache:
    def __init__(self, ttl_seconds: int = 3600):
        self.ttl = ttl_seconds; self.store: dict[str, tuple[float, object]] = {}

    def _key(self, query: str, auth_scope: str, model_version: str) -> str:
        raw = f"{auth_scope}|{model_version}|{' '.join(query.lower().split())}"
        return hashlib.sha256(raw.encode()).hexdigest()

    def get(self, query, auth_scope, model_version):
        item = self.store.get(self._key(query, auth_scope, model_version))
        if not item: return None
        ts, val = item
        return val if time.time() - ts < self.ttl else None

    def set(self, query, auth_scope, model_version, value):
        self.store[self._key(query, auth_scope, model_version)] = (time.time(), value)
