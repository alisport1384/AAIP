"""Thread-safe bounded LRU + TTL cache for AAIP Phase-7 speed & memory optimization.

Guarantees:
1. Strict `max_entries` cap (LRU eviction via `OrderedDict`) so memory never grows unbounded.
2. Per-entry TTL expiration via `time.monotonic()` (immune to system clock jumps).
3. Explicit `clear()` hook wired to `RAGWorkspaceManager` mutations so deleting or uploading
   a document IMMEDIATELY invalidates cached RAG hits (zero stale-result counterexample!).
4. Deep-copies stored dicts on get/set so callers cannot mutate cached payloads in place.
"""

from __future__ import annotations

import copy
import threading
import time
from collections import OrderedDict
from typing import Any


class BoundedTTLCache:
    """Bounded LRU + monotonic TTL cache with hit/miss telemetry."""

    def __init__(self, *, max_entries: int = 64, ttl_seconds: float = 120.0) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be > 0")
        self.max_entries = int(max_entries)
        self.ttl_seconds = float(ttl_seconds)
        self._lock = threading.RLock()
        self._store: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> Any | None:
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                self.misses += 1
                return None
            expires_at, value = entry
            if now >= expires_at:
                del self._store[key]
                self.misses += 1
                return None
            self._store.move_to_end(key)
            self.hits += 1
            return copy.deepcopy(value)

    def set(self, key: str, value: Any) -> None:
        expires_at = time.monotonic() + self.ttl_seconds
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
            self._store[key] = (expires_at, copy.deepcopy(value))
            while len(self._store) > self.max_entries:
                self._store.popitem(last=False)

    def clear(self) -> int:
        with self._lock:
            removed = len(self._store)
            self._store.clear()
            return removed

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "size": len(self._store),
                "max_entries": self.max_entries,
                "ttl_seconds": self.ttl_seconds,
                "hits": self.hits,
                "misses": self.misses,
            }
