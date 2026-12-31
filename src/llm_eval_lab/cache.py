"""On-disk response cache so re-running an unchanged eval costs nothing.

Entries are keyed by a SHA-256 of (provider, model, output-affecting params, system
prompt, user prompt, earlier turns if any) and stored one JSON file per response under
``<cache_dir>/<key[:2]>/<key>.json``. Writes are atomic (temp file + rename), so concurrent
workers and interrupted runs never leave a half-written entry behind. Errors are never
cached; refusals are (they are real responses).
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Any

from .providers.base import Completion, Provider, Request

CACHE_SCHEMA_VERSION = 1


class ResponseCache:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.hits = 0
        self.misses = 0
        self._lock = threading.Lock()

    @staticmethod
    def make_key(
        identity: dict[str, Any], request: Request, extra: dict[str, Any] | None = None
    ) -> str:
        payload = {
            "v": CACHE_SCHEMA_VERSION,
            **identity,
            "system": request.system,
            "prompt": request.prompt,
        }
        if request.history:  # only when present, so single-turn keys stay as they were
            payload["history"] = [[turn.user, turn.assistant] for turn in request.history]
        if extra:
            payload["extra"] = extra
        blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def path_for(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str) -> Completion | None:
        path = self.path_for(key)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            completion = Completion.from_dict(data["completion"])
        except (OSError, ValueError, KeyError, TypeError):
            completion = None  # missing or corrupt entry: treat as a miss
        with self._lock:
            if completion is None:
                self.misses += 1
            else:
                self.hits += 1
        return completion

    def put(self, key: str, completion: Completion, meta: dict[str, Any] | None = None) -> None:
        path = self.path_for(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {"key": key, "meta": meta or {}, "completion": completion.to_dict()}
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=".json")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(record, handle, ensure_ascii=False, indent=2)
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    def __len__(self) -> int:
        return sum(1 for _ in self.root.glob("*/*.json")) if self.root.exists() else 0


def cached_complete(
    provider: Provider, request: Request, cache: ResponseCache | None
) -> tuple[Completion, bool]:
    """Return ``(completion, from_cache)``, consulting and filling the cache if given."""
    if cache is None:
        return provider.complete(request), False
    identity = provider.cache_identity()
    key = cache.make_key(identity, request, provider.cache_key_extra(request))
    hit = cache.get(key)
    if hit is not None:
        return hit, True
    completion = provider.complete(request)
    cache.put(key, completion, meta={"provider": identity["provider"], "model": identity["model"]})
    return completion, False
