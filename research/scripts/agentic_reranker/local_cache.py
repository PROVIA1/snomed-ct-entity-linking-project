"""Simple file-backed local cache for JSON-serializable payloads."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Optional


def stable_json(data: Any) -> str:
    """Serialize data deterministically for hashing and storage."""
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def hash_key(data: Any) -> str:
    """Build a SHA-256 cache key from arbitrary JSON-serializable data."""
    return hashlib.sha256(stable_json(data).encode("utf-8")).hexdigest()


class LocalJsonCache:
    """Very simple local JSON cache using one file per key."""

    def __init__(self, root: Path):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def _path_for_key(self, key: str) -> Path:
        # Use prefix sharding to avoid too many files in one folder.
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str) -> Optional[dict[str, Any]]:
        path = self._path_for_key(key)
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def set(self, key: str, value: dict[str, Any]) -> None:
        path = self._path_for_key(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(".json.tmp")
        try:
            tmp_path.write_text(json.dumps(value, ensure_ascii=True), encoding="utf-8")
            tmp_path.replace(path)
        except OSError:
            # Best-effort cache only; failures should not break reranking.
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except OSError:
                pass
