"""Versioned persistent cache used by repeatable research runs."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import pickle
import tempfile
from typing import Any, Mapping


CACHE_SCHEMA_VERSION = "trimesh2quad.structural_cache.v2"


def stable_config_hash(config: Mapping[str, Any] | Any) -> str:
    if hasattr(config, "__dataclass_fields__"):
        from dataclasses import asdict

        config = asdict(config)
    payload = json.dumps(config, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def cache_key(
    namespace: str,
    *,
    mesh_sha256: str,
    field_sha256: str | None = None,
    config: Mapping[str, Any] | Any = (),
    code_version: str = "working-tree",
) -> str:
    record = {
        "schema": CACHE_SCHEMA_VERSION,
        "namespace": str(namespace),
        "mesh_sha256": str(mesh_sha256),
        "field_sha256": None if field_sha256 is None else str(field_sha256),
        "config_hash": stable_config_hash(config),
        "code_version": str(code_version),
    }
    return hashlib.sha256(
        json.dumps(record, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


class PersistentCache:
    """Small atomic pickle cache with hit/miss and disk-size reporting.

    Cache entries are trusted local research artifacts.  The algorithm schema,
    code version, mesh/field hashes and relevant configuration are encoded by
    :func:`cache_key`, preventing accidental reuse across incompatible runs.
    """

    def __init__(self, root: str | os.PathLike[str]) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.hits = 0
        self.misses = 0
        self.writes = 0

    def _path(self, namespace: str, key: str) -> Path:
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in namespace)
        return self.root / safe / f"{key}.pickle"

    def get(self, namespace: str, key: str) -> Any | None:
        path = self._path(namespace, key)
        if not path.is_file():
            self.misses += 1
            return None
        with path.open("rb") as stream:
            record = pickle.load(stream)
        if record.get("schema_version") != CACHE_SCHEMA_VERSION:
            self.misses += 1
            return None
        self.hits += 1
        return record["value"]

    def put(self, namespace: str, key: str, value: Any) -> None:
        path = self._path(namespace, key)
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
        )
        try:
            with os.fdopen(descriptor, "wb") as stream:
                pickle.dump(
                    {"schema_version": CACHE_SCHEMA_VERSION, "value": value},
                    stream,
                    protocol=pickle.HIGHEST_PROTOCOL,
                )
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary_name, path)
        finally:
            if os.path.exists(temporary_name):
                os.unlink(temporary_name)
        self.writes += 1

    def report(self) -> dict[str, Any]:
        files = list(self.root.rglob("*.pickle"))
        return {
            "schema_version": CACHE_SCHEMA_VERSION,
            "hits": self.hits,
            "misses": self.misses,
            "writes": self.writes,
            "hit_ratio": self.hits / max(self.hits + self.misses, 1),
            "entry_count": len(files),
            "disk_bytes": sum(path.stat().st_size for path in files),
        }
