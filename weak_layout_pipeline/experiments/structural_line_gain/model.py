"""Configuration and small I/O helpers for structural-line gain experiments."""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


@dataclass(frozen=True)
class CaseSpec:
    """One frozen mesh, direction field, and backend resolution."""

    model_id: str
    mesh_path: Path
    field_path: Path
    gsize: float
    validation_holdout: bool = False

    def validate(self) -> None:
        if not self.model_id:
            raise ValueError("model_id must be non-empty")
        if not self.mesh_path.is_file():
            raise FileNotFoundError(f"missing mesh: {self.mesh_path}")
        if not self.field_path.is_file():
            raise FileNotFoundError(f"missing field: {self.field_path}")
        if not float(self.gsize) > 0.0:
            raise ValueError("gsize must be positive")


@dataclass(frozen=True)
class ExperimentConfig:
    """Fixed controls shared by every trial in one experiment root."""

    research_root: Path
    miq_executable: Path
    qex_executable: Path
    seed: int = 0
    candidate_limit: int = 20
    local_radius_h0: float = 1.5
    baseline_repeats: int = 3
    timeout_seconds: int = 30
    qex_planarize: int = 0
    qex_planarize_threshold: float = 0.02
    qex_planarize_iterations: int = 50
    quad_count_confound_fraction: float = 0.05
    practical_relative_threshold: float = 0.01
    gate_profile: str = "moderate"

    def validate(self) -> None:
        if self.seed < 0:
            raise ValueError("seed must be non-negative")
        if not 1 <= self.candidate_limit <= 20:
            raise ValueError("candidate_limit must be in [1,20]")
        if not float(self.local_radius_h0) > 0.0:
            raise ValueError("local_radius_h0 must be positive")
        if self.baseline_repeats < 2:
            raise ValueError("baseline_repeats must be at least two")
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if self.qex_planarize != 0:
            raise ValueError("this experiment fixes planarization to disabled")
        if not 0.0 <= self.practical_relative_threshold <= 1.0:
            raise ValueError("practical_relative_threshold must be in [0,1]")
        if self.gate_profile not in {"moderate", "strict"}:
            raise ValueError("gate_profile must be 'moderate' or 'strict'")
        if not self.miq_executable.is_file():
            raise FileNotFoundError(f"missing MIQ executable: {self.miq_executable}")
        if not self.qex_executable.is_file():
            raise FileNotFoundError(f"missing QEx executable: {self.qex_executable}")
        self.research_root.mkdir(parents=True, exist_ok=True)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_hash(value: Any) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), default=str
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if hasattr(value, "item"):
        return jsonable(value.item())
    if isinstance(value, Mapping):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [jsonable(item) for item in value]
    return str(value)


def write_json(path: str | Path, value: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.tmp")
    temporary.write_text(
        json.dumps(jsonable(value), indent=2, sort_keys=True, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, target)


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_jsonl(path: str | Path, rows: list[Mapping[str, Any]]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(
                json.dumps(jsonable(row), sort_keys=True, allow_nan=False) + "\n"
            )
    os.replace(temporary, target)


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    target = Path(path)
    if not target.is_file():
        return []
    return [
        json.loads(line)
        for line in target.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def relative(path: str | Path, root: str | Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(Path(root).resolve()))
    except ValueError:
        return str(Path(path).resolve())


__all__ = [
    "CaseSpec",
    "ExperimentConfig",
    "jsonable",
    "read_json",
    "read_jsonl",
    "relative",
    "sha256_file",
    "stable_hash",
    "write_json",
    "write_jsonl",
]
