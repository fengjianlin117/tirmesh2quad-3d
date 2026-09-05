#!/usr/bin/env python3
"""Create or verify the immutable baseline manifest for weak-layout experiments."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path


BASELINE_DIRS = ("neurcross", "structural_graph", "backend")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def files(root: Path) -> dict[str, dict[str, object]]:
    result: dict[str, dict[str, object]] = {}
    for dirname in BASELINE_DIRS:
        base = root / dirname
        if not base.is_dir():
            raise FileNotFoundError(f"missing baseline directory: {base}")
        for path in sorted(p for p in base.rglob("*") if p.is_file()):
            relative = path.relative_to(root).as_posix()
            result[relative] = {"sha256": sha256(path), "bytes": path.stat().st_size}
    return result


def git_probe(root: Path, args: list[str]) -> dict[str, object]:
    process = subprocess.run(
        ["git", *args], cwd=root, text=True, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, check=False,
    )
    return {
        "argv": ["git", *args],
        "returncode": process.returncode,
        "stdout": process.stdout,
        "stderr": process.stderr,
    }


def capture(root: Path, output: Path) -> int:
    payload = {
        "schema_version": "weak-layout.baseline-hashes.v1",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "root": str(root),
        "git": {
            "status": git_probe(root, ["status", "--short", "--branch"]),
            "head": git_probe(root, ["rev-parse", "HEAD"]),
            "diff_stat": git_probe(root, ["diff", "--stat"]),
        },
        "baseline_directories": list(BASELINE_DIRS),
        "files": files(root),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"captured {len(payload['files'])} baseline files in {output}")
    return 0


def verify(root: Path, manifest: Path, report: Path | None) -> int:
    expected = json.loads(manifest.read_text(encoding="utf-8"))["files"]
    actual = files(root)
    changed = sorted(
        path for path in expected.keys() & actual.keys()
        if expected[path]["sha256"] != actual[path]["sha256"]
    )
    payload = {
        "schema_version": "weak-layout.baseline-verification.v1",
        "verified_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "unchanged": not changed and expected.keys() == actual.keys(),
        "changed": changed,
        "missing": sorted(expected.keys() - actual.keys()),
        "added": sorted(actual.keys() - expected.keys()),
        "expected_file_count": len(expected),
        "actual_file_count": len(actual),
    }
    if report:
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if payload["unchanged"] else 1


def environment(root: Path, output: Path) -> None:
    commands = {}
    for name, argv in {
        "python": [sys.executable, "--version"],
        "gcc": ["g++", "--version"],
        "nvidia_smi": ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
    }.items():
        try:
            proc = subprocess.run(argv, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
            commands[name] = {"argv": argv, "returncode": proc.returncode, "output": proc.stdout.strip()}
        except OSError as exc:
            commands[name] = {"argv": argv, "error": str(exc)}
    payload = {
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python": sys.version,
        "cwd": os.getcwd(),
        "root": str(root),
        "commands": commands,
    }
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("capture", "verify"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--environment", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.mode == "capture":
        rc = capture(root, args.manifest)
        if args.environment:
            environment(root, args.environment)
        return rc
    return verify(root, args.manifest, args.report)


if __name__ == "__main__":
    raise SystemExit(main())
