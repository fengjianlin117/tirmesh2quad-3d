#!/usr/bin/env python3
"""Three-arm comparison: one shared cross field, two different backends.

Arms
----
``quadwild_neurcross``
    Our NeurCross field converted to QuadWild's ``.rosy`` (+ a matching
    ``.sharp``), then QuadWild's tracing / patch decomposition / quad
    extraction.  QuadWild skips its own remeshing and field computation on
    this path, so the only variable against ``quadwild_self`` is the field.
``quadwild_self``
    Stock QuadWild: it remeshes, computes its own field and its own sharp
    features.  The reference point for "what QuadWild does unaided".
``ours_neurcross``
    The same NeurCross field through our own MIQ + QEx backend, via the
    repo's ``adapt-field`` (which is strict about tangency and frame
    handedness, unlike QuadWild's loader).

Two-phase, following the convention already used by ``external_quadriflow.py``
in the collaborator's repo: ``freeze`` writes the protocol and the hashes of
every input, ``run`` refuses to start unless those hashes still match and
re-checks them at the end.

Usage::

    python protocol.py freeze --config config.json --out runs/2026-09-24_v1
    python protocol.py run    --out runs/2026-09-24_v1
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARMS = ("quadwild_self", "quadwild_neurcross", "ours_neurcross")

# QuadWild's loader reads exactly four literal lines in this order
# (``loadConfigFile``), and silently keeps defaults if the file is malformed.
SETUP_TEMPLATE = "do_remesh 1\nsharp_feature_thr {sharp}\nalpha {alpha}\nscaleFact {scale}\n"

# Single-threaded, like the collaborator's external-method runs: the point is a
# reproducible number, not wall-clock.
THREAD_ENV = {
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run_command(
    argv: list[str], cwd: Path, timeout: int, pythonpath: list[str] | None = None
) -> dict[str, object]:
    """Run a backend, capturing everything needed to explain the result later."""
    environment = dict(os.environ, **THREAD_ENV)
    if pythonpath:
        # The repo expects both its root and structural_graph/ on the path; its
        # own docs use `export PYTHONPATH="$PWD:$PWD/structural_graph"`.
        environment["PYTHONPATH"] = os.pathsep.join(pythonpath)
    started = time.perf_counter()
    timed_out = False
    try:
        process = subprocess.run(
            argv, cwd=cwd, env=environment, timeout=timeout,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
        )
        returncode, stdout, stderr = process.returncode, process.stdout, process.stderr
    except subprocess.TimeoutExpired as exc:
        timed_out, returncode = True, 124
        stdout, stderr = exc.stdout or b"", exc.stderr or b""
    return {
        "argv": argv,
        "shell_command": shlex.join(argv),
        "cwd": str(cwd),
        "returncode": returncode,
        "timed_out": timed_out,
        "elapsed_seconds": time.perf_counter() - started,
        "stdout_tail": stdout.decode("utf-8", "replace")[-4000:],
        "stderr_tail": stderr.decode("utf-8", "replace")[-4000:],
    }


# --------------------------------------------------------------------------
# freeze


def freeze(config_path: Path, out: Path) -> None:
    if out.exists():
        raise FileExistsError(f"output already exists: {out}")
    config = read_json(config_path)
    out.mkdir(parents=True)

    binaries = {
        key: Path(config[key])
        for key in ("quadwild", "miq", "qex")
        if config.get(key)
    }
    for key, path in binaries.items():
        if not path.is_file():
            raise FileNotFoundError(f"{key} binary not found: {path}")

    required = {
        "repo": Path(config["repo"]),
        "python": Path(config["python"]),
    }
    for key, path in required.items():
        if not path.exists():
            raise FileNotFoundError(f"{key} not found: {path}")

    plans = []
    for entry in config["meshes"]:
        mesh, field = Path(entry["mesh"]), Path(entry["field"])
        for key, path in (("mesh", mesh), ("field", field)):
            if not path.is_file():
                raise FileNotFoundError(f"{entry['name']}: {key} not found: {path}")
        plans.append(
            {
                "name": entry["name"],
                "mesh": str(mesh.resolve()),
                "field": str(field.resolve()),
                "gsize": float(entry["gsize"]),
                "quadwild_scalefact": float(entry.get("quadwild_scalefact", 1.0)),
                "quadwild_alpha": float(entry.get("quadwild_alpha", 0.01)),
                "sharp_threshold": float(entry.get("sharp_threshold", 35.0)),
            }
        )

    protocol = {
        "schema_version": "baseline-comparison.protocol.v1",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "role": (
            "development comparison on the local meshes; not a held-out estimate"
        ),
        "arms": list(ARMS),
        "question": (
            "holding the cross field fixed (NeurCross), how does QuadWild as a "
            "backend compare with our MIQ+QEx, and how does stock QuadWild compare"
        ),
        "evaluator": "weak_layout_pipeline/pipeline/quad_quality.py (own-normal scaled Jacobian)",
        "known_limitation": (
            "quad counts are recorded but not yet matched across arms; gsize and "
            "scaleFact are independent knobs and no correction round has been applied"
        ),
        "threads": 1,
    }
    write_json(out / "protocol.json", protocol)
    write_json(out / "plans.json", plans)

    hashes = {str(config_path.resolve()): sha256(config_path)}
    for plan in plans:
        hashes[plan["mesh"]] = sha256(Path(plan["mesh"]))
        hashes[plan["field"]] = sha256(Path(plan["field"]))
    for key, path in binaries.items():
        hashes[str(path.resolve())] = sha256(path)
    for script in sorted(HERE.rglob("*.py")):
        hashes[str(script)] = sha256(script)
    write_json(out / "frozen_hashes.json", hashes)
    print(f"frozen {len(hashes)} inputs into {out}")


# --------------------------------------------------------------------------
# run


def build_arm(
    run_dir: Path, plan: dict, arm: str, config: dict
) -> tuple[list[str], dict[str, dict]]:
    """Return the (argv, preprocessing records) for one arm.

    Any file the arm needs is written into ``run_dir``; the records of the
    steps that produced them are kept so a surprising result can be traced back
    to the exact converter invocation rather than just "it worked".
    """
    mesh = Path(plan["mesh"])
    local_mesh = run_dir / f"{plan['name']}.obj"
    local_mesh.write_bytes(mesh.read_bytes())

    pythonpath = config.get("pythonpath")

    def preflight(commands: list[list[str]]) -> dict[str, dict]:
        records = {}
        for command in commands:
            record = run_command(command, run_dir, timeout=600, pythonpath=pythonpath)
            records[Path(command[1]).name if command[1].endswith(".py") else command[0]] = record
            if record["returncode"] != 0:
                raise RuntimeError(
                    f"{plan['name']}: preprocessing step failed\n"
                    f"{record['shell_command']}\n{record['stderr_tail']}"
                )
        return records

    if arm.startswith("quadwild") and not config.get("quadwild"):
        raise RuntimeError("no quadwild binary configured; skipping this arm")
    if arm == "ours_neurcross" and not (config.get("miq") and config.get("qex")):
        raise RuntimeError("no MIQ/QEx binaries configured; skipping this arm")

    if arm == "quadwild_self":
        setup = run_dir / "setup.txt"
        setup.write_text(
            SETUP_TEMPLATE.format(
                sharp=plan["sharp_threshold"], alpha=plan["quadwild_alpha"],
                scale=plan["quadwild_scalefact"],
            ),
            encoding="utf-8",
        )
        return [config["quadwild"], str(local_mesh), str(setup)], {}

    if arm == "quadwild_neurcross":
        rosy = run_dir / f"{plan['name']}.rosy"
        sharp = run_dir / f"{plan['name']}.sharp"
        setup = run_dir / "setup.txt"
        setup.write_text(
            SETUP_TEMPLATE.format(
                sharp=plan["sharp_threshold"], alpha=plan["quadwild_alpha"],
                scale=plan["quadwild_scalefact"],
            ),
            encoding="utf-8",
        )
        python = config["python"]
        records = preflight([
            [python, str(HERE / "converters" / "field6_to_rosy.py"),
             "--mesh", str(local_mesh), "--field", plan["field"], "--out", str(rosy)],
            [python, str(HERE / "converters" / "dihedral_to_sharp.py"),
             "--mesh", str(local_mesh), "--out", str(sharp),
             "--threshold", str(plan["sharp_threshold"])],
            [python, str(HERE / "converters" / "verify_inputs.py"),
             "--mesh", str(local_mesh), "--rosy", str(rosy), "--sharp", str(sharp),
             "--threshold", str(plan["sharp_threshold"])],
        ])
        return [config["quadwild"], str(local_mesh), str(setup), str(rosy), str(sharp)], records

    if arm == "ours_neurcross":
        adapted = run_dir / "adapted"
        python = config["python"]
        # adapt-field writes PD1.txt / PD2.txt next to a manifest and refuses to
        # overwrite, so the target directory must not exist yet.
        records = preflight([
            [python, "-m", "structural_pipeline", "adapt-field",
             "--mesh", str(local_mesh), "--field", plan["field"], "--output", str(adapted)],
        ])
        prefix = run_dir / "miq"
        miq = run_command(
            [config["miq"], str(local_mesh), str(adapted / "PD1.txt"),
             str(adapted / "PD2.txt"), str(prefix), str(plan["gsize"])],
            cwd=run_dir, timeout=1800, pythonpath=pythonpath,
        )
        if miq["returncode"] != 0:
            raise RuntimeError(f"{plan['name']}: MIQ failed\n{miq['stderr_tail']}")
        qex = run_command(
            [config["qex"], str(local_mesh), str(prefix), str(run_dir / "quad.obj"),
             "0", "0.02", "50"],
            cwd=run_dir, timeout=1800, pythonpath=pythonpath,
        )
        if qex["returncode"] != 0:
            raise RuntimeError(f"{plan['name']}: QEx failed\n{qex['stderr_tail']}")
        records["miq"] = miq
        records["qex"] = qex
        return [], records

    raise ValueError(f"unknown arm {arm!r}")


def locate_output(run_dir: Path, plan: dict, arm: str) -> Path | None:
    if arm == "ours_neurcross":
        candidate = run_dir / "quad.obj"
        return candidate if candidate.is_file() else None
    candidate = run_dir / f"{plan['name']}_quadrangulation_smooth.obj"
    return candidate if candidate.is_file() else None


def run(out: Path, arms: list[str] | None = None) -> None:
    """Run the frozen matrix.

    ``arms`` narrows the run -- useful on a fresh server, where the MIQ/QEx arm
    can be validated before QuadWild is built.  Narrowing the run does not
    change what was frozen, so a later full run appends the remaining arms
    rather than invalidating this one.
    """
    plan_path = out / "plans.json"
    hash_path = out / "frozen_hashes.json"
    config = read_json(out / "config.json")
    plans, expected = read_json(plan_path), read_json(hash_path)
    selected = list(arms) if arms else list(ARMS)
    unknown = [arm for arm in selected if arm not in ARMS]
    if unknown:
        raise ValueError(f"unknown arm(s) {unknown}; known: {list(ARMS)}")

    stale = [path for path, digest in expected.items() if not Path(path).is_file()]
    if stale:
        raise RuntimeError(f"frozen inputs have disappeared: {stale}")
    changed = [
        path for path, digest in expected.items()
        if sha256(Path(path)) != digest
    ]
    if changed:
        raise RuntimeError(
            "frozen inputs changed since freeze(); re-freeze into a new directory "
            f"rather than overwriting results: {changed}"
        )

    sys.path.insert(0, str(HERE))
    from evaluate import evaluate

    results_dir = out / "runs"
    results_dir.mkdir(exist_ok=True)
    rows = []
    for plan in plans:
        for arm in selected:
            run_dir = results_dir / f"{plan['name']}__{arm}"
            if run_dir.exists():
                raise FileExistsError(f"refusing to overwrite {run_dir}")
            run_dir.mkdir(parents=True)
            record: dict[str, object] = {
                "model": plan["name"],
                "arm": arm,
                "gsize": plan["gsize"],
                "field_sha256": sha256(Path(plan["field"])),
            }
            try:
                argv, preprocessing = build_arm(run_dir, plan, arm, config)
                record["preprocessing"] = preprocessing
                backend = run_command(argv, run_dir, timeout=1800) if argv else {"returncode": 0}
                record["backend"] = backend
            except Exception as exc:  # noqa: BLE001 -- a failed arm is a result
                record["error"] = repr(exc)
            output = locate_output(run_dir, plan, arm)
            record["quad_path"] = str(output) if output else None
            if output is not None:
                try:
                    record["quality"] = evaluate(
                        Path(plan["mesh"]), output, Path(config["repo"])
                    )
                except Exception as exc:  # noqa: BLE001
                    record["evaluation_error"] = repr(exc)
            write_json(run_dir / "result.json", record)
            rows.append(record)
            print(
                f"{plan['name']:>14} {arm:<20} "
                f"quads={record.get('quality', {}).get('quad_count')} "
                f"sj_min={record.get('quality', {}).get('scaled_jacobian_min')} "
                f"plan_p95={record.get('quality', {}).get('planarity_p95')}",
                flush=True,
            )
    write_json(out / "summary.json", rows)

    still_valid = all(sha256(Path(p)) == d for p, d in expected.items())
    write_json(out / "integrity.json", {"frozen_inputs_unchanged": still_valid, "runs": len(rows)})
    if not still_valid:
        raise RuntimeError("a frozen input changed while the matrix was running")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="stage", required=True)
    freeze_parser = sub.add_parser("freeze")
    freeze_parser.add_argument("--config", required=True, type=Path)
    freeze_parser.add_argument("--out", required=True, type=Path)
    run_parser = sub.add_parser("run")
    run_parser.add_argument("--out", required=True, type=Path)
    run_parser.add_argument(
        "--arms", nargs="+", choices=list(ARMS), default=None,
        help="subset of arms to run; default is all of them",
    )
    args = parser.parse_args(argv)

    if args.stage == "freeze":
        freeze(args.config, args.out)
        # Keep the config inside the frozen directory so `run` is self-contained.
        (args.out / "config.json").write_text(
            args.config.read_text(encoding="utf-8"), encoding="utf-8"
        )
    else:
        run(args.out, args.arms)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
