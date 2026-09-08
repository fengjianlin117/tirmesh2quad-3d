# TriMesh2Quad 3D

TriMesh2Quad 3D is a research pipeline for converting a triangular surface into
an auditable, structure-aware quad mesh. The production path keeps the input
cross field fixed, builds a sparse weak layout, solves a constrained local size
field, runs density-aware MIQ/QEx, and evaluates the signed output quality.

## Pipeline at a glance

```text
triangle OBJ
  -> neurcross: per-face F x 6 cross field
  -> structural_graph: geometry and field arc candidates
  -> weak_layout_pipeline: arc selection and constrained size field
  -> MIQ -> QEx
  -> topology, surface, UV, structure, field, and quality gates
  -> final/quad.obj
```

The four top-level source directories have deliberately separate ownership:

| Directory | Responsibility | Main entry point |
|---|---|---|
| `neurcross/` | Train or infer the per-face cross field | `quad_mesh/convergence_stop.py` |
| `structural_graph/` | Extract, complete, validate, and sparsify whole arcs | `python -m structural_pipeline` |
| `weak_layout_pipeline/` | Run the current joint graph-size algorithm | `python -m weak_layout_pipeline.pipeline.cli` |
| `backend/` | Build and invoke the frozen MIQ/QEx backend | `backend/scripts/run_backend.sh` |

Source code lives in Git. Meshes, fields, weights, native build trees, and
experiment outputs live outside the repository and are referenced by immutable
manifests.

## Current development line

```text
repository: https://github.com/fengjianlin117/tirmesh2quad-3d.git
branch:     feature/weak-layout-adaptive-pipeline
```

`main` is the stable baseline. New joint-pipeline work belongs on the feature
branch and must not rewrite existing experiment directories.

## Run the joint pipeline

Exactly one of `--target-quads` and `--gsize` is required. The output directory
must not already exist.

```bash
export PYTHONPATH="$PWD:$PWD/structural_graph"

python -m weak_layout_pipeline.pipeline.cli \
  --mesh /path/to/model.obj \
  --field /path/to/fixed_cross_field.txt \
  --target-quads 900 \
  --miq /path/to/run_weak_layout_miq \
  --qex /path/to/run_qex_from_miq \
  --out /path/to/new_run
```

The run directory records its configuration, source revision, input hashes,
both graph-selection and size-field passes, backend commands and logs, signed
evaluation metrics, and the final quad mesh. See
[`weak_layout_pipeline/README.md`](weak_layout_pipeline/README.md) for the full
contract.

## Develop and validate

Repository-wide test discovery and formatting settings are in `pyproject.toml`.

```bash
python -m pytest
python -m compileall -q neurcross structural_graph/structural_pipeline weak_layout_pipeline
black --check neurcross structural_graph weak_layout_pipeline
```

The native backend is validated separately:

```bash
bash -n backend/scripts/build_miq_qex_backend.sh
bash -n backend/scripts/run_backend.sh
```

## Documentation

- [Documentation index](docs/README.md)
- [Architecture and dependency rules](docs/ARCHITECTURE.md)
- [Development and validation](docs/DEVELOPMENT.md)
- [Local, GitHub, and server operations](docs/OPERATIONS.md)
- [Current experiment handover](docs/HANDOVER.md)

Historical experiment reports are retained for reproducibility and are clearly
marked as historical in the documentation index.
