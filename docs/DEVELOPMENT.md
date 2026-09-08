# Development

## Supported environment

- Python 3.10 or newer;
- NumPy and SciPy;
- PyTorch dependencies for NeurCross;
- pytest for tests;
- Black and mypy for maintainers;
- Linux native toolchain for MIQ/QEx builds.

The repository does not vendor model weights, datasets, Python environments, or
native third-party build trees.

## One repository-wide check

From the repository root:

```bash
python -m pytest
python -m compileall -q neurcross structural_graph/structural_pipeline weak_layout_pipeline
black --check neurcross structural_graph weak_layout_pipeline
```

When only one subsystem changes, its focused test is faster:

```bash
python -m pytest weak_layout_pipeline/tests -q
python structural_graph/tests/run_pytest.py structural_graph/tests -q
python -m pytest neurcross/tests -q
```

Native shell entry points have an additional syntax check:

```bash
bash -n backend/scripts/build_miq_qex_backend.sh
bash -n backend/scripts/run_backend.sh
bash -n weak_layout_pipeline/backend/build_backend.sh
```

## Change workflow

1. Start from the current feature branch and confirm a clean worktree.
2. Keep algorithm, backend-attempt, and experiment-reporting responsibilities in
   their owning modules.
3. Add focused tests for behavior changes; refactors must keep reports and file
   contracts stable.
4. Run focused tests, then the repository-wide suite.
5. Commit source and documentation together.
6. Synchronize the exact commit to GitHub and a new clean server checkout.

Never run experiments from a dirty source checkout. Never overwrite an existing
output directory to rerun a case.
