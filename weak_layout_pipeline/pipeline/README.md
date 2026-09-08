# Pipeline module map

| Module | Responsibility |
|---|---|
| `cli.py` | Validate CLI modes and dispatch one workflow |
| `joint.py` | Current two-pass graph-size orchestration |
| `attempts.py` | One hard-edge export, MIQ/QEx call, and signed evaluation |
| `reporting.py` | Run metadata, input hashes, environment capture, and index rows |
| `generated.py` | Fresh candidate-graph generation and legacy generated workflow |
| `evaluate.py` | Topology, surface, UV, structure, field, size, and quality metrics |
| `mesh.py` | Small deterministic mesh/geometry helpers |
| `run.py` | Legacy fixed-input workflow |
| `auto_gsize.py` | Legacy resolution search only |
| `fitting.py` | Legacy post-extraction fitting only |

New production behavior belongs in `joint.py` or in a numerical module owned by
`structural_lines/` or `size_field/`. Do not add resolution search, fitting, or
field mutation to the default path.
