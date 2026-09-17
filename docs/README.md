# Documentation index

Start here instead of searching across handover notes and historical reports.

## Active documentation

| Document | Purpose |
|---|---|
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | Module boundaries, dependency direction, and production data flow |
| [`DEVELOPMENT.md`](DEVELOPMENT.md) | Local setup, tests, formatting, and safe change workflow |
| [`OPERATIONS.md`](OPERATIONS.md) | Which local checkout is canonical and how GitHub/server synchronization works |
| [`HANDOVER.md`](HANDOVER.md) | Current branch, frozen experiments, known limitations, and server paths |
| [`STRUCTURAL_GRAPH_ALGORITHM.md`](STRUCTURAL_GRAPH_ALGORITHM.md) | Structural Graph algorithm and invariants |
| [`STRUCTURAL_GRAPH_KNOWN_ISSUES.md`](STRUCTURAL_GRAPH_KNOWN_ISSUES.md) | Confirmed Structural Graph limitations |
| [`EVALUATION_GATES.md`](EVALUATION_GATES.md) | Hard validity, quality thresholds, and gain criteria |

The weak-layout method has its own focused documents under
[`weak_layout_pipeline/docs/`](../weak_layout_pipeline/docs/):

- `WEAK_LAYOUT_METHOD.md`: current joint method;
- `SIZE_FIELD.md`: constrained density/size solve;
- `ADAPTIVE_BACKEND.md`: density-aware MIQ interface.

## Historical and snapshot documents

These files are evidence, not current operating instructions:

- `VERSION_SNAPSHOT.md`;
- `STRUCTURAL_GRAPH_V2_PHASE1.md`;
- `STRUCTURAL_GRAPH_V2_PERFORMANCE.md`;
- `weak_layout_pipeline/docs/EXPERIMENT_REPORT_ZH.md`;
- `weak_layout_pipeline/docs/EXPERIMENT_RESULTS.md`.

Do not silently update historical conclusions when the implementation changes.
Create a new dated report or update `HANDOVER.md` with a clearly identified new
experiment instead.
