# Repository and server operations

## Authoritative locations

| Role | Location |
|---|---|
| GitHub source of truth | `fengjianlin117/tirmesh2quad-3d` |
| Active branch | `feature/weak-layout-adaptive-pipeline` |
| Canonical Windows checkout | `D:\NeurCross\.codex_publish\tirmesh2quad-3d` |
| Server workspace | `/mnt/data2/trimesh2quad` |
| Immutable server checkouts | `/mnt/data2/trimesh2quad/research_runs/source_checkouts/` |
| Server experiments | `/mnt/data2/trimesh2quad/research_runs/` |

`D:\NeurCross` is also an older NeurCross Git worktree. It contains local
training changes and loose artifacts and is not the monorepo publication source.
Do not clean or reset it while maintaining this repository.

## Server layout

The server root combines code with large external state:

```text
/mnt/data2/trimesh2quad/
  neurcross/              published source mirror
  structural_graph/       published source mirror
  weak_layout_pipeline/   published source mirror
  backend/                source plus native runtime files
  data/                    inputs; preserve
  research_runs/          immutable experiments; preserve
  .venv/ and third-party native dependencies; preserve
```

The root `.git` metadata is incomplete and must not be used for pull, reset, or
push. The nested historical `backend/.git` is not the monorepo either.

## Safe synchronization

1. Commit and test locally on the feature branch.
2. Push that exact commit to GitHub when connectivity is available.
3. Create a Git bundle locally and copy it to
   `research_runs/source_checkouts/`.
4. Clone the bundle into a new commit-named directory; never reuse an old clean
   checkout.
5. Run Linux tests from the new checkout.
6. Update the server source mirror by extracting `git archive` at the server
   root. Archive extraction overwrites tracked source paths but does not remove
   data, experiments, environments, third-party builds, or unknown files.
7. Record the deployed commit in `docs/HANDOVER.md` or a deployment manifest.

If GitHub is temporarily unreachable, the tested bundle and clean server
checkout still preserve the exact revision. Report GitHub as pending rather
than claiming a successful push.

## Protected state

Never delete or bulk-move `data/`, `research_runs/`, `NeurCross/`, `.venv/`,
native dependency trees, model weights, or another user's outputs. Never use
`git clean` or `git reset --hard` as a server synchronization mechanism.
