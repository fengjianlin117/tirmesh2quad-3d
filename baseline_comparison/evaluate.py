#!/usr/bin/env python3
"""Score a quad mesh with the one trustworthy metric implementation we have.

The authoritative implementation is ``weak_layout_pipeline/pipeline/quad_quality.py``
in the tirmesh2quad-3d working tree: it measures the scaled Jacobian against the
quad's **own** normal (rotation invariant, winding independent) and counts
degenerate faces separately under an explicit ``-1.0`` sentinel.

Do not substitute the evaluator in the collaborator's defect-driven repo.  Its
``quality_metrics`` computes ``min(intrinsic, sin(theta) * max_c cos(alpha_c))``
where the candidate normals come from the nearest source-triangle *centroids*.
That ``min`` manufactures negatives that are not there: in the repo's own
published results, ``current_count_controls_v1/runs/B32__all__allocated_0``
reports ``scaled_jacobian_min = -0.18644`` while ``intrinsic_..._min = +0.19509``.

Because the two evaluators differ, numbers produced here are **not** directly
comparable with the numbers already published in that repo's ``results/``.
Re-scoring those archived ``quad.obj`` files offline (``rescore_quality.py``,
no MIQ cost) is the way to put both on one scale.

Usage::

    python evaluate.py --mesh source.obj --quad out.obj --repo /path/to/tirmesh2quad-3d
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def import_quad_quality(repo: Path):
    """Import the authoritative metric module from a tirmesh2quad-3d checkout."""
    if not (repo / "weak_layout_pipeline" / "pipeline" / "quad_quality.py").is_file():
        raise FileNotFoundError(
            f"{repo} does not look like a tirmesh2quad-3d checkout "
            "(weak_layout_pipeline/pipeline/quad_quality.py is missing)"
        )
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from weak_layout_pipeline.pipeline import quad_quality

    return quad_quality


def import_mesh_loader(repo: Path):
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from weak_layout_pipeline.pipeline.mesh import load_obj

    return load_obj


def evaluate(mesh_path: Path, quad_path: Path, repo: Path) -> dict[str, object]:
    """Return the quality block plus the counts needed to compare arms."""
    quad_quality = import_quad_quality(repo)
    load_obj = import_mesh_loader(repo)

    source = load_obj(mesh_path)
    quad = load_obj(quad_path, require_triangles=False)
    metrics = quad_quality.quality_metrics(
        quad.vertices, quad.faces, (source.vertices, source.faces)
    )
    return {
        "source_faces": int(source.face_count),
        "quad_count": int(quad.face_count),
        "quad_vertex_count": int(quad.vertex_count),
        **metrics,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mesh", required=True, type=Path, help="source triangle OBJ")
    parser.add_argument("--quad", required=True, type=Path, help="output quad OBJ")
    parser.add_argument("--repo", required=True, type=Path, help="tirmesh2quad-3d checkout")
    parser.add_argument("--out", type=Path, default=None, help="optional result JSON")
    args = parser.parse_args(argv)

    result = evaluate(args.mesh, args.quad, args.repo)
    text = json.dumps(result, indent=2, sort_keys=True)
    if args.out is not None:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
