from __future__ import annotations

from pathlib import Path

import pytest

from structural_pipeline.core.io import load_triangle_obj


TETRA_VERTICES = [
    (0.0, 0.0, 0.0),
    (1.0, 0.0, 0.0),
    (0.0, 1.0, 0.0),
    (0.0, 0.0, 1.0),
]
TETRA_FACES = [(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)]


def write_obj(path: Path, vertices, faces) -> Path:
    text = "".join(f"v {x} {y} {z}\n" for x, y, z in vertices)
    text += "".join("f " + " ".join(str(v + 1) for v in face) + "\n" for face in faces)
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture
def tetra_mesh(tmp_path):
    return load_triangle_obj(write_obj(tmp_path / "tetra.obj", TETRA_VERTICES, TETRA_FACES))
