"""Run the host's read-only pytest package with the project venv interpreter."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.append("/home/zym/anaconda3/lib/python3.11/site-packages")

import pytest

if __name__ == "__main__":
    raise SystemExit(pytest.main(sys.argv[1:]))
