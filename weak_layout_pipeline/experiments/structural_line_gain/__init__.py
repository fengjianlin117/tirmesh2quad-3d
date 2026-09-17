"""Auditable structural-line gain experiments.

This package is intentionally separate from the production selection path.  It
reuses the existing candidate generator, whole-arc selector, MIQ, and QEx, but
records every backend trial and evaluates actual geometric gain.
"""

from .model import CaseSpec, ExperimentConfig
from .runner import run_structural_line_gain, summarize_existing

__all__ = [
    "CaseSpec",
    "ExperimentConfig",
    "run_structural_line_gain",
    "summarize_existing",
]
