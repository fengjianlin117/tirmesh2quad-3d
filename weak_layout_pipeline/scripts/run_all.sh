#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PIPE="$ROOT/weak_layout_pipeline"
RUN="${1:-$ROOT/research_runs/2026-09-05_weak_layout_adaptive}"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$RUN"
if [[ ! -f "$RUN/baseline_hashes.json" ]]; then
  "$ROOT/.venv/bin/python" "$PIPE/scripts/freeze_baseline.py" capture \
    --root "$ROOT" --manifest "$RUN/baseline_hashes.json" \
    --environment "$RUN/environment.json"
fi

bash "$PIPE/backend/build_backend.sh"
"$ROOT/.venv/bin/python" "$PIPE/scripts/run_experiments.py" \
  --root "$ROOT" --run "$RUN" --models "$PIPE/configs/models.json" \
  --miq "$PIPE/backend/run_weak_layout_miq" \
  --legacy-miq "$ROOT/backend/src/backend/full_miq/run_miq_from_field_full" \
  --qex "$ROOT/backend/src/backend/full_miq/run_qex_from_miq"

"$ROOT/.venv/bin/python" "$PIPE/scripts/freeze_baseline.py" verify \
  --root "$ROOT" --manifest "$RUN/baseline_hashes.json" \
  --report "$RUN/baseline_verification.json"
