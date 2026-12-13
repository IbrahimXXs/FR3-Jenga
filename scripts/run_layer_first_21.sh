#!/usr/bin/env bash
# Layer-first run of 21 blocks (operator, 2026-12-13).
#
#   scripts/run_layer_first_21.sh SESSION [--new-tower] [more two_step_auto / two_step_loop options]
#
# The same pipeline as the usual run (scripts/two_step_auto.py: scan, reconstruct, reach, twin, probe, push 40 %, grasp, pull, stack,
# every check and recovery), with two differences:
#   * --layer-first: while allowed layers (2..16) still hold all 3 blocks, each round draws one of them at random and chooses among its
#     blocks only (reach and imagination of that layer: ~1-2 min instead of ~10). One block per full layer: 15 blocks. Then every block
#     is imagined, as usual.
#   * --max-blocks 21: stops after 21 blocks stacked in this session (counted across restarts of the loop).
# The model: the fixed base model (results/calibration/base_model/belief.json), copied into the session; this session's probes update
# only that copy (the base model is never written). Add --new-tower for a freshly rebuilt tower (same blocks, same order: it checks the
# build and starts the per-build no-go list afresh). Output: results/extraction/SESSION/ (run.log, log.jsonl, ...).
set -euo pipefail
if [ $# -lt 1 ]; then
    echo "usage: $0 SESSION [--new-tower] [options]" >&2
    exit 2
fi
cd "$(dirname "$0")/.."
export PATH="$HOME/miniconda3/bin:$PATH"
session="$1"
shift
mkdir -p "results/extraction/$session"
exec conda run --no-capture-output -n fr-jenga python -u scripts/two_step_auto.py --session "$session" --layer-first --max-blocks 21 "$@"
