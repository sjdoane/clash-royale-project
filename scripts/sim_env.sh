#!/bin/bash
# Run a command from the repo root with the final run's simulator settings: the engine built from
# the submodule (patches 0001-0093, the build called gen2_n), its 30 CR_P0088 mechanics switches,
# and the process-wide site hooks in training/fix (pocket mask, projected affordability, imitation
# label fixes). The variables are in scripts/sim_env.txt; @ROOT@ there is this repository.
#
#   scripts/sim_env.sh .venv/bin/python -m evals.panel --checkpoint checkpoints/final/ep0686969.pth --out result.json
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
while IFS= read -r kv; do
    [ -z "$kv" ] && continue
    export "${kv//@ROOT@/$ROOT}"
done < scripts/sim_env.txt
exec "$@"
