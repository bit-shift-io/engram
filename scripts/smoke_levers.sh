#!/usr/bin/env bash
# Smoke matrix: each readout lever alone plus all combined, one run at a time (runs with the same name
# and ledger collide; there is no lock). Rows land in runs_smoke_readout/ledger.md.
# Usage: bash scripts/smoke_levers.sh [suffix]   (suffix makes fresh run names; default s05)
# A lever passes when its run finishes as done or floor_failed (2 steps cannot beat the floor);
# diverged, invalid_config, a crash, or a missing ledger row fails the matrix.
set -u
cd "$(dirname "$0")/.."
export HF_HOME="$PWD/.hf" HF_HUB_OFFLINE=1
sfx="${1:-s05}"
fail=0
for lever in ablation_answer_only task_prompts no_memory_replay combined; do
  name="${lever}_${sfx}"
  caffeinate -i .venv/bin/python scripts/experiment.py --smoke --name "$name" \
    --config "configs/readout/${lever}.yaml" --base configs/readout/base.yaml --rationale "smoke matrix ${sfx}"
  status=$(.venv/bin/python -c "import json,sys
rows=[json.loads(l) for l in open('runs_smoke_readout/ledger.jsonl') if l.strip()]
print(next((r['status'] for r in rows if r['name']==sys.argv[1]), 'missing'))" "$name")
  echo "SMOKE ${name}: ${status}"
  case "$status" in done|floor_failed) ;; *) fail=1 ;; esac
done
if [ "$fail" = 0 ]; then echo "SMOKE MATRIX PASSED"; else echo "SMOKE MATRIX FAILED"; exit 1; fi
