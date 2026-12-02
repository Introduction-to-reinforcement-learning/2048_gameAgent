#!/usr/bin/env bash
# 5M-step training + evaluation for ntuple_afterstate_dqn and ntuple_dqn.
#   bash run_ntuple_5m.sh              # both, one after the other
#   bash run_ntuple_5m.sh --parallel   # both at once (uses 2 CPU cores)
#   PYTHON=.venv/Scripts/python.exe bash run_ntuple_5m.sh   # choose the Python to use
# Before each run it prints the expected training time, from this PC's speed in an earlier run
# of the same config (outputs/<name>/run_info.json) when one exists, else from 2,650 steps/s
# (measured for these configs on a 2-core Linux machine, 2026-12-02).
set -u
cd "$(dirname "$0")"
PY=${PYTHON:-python}
NAMES=(ntuple_afterstate_dqn ntuple_dqn)

estimate() {  # estimate <name>: print the expected training time and finish time
  "$PY" - "$1" <<'EOF'
import json, sys
from datetime import datetime, timedelta
from pathlib import Path
name = sys.argv[1]
steps = json.loads(Path(f"configs/{name}_5m.json").read_text(encoding="utf-8"))["total_steps"]
info = Path(f"outputs/{name}/run_info.json")
if info.exists():
    speed, basis = json.loads(info.read_text(encoding="utf-8"))["steps_per_second"], f"this PC's earlier run ({info})"
else:
    speed, basis = 2650.0, "2,650 steps/s measured on a 2-core Linux machine"
seconds = steps / speed
done = datetime.now() + timedelta(seconds=seconds)
print(f"[{name}_5m] {steps:,} steps at ~{speed:,.0f} steps/s ({basis})")
print(f"[{name}_5m] expected training time ~{seconds / 60:.0f} min, finishing around {done:%H:%M}"
      " (+ a few minutes of evaluation)")
EOF
}

run() {  # run <name>: train, then evaluate on the default and the held-out seeds
  local name=$1
  estimate "$name"
  "$PY" train.py --config "configs/${name}_5m.json" &&
  "$PY" evaluate.py --checkpoint "outputs/${name}_5m/final.pt" --output "outputs/${name}_5m_eval" &&
  "$PY" evaluate.py --checkpoint "outputs/${name}_5m/final.pt" --seed 100000 \
      --output "outputs/${name}_5m_eval_heldout"
}

if [ "${1:-}" = "--parallel" ]; then
  echo "Running both in parallel; each log goes to outputs/<name>_5m.log"
  for n in "${NAMES[@]}"; do estimate "$n"; done
  for n in "${NAMES[@]}"; do run "$n" > "outputs/${n}_5m.log" 2>&1 & done
  wait
else
  for n in "${NAMES[@]}"; do run "$n" || { echo "[$n] failed"; exit 1; }; done
fi
echo "Done. Results: outputs/<name>_5m_eval/summary.json and outputs/<name>_5m_eval_heldout/summary.json"
