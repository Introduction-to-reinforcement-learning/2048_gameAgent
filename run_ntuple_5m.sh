#!/usr/bin/env bash
# 5M-step training + evaluation of n-tuple configs (configs/<name>_5m.json).
#   bash run_ntuple_5m.sh                       # ntuple_afterstate_dqn, ntuple_dqn, one after the other
#   bash run_ntuple_5m.sh --parallel            # the same two at once (2 CPU cores)
#   bash run_ntuple_5m.sh ntuple_8x6_afterstate_dqn ntuple_12x6_afterstate_dqn   # any names
#   PYTHON=.venv/Scripts/python.exe bash run_ntuple_5m.sh   # choose the Python to use
# Before each run it prints the expected training time, from this PC's speed in an earlier run
# of the same config (outputs/<name>/run_info.json) when one exists, else from the speed measured
# for that config on a 2-core Linux machine on 2026-12-02.
# RAM while training: 17x4 well under 1 GB; 8x6 about 2.3 GB; 12x6 about 3.4 GB (target copy included).
set -u
cd "$(dirname "$0")"
PY=${PYTHON:-python}
PARALLEL=0
if [ "${1:-}" = "--parallel" ]; then PARALLEL=1; shift; fi
if [ $# -gt 0 ]; then NAMES=("$@"); else NAMES=(ntuple_afterstate_dqn ntuple_dqn); fi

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
    measured = {"ntuple_afterstate_dqn": 2694, "ntuple_dqn": 2657,
                "ntuple_8x6_afterstate_dqn": 2168, "ntuple_12x6_afterstate_dqn": 1893}
    speed = measured.get(name, 1900)
    basis = "measured on a 2-core Linux machine" if name in measured else "assumed; no measurement for this config"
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

if [ "$PARALLEL" = 1 ]; then
  echo "Running ${#NAMES[@]} configs in parallel; each log goes to outputs/<name>_5m.log"
  for n in "${NAMES[@]}"; do estimate "$n"; done
  for n in "${NAMES[@]}"; do run "$n" > "outputs/${n}_5m.log" 2>&1 & done
  wait
else
  for n in "${NAMES[@]}"; do run "$n" || { echo "[$n] failed"; exit 1; }; done
fi
echo "Done. Results: outputs/<name>_5m_eval/summary.json and outputs/<name>_5m_eval_heldout/summary.json"
