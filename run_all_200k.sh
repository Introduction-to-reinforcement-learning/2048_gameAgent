#!/usr/bin/env bash
# Train every learned agent for the same step budget, evaluate all of them (and the two
# baselines) over the same 100 evaluation games, then print one comparison table.
#
# Usage (Git Bash, from the project folder):
#   bash run_all_200k.sh              # all trainings in parallel (default)
#   SEQUENTIAL=1 bash run_all_200k.sh # one after another
#   STEPS=50000 TAG=50k bash run_all_200k.sh
set -u
cd "$(dirname "$0")"

STEPS="${STEPS:-200000}"
TAG="${TAG:-200k}"
OUT="outputs/run_${TAG}"
LOGS="$OUT/logs"
if [ -x .venv/Scripts/python.exe ]; then PY=.venv/Scripts/python.exe
elif [ -x .venv/bin/python ]; then PY=.venv/bin/python
else PY=python; fi

# name | config file
CASES=(
  "dqn_cnn|config.json"
  "dqn_mlp|configs/dqn_mlp.json"
  "reinforce|configs/reinforce.json"
  "student|configs/student.json"
  "td_afterstate|configs/td_afterstate.json"
)

if [ -e "$OUT" ]; then
  echo "$OUT already exists. Delete it or use another TAG, e.g. TAG=200k_v2 bash run_all_200k.sh"
  exit 1
fi
mkdir -p "$LOGS"
echo "Python: $PY | steps: $STEPS | results: $OUT"

run_case() {
  local name="$1" config="$2"
  local train_dir="$OUT/$name" eval_dir="$OUT/${name}_eval"
  echo "[start] $name ($config)"
  if "$PY" train.py --config "$config" --steps "$STEPS" --output "$train_dir" \
       > "$LOGS/${name}_train.log" 2>&1; then
    "$PY" evaluate.py --checkpoint "$train_dir/final.pt" --output "$eval_dir" \
      > "$LOGS/${name}_eval.log" 2>&1
    echo "[done]  $name (eval exit code $?)"
  else
    echo "[FAIL]  $name training failed; see $LOGS/${name}_train.log"
  fi
}

# Baselines need no training; they only run the same 100-game evaluation.
for baseline in random greedy; do
  "$PY" evaluate.py --baseline "$baseline" --output "$OUT/${baseline}_eval" \
    > "$LOGS/${baseline}_eval.log" 2>&1 &
done

for case in "${CASES[@]}"; do
  IFS="|" read -r name config <<< "$case"
  if [ "${SEQUENTIAL:-0}" = "1" ]; then
    run_case "$name" "$config"
  else
    run_case "$name" "$config" &
  fi
done
wait

echo
printf "%-16s %10s %10s %8s %8s %8s\n" model mean_score std "512" "1024" "2048"
for summary in "$OUT"/*_eval/summary.json; do
  "$PY" - "$summary" <<'EOF'
import json, sys
from pathlib import Path
path = Path(sys.argv[1])
s = json.loads(path.read_text(encoding="utf-8-sig"))
pct = lambda v: "-" if v is None else f"{v:.0%}"
num = lambda v: "-" if v is None else f"{v:.0f}"
name = path.parent.name.removesuffix("_eval")
print(f"{name:<16} {num(s['mean_score']):>10} {num(s['score_std']):>10} "
      f"{pct(s['rate_512']):>8} {pct(s['rate_1024']):>8} {pct(s['rate_2048']):>8}")
EOF
done
echo "Logs: $LOGS"
