"""Checkpoint-by-checkpoint evaluation curve: score of the greedy policy at each saved step.

Each point = evaluate.py's protocol (100 games by default, seeds 2026..2125, max 20,000 moves,
greedy masked actions), so the last point equals a normal evaluate.py run on final.pt.
Results go to <run folder>/eval_curve.csv, one row per checkpoint; draw them with plot_eval_curves.py.

Already trained run with step_*.pt checkpoints:
    python eval_curve.py outputs/ntuple_afterstate_dqn_5m
    python eval_curve.py outputs/run_a outputs/run_b --episodes 100
Steps already in eval_curve.csv are skipped, so an interrupted run can be resumed.
To get the curve while training instead (no intermediate .pt files needed): train_eval_curve.py.
"""
import argparse
import csv
import gc
import re
import time
from pathlib import Path
import numpy as np
import torch
from agents.registry import load_agent
from evaluate import evaluate_agent

FIELDS = ["env_steps", "mean_score", "median_score", "score_std", "score_se", "max_score",
          "rate_512", "rate_1024", "rate_2048", "rate_4096", "best_tile", "episodes_completed",
          "episodes", "eval_seed", "eval_seconds", "checkpoint"]


def evaluate_point(agent, env_steps, episodes=100, seed=2026, max_steps=20000, checkpoint=""):
    """Evaluate the agent as it is now. Uses act(training=False) only: no learning state changes."""
    start = time.time()
    records = evaluate_agent(agent, episodes=episodes, seed=seed, max_steps=max_steps, progress=False)
    done = [r for r in records if r["terminated"]]
    scores = np.array([r["score"] for r in done], dtype=float)
    tiles = np.array([r["max_tile"] for r in done])
    if len(done) < len(records):
        print(f"  warning: {len(records) - len(done)} games hit --max-steps and are excluded", flush=True)
    rate = lambda t: round(float(np.mean(tiles >= t)), 4) if len(done) else ""
    return {
        "env_steps": int(env_steps),
        "mean_score": round(float(scores.mean()), 1) if len(done) else "",
        "median_score": round(float(np.median(scores)), 1) if len(done) else "",
        "score_std": round(float(scores.std(ddof=1)), 1) if len(done) > 1 else "",
        "score_se": round(float(scores.std(ddof=1) / np.sqrt(len(done))), 1) if len(done) > 1 else "",
        "max_score": int(scores.max()) if len(done) else "",
        "rate_512": rate(512), "rate_1024": rate(1024), "rate_2048": rate(2048), "rate_4096": rate(4096),
        "best_tile": int(tiles.max()) if len(done) else "",
        "episodes_completed": len(done), "episodes": episodes, "eval_seed": seed,
        "eval_seconds": round(time.time() - start, 1), "checkpoint": checkpoint,
    }


def read_curve(path):
    path = Path(path)
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def append_row(path, row):
    path = Path(path)
    new = not path.exists()
    with path.open("a", encoding="utf-8-sig" if new else "utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            writer.writeheader()
        writer.writerow(row)


def checkpoints(run):
    """(env_steps, path) for step_*.pt in step order, then final.pt."""
    found = []
    for p in Path(run).glob("step_*.pt"):
        m = re.fullmatch(r"step_(\d+)\.pt", p.name)
        if m:
            found.append((int(m.group(1)), p))
    found.sort()
    final = Path(run) / "final.pt"
    if final.exists():
        steps = torch.load(final, map_location="cpu", weights_only=True, mmap=True)["env_steps"]
        found.append((int(steps), final))
    return found


def main():
    parser = argparse.ArgumentParser(description="Evaluate every checkpoint of one or more training runs")
    parser.add_argument("runs", nargs="+", help="training output folders (with step_*.pt / final.pt)")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--max-steps", type=int, default=20000)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    for run in args.runs:
        curve = Path(run) / "eval_curve.csv"
        done = {int(r["env_steps"]) for r in read_curve(curve)}
        todo = [(s, p) for s, p in checkpoints(run) if s not in done]
        if not todo:
            print(f"{run}: nothing to evaluate ({len(done)} points already in {curve})")
            continue
        print(f"{run}: {len(todo)} checkpoints to evaluate, {args.episodes} games each")
        for steps, path in todo:
            agent = load_agent(path, args.device)
            row = evaluate_point(agent, steps, args.episodes, args.seed, args.max_steps, path.name)
            append_row(curve, row)
            print(f"  {path.name:>18}  steps {steps:>10,}  mean {row['mean_score']:>10}  "
                  f"(±{row['score_se']} SE)  >=2048 {row['rate_2048']}  {row['eval_seconds']}s", flush=True)
            del agent
            gc.collect()
        print(f"  -> {curve}")


if __name__ == "__main__":
    main()
