"""Evaluate n-tuple checkpoints without search (depth 0) or with 2-ply (depth 1) or 3-ply (depth 2) expectimax.
For the long runs (EXPERIMENTS.md, parts B and C): the learned policy and how far search lifts it.

    python tools/search_eval.py outputs/long/<run> --depth 0 --episodes 1000 --jobs 4 --output outputs/long/<run>_eval
    python tools/search_eval.py outputs/long/<run>/final.pt --depth 1 --episodes 100 --jobs 4 --output outputs/long/<run>_eval

The games are those of evaluate.py (game i uses seed + i - 1, default seed 2026, at most 20,000 moves), so they can be
split over --jobs processes and merged: depth 0 gives exactly evaluate.py's result. A run folder evaluates every
step_*.pt and final.pt in it. Output per checkpoint: <output>/<step>_d<depth>/ (episodes.csv, summary.json,
summary.csv, evaluation_config.json); per depth: <output>/curve_d<depth>.csv. A finished checkpoint is reused.
Games cut at --max-steps are excluded from the statistics, as in evaluate.py, and counted in `truncated`.
A run continued with tools/resume.py numbers its checkpoints from 0 again: pass --step-offset (the steps before it).
"""
import argparse
import csv
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
TILES = (2048, 4096, 8192, 16384, 32768, 65536)
CURVE_FIELDS = ["step", "depth", "episodes", "completed", "truncated", "mean", "std", "ci95", "median",
                "max_tile", "mean_moves", "seconds"] + [f"rate_{t}" for t in TILES]
POLICIES = {0: "1-ply greedy", 1: "2-ply expectimax (agents/ntuple/agent.py)",
            2: "3-ply expectimax (agents/ntuple/agent.py)"}


def play(checkpoint, depth, first, count, seed, max_steps):
    """Games first .. first + count - 1 of an evaluate.py run, in this process."""
    import torch
    from agents.registry import load_agent
    from evaluate import evaluate_agent
    torch.set_num_threads(1)
    agent = load_agent(checkpoint)
    agent.search_depth = depth
    records = evaluate_agent(agent, count, seed + first - 1, max_steps, progress=False)
    for r in records:
        r["episode"] += first - 1
    return records


def stats(records):
    done = [r for r in records if r["terminated"] and not r["truncated"]]
    scores = np.array([r["score"] for r in done], dtype=float)
    tiles = np.array([r["max_tile"] for r in done], dtype=int)
    n = len(done)
    std = float(scores.std(ddof=1)) if n > 1 else None
    out = {"episodes": len(records), "completed": n, "truncated": len(records) - n,
           "mean": float(scores.mean()) if n else None, "std": std,
           "ci95": 1.96 * std / np.sqrt(n) if std is not None else None,
           "median": float(np.median(scores)) if n else None, "max_tile": int(tiles.max()) if n else None,
           "mean_moves": float(np.mean([r["steps"] for r in done])) if n else None}
    out.update({f"rate_{t}": float((tiles >= t).mean()) if n else None for t in TILES})
    return out


def checkpoints(path):
    """(training step, checkpoint) pairs: one file, or every step_*.pt and final.pt of a run folder."""
    path = Path(path)
    if path.is_file():
        step = int(path.stem.split("_")[1]) if path.stem.startswith("step_") else None
        if step is None and (path.parent / "config.json").exists():
            step = json.loads((path.parent / "config.json").read_text(encoding="utf-8"))["total_steps"]
        return [(step, path)]
    found = [(int(p.stem.split("_")[1]), p) for p in path.glob("step_*.pt")]
    if (path / "final.pt").exists():
        found.append((json.loads((path / "config.json").read_text(encoding="utf-8"))["total_steps"], path / "final.pt"))
    if not found:
        raise SystemExit(f"no step_*.pt or final.pt in {path}")
    return sorted(found)


def evaluate_checkpoint(step, checkpoint, args):
    from reporting import summarize, write_csv, write_json
    label = f"{step // 1_000_000}M" if step is not None and step % 1_000_000 == 0 else str(step or checkpoint.stem)
    out = Path(args.output) / f"{label}_d{args.depth}"
    settings = {"episodes": args.episodes, "seed": args.seed, "max_steps": args.max_steps, "depth": args.depth}
    if (out / "summary.json").exists():
        saved = json.loads((out / "evaluation_config.json").read_text(encoding="utf-8"))
        if {k: saved.get(k) for k in settings} != settings:
            raise SystemExit(f"{out} was evaluated with other settings; delete it to evaluate again")
        with (out / "episodes.csv").open(encoding="utf-8") as f:
            records = [{**r, "score": int(r["score"]), "max_tile": int(r["max_tile"]), "steps": int(r["steps"]),
                        "terminated": r["terminated"] == "True", "truncated": r["truncated"] == "True"}
                       for r in csv.DictReader(f)]
        print(f"[{label} d{args.depth}] reused {out}")
        return {"step": step, "depth": args.depth, **stats(records), "seconds": saved.get("seconds")}
    jobs = max(1, min(args.jobs, args.episodes))
    bounds = np.linspace(0, args.episodes, jobs + 1).astype(int)
    parts = [(checkpoint, args.depth, a + 1, b - a, args.seed, args.max_steps) for a, b in zip(bounds, bounds[1:])]
    print(f"[{label} d{args.depth}] {args.episodes} games on {jobs} processes ...", flush=True)
    started = time.perf_counter()
    if jobs == 1:
        chunks = [play(*parts[0])]
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            chunks = list(pool.map(play, *zip(*parts)))
    seconds = round(time.perf_counter() - started, 1)
    records = sorted((r for chunk in chunks for r in chunk), key=lambda r: r["episode"])
    out.mkdir(parents=True, exist_ok=True)
    summary = summarize(records, f"ntuple_d{args.depth}")
    write_csv(out / "episodes.csv", records)
    write_csv(out / "summary.csv", [summary])
    write_json(out / "summary.json", summary)
    try:
        shown = checkpoint.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        shown = checkpoint.name
    write_json(out / "evaluation_config.json", {**settings, "checkpoint": shown, "step": step, "seconds": seconds,
                                                "jobs": jobs, "policy": POLICIES[args.depth]})
    row = {"step": step, "depth": args.depth, **stats(records), "seconds": seconds}
    flag = f", {row['truncated']} games cut at {args.max_steps} moves (excluded)" if row["truncated"] else ""
    print(f"[{label} d{args.depth}] mean {row["mean"]:,.0f} +/- {row["ci95"]:,.0f}, 16384+ {row['rate_16384']:.1%}, "
          f"{seconds:,.0f} s{flag}", flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", help="a checkpoint (.pt) or a run folder with step_*.pt and final.pt")
    parser.add_argument("--depth", type=int, choices=sorted(POLICIES), default=0,
                        help="0: 1-ply as trained, 1: 2-ply, 2: 3-ply expectimax")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--max-steps", type=int, default=20000)
    parser.add_argument("--jobs", type=int, default=4, help="processes; games are split between them")
    parser.add_argument("--output", required=True)
    parser.add_argument("--step-offset", type=int, default=0, help="steps trained before this run (resumed runs)")
    args = parser.parse_args()
    rows = [evaluate_checkpoint(step + args.step_offset if step is not None else None, ckpt, args)
            for step, ckpt in checkpoints(args.path)]
    curve = Path(args.output) / f"curve_d{args.depth}.csv"
    old = {}
    if curve.exists():  # keep rows of checkpoints evaluated in earlier calls
        with curve.open(encoding="utf-8") as f:
            old = {r["step"]: r for r in csv.DictReader(f)}
    old.update({str(r["step"]): r for r in rows})
    with curve.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CURVE_FIELDS)
        writer.writeheader()
        writer.writerows(sorted(old.values(), key=lambda r: int(r["step"]) if str(r["step"]).isdigit() else -1))
    print(f"table: {curve}")


if __name__ == "__main__":
    main()
