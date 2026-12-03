"""Simple benchmark workflow for comparing algorithms as development progresses.

1. ``run``  trains with periodic checkpoints (default 500k steps, every 50k), then evaluates every
   checkpoint on development seeds.
2. ``plot`` draws every finished run on one comparison chart and writes a summary table.

The shared train.py and evaluate.py are called as subprocesses. Development seeds
(default 100000+) are kept separate from the official evaluation seeds (2026+).

    python tools/bench.py run --config configs/nt17x4_td0.json
    python tools/bench.py plot

``run --resume <earlier run>`` continues that run's final checkpoint for --steps more steps
(tools/resume.py, seed + 1 by default). Its steps, games and wall-clock time continue from the
earlier run, and its curve.csv starts with the earlier run's rows.

Outputs go to outputs/bench/<name>/ (train/, eval/, curve.csv) and outputs/bench/compare.png|md.
The default run name is the config file name; the root config.json uses <algorithm>_<network>.
Folders starting with "_" (for example _archive/) are ignored by ``plot``.
"""
import argparse
import csv
import fnmatch
import json
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from settings import load_config  # noqa: E402

BENCH = ROOT / "outputs" / "bench"
TILES = (512, 1024, 2048, 4096, 8192)
CURVE_FIELDS = ["name", "step", "train_games", "train_wall_s", "episodes", "completed",
                "mean", "std", "ci95", "median", "max_tile"] + [f"rate_{t}" for t in TILES]


def git_state():
    try:
        def git(*args):
            return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True,
                                  check=True).stdout.strip()
        return {"commit": git("rev-parse", "--short", "HEAD"), "dirty": bool(git("status", "--porcelain"))}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def run_evaluation(out_dir, episodes, seed, max_steps, checkpoint=None, baseline=None):
    """Run the shared evaluator once; reuse a finished result. Returns 'ok', 'cached' or 'truncated'."""
    if (out_dir / "summary.json").exists():
        return "cached"
    if out_dir.exists():
        shutil.rmtree(out_dir)  # leftover from an interrupted evaluation
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "evaluate.py", "--episodes", str(episodes), "--seed", str(seed),
           "--max-steps", str(max_steps), "--device", "cpu", "--threads", "1", "--output", str(out_dir)]
    cmd += ["--checkpoint", str(checkpoint)] if checkpoint else ["--baseline", baseline]
    log = out_dir.with_name(out_dir.name + ".log")
    with log.open("w", encoding="utf-8") as f:
        code = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
    if code not in (0, 2):
        raise RuntimeError(f"evaluate.py exited with {code}; see {log}")
    if code == 0:
        log.unlink()
    return "truncated" if code == 2 else "ok"


def episode_stats(eval_dir):
    """Statistics over completed episodes, cross-checked against the evaluator's summary.json."""
    with (eval_dir / "episodes.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    done = [r for r in rows if r["terminated"] == "True" and r["truncated"] == "False"]
    scores = np.array([int(r["score"]) for r in done], dtype=float)
    tiles = np.array([int(r["max_tile"]) for r in done], dtype=int)
    n = len(done)
    std = float(scores.std(ddof=1)) if n > 1 else None
    stats = {"episodes": len(rows), "completed": n,
             "mean": float(scores.mean()) if n else None, "std": std,
             "ci95": 1.96 * std / np.sqrt(n) if std is not None else None,
             "median": float(np.median(scores)) if n else None,
             "max_tile": int(tiles.max()) if n else None}
    for t in TILES:
        stats[f"rate_{t}"] = float((tiles >= t).mean()) if n else None
    summary = json.loads((eval_dir / "summary.json").read_text(encoding="utf-8"))
    if n and abs(summary["mean_score"] - stats["mean"]) > 1e-9:
        raise ValueError(f"Mean mismatch with summary.json in {eval_dir}")
    return stats


def checkpoints(train_dir):
    total = json.loads((train_dir / "config.json").read_text(encoding="utf-8"))["total_steps"]
    items = [(int(p.stem.split("_")[1]), p) for p in train_dir.glob("step_*.pt")]
    return sorted(items + [(total, train_dir / "final.pt")])


def restarted_segments(train_dir):
    """env_steps at which a restarted segment ended. Restart agents (docs/17) report segment_depth when a game
    or segment ends; rows with depth > 0 in train_episodes.csv did not start from an empty board."""
    with (train_dir / "train_updates.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = csv.DictReader(f)
        first = next(rows, None)
        if first is None or "segment_depth" not in first["metrics_json"]:
            return set()  # not a restart agent (DQN logs are long, so stop after one row)
        return {int(r["env_steps"]) for r in [first, *rows] if json.loads(r["metrics_json"])["segment_depth"] > 0}


def ensure_baselines(episodes, seed, max_steps):
    for name in ("random", "greedy"):
        run_evaluation(BENCH / "_baselines" / f"{name}_e{episodes}_s{seed}",
                       episodes, seed, max_steps, baseline=name)


def cmd_run(args):
    config_path = Path(args.config).resolve()
    config = load_config(config_path)  # validate before doing any work
    name = args.name or (f"{config.algorithm}_{config.network}" if config_path.name == "config.json"
                         else config_path.stem)
    run_dir, train_dir = BENCH / name, BENCH / name / "train"
    eval_settings = {"episodes": args.episodes, "seed": args.eval_seed, "max_steps": args.max_steps}

    if (train_dir / "final.pt").exists():
        print(f"[{name}] training already finished; evaluating missing checkpoints only")
    elif run_dir.exists() and any(run_dir.iterdir()):
        raise SystemExit(f"{run_dir} holds an unfinished run. Delete it or choose another --name.")
    else:
        run_dir.mkdir(parents=True, exist_ok=True)
        raw = json.loads(config_path.read_text(encoding="utf-8-sig"))
        raw.update(total_steps=args.steps, checkpoint_every=args.every,
                   output_dir=train_dir.relative_to(ROOT).as_posix())
        try:
            source = config_path.relative_to(ROOT).as_posix()
        except ValueError:
            source = str(config_path)
        meta = {"name": name, "source_config": source, **git_state(),
                "started": time.strftime("%Y-%m-%d %H:%M:%S")}
        command = [sys.executable, "train.py", "--config", str(run_dir / "config_input.json")]
        if args.resume:
            earlier = BENCH / args.resume
            earlier_config = json.loads((earlier / "train" / "config.json").read_text(encoding="utf-8"))
            earlier_start = json.loads((earlier / "meta.json").read_text(encoding="utf-8")).get("start_step", 0)
            raw["seed"] = earlier_config["seed"] + 1  # new games, still reproducible
            meta.update(resumed_from=args.resume, start_step=earlier_start + earlier_config["total_steps"])
            command = [sys.executable, "tools/resume.py", "--checkpoint", str(earlier / "train" / "final.pt"),
                       "--config", str(run_dir / "config_input.json")]
        if args.seed is not None:
            raw["seed"] = args.seed
        (run_dir / "config_input.json").write_text(json.dumps(raw, indent=2), encoding="utf-8")
        resumed = f" from {args.resume} at step {meta['start_step']:,}" if args.resume else ""
        print(f"[{name}] training {args.steps} steps{resumed}, checkpoint every {args.every} "
              f"(commit {meta['commit']}{', uncommitted changes' if meta['dirty'] else ''})", flush=True)
        with (run_dir / "train_log.txt").open("w", encoding="utf-8") as f:
            code = subprocess.run(command, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
        if code:
            raise SystemExit(f"Training exited with {code}; see {run_dir / 'train_log.txt'}")
        meta["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        (run_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    settings_file = run_dir / "eval" / "settings.json"
    if settings_file.exists() and json.loads(settings_file.read_text(encoding="utf-8")) != eval_settings:
        raise SystemExit(f"{run_dir / 'eval'} used different evaluation settings; delete it to re-evaluate.")
    settings_file.parent.mkdir(parents=True, exist_ok=True)
    settings_file.write_text(json.dumps(eval_settings), encoding="utf-8")

    # A resumed run counts steps, games and time on from the run it continues.
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    start, earlier_rows = meta.get("start_step", 0), []
    if meta.get("resumed_from"):
        with (BENCH / meta["resumed_from"] / "curve.csv").open(encoding="utf-8", newline="") as f:
            earlier_rows = list(csv.DictReader(f))
    games0 = int(earlier_rows[-1]["train_games"]) if earlier_rows else 0
    wall0 = float(earlier_rows[-1]["train_wall_s"]) if earlier_rows else 0.0

    points = [(start + step, path) for step, path in checkpoints(train_dir)]
    print(f"[{name}] evaluating {len(points)} checkpoints x {args.episodes} episodes", flush=True)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        statuses = list(pool.map(lambda p: run_evaluation(
            run_dir / "eval" / f"step_{p[0]:07d}", args.episodes, args.eval_seed, args.max_steps,
            checkpoint=p[1]), points))

    restarted = restarted_segments(train_dir)  # train_games counts games from an empty board only
    with (train_dir / "train_episodes.csv").open(encoding="utf-8-sig", newline="") as f:
        finished_at = [int(r["env_steps"]) for r in csv.DictReader(f)
                       if r["terminated"] == "True" and int(r["env_steps"]) not in restarted]
    started = (train_dir / "config.json").stat().st_mtime
    rows = []
    for (step, path), status in zip(points, statuses):
        if status == "truncated":
            print(f"  WARNING step {step}: truncated episodes were excluded; raise --max-steps")
        stats = episode_stats(run_dir / "eval" / f"step_{step:07d}")
        rows.append({"name": name, "step": step, "train_games": games0 + sum(s <= step - start for s in finished_at),
                     "train_wall_s": round(wall0 + path.stat().st_mtime - started, 1), **stats})
    with (run_dir / "curve.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CURVE_FIELDS)
        writer.writeheader()
        writer.writerows(earlier_rows + rows)
    for r in rows:
        mean = f"{r['mean']:>10,.1f} ± {r['ci95'] or 0:,.1f}" if r["mean"] is not None else "no completed episodes"
        print(f"  step {r['step']:>9,} | games {r['train_games']:>6,} | mean {mean} | max tile {r['max_tile']}")
    print(f"[{name}] wrote {run_dir / 'curve.csv'}")


def read_curve(path):
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    as_float = lambda v: float(v) if v not in ("", None) else np.nan  # noqa: E731
    return {k: np.array([as_float(r[k]) for r in rows]) for k in CURVE_FIELDS if k != "name"}


def cmd_plot(args):
    from reporting import _pyplot
    wanted = {"episodes": args.episodes, "seed": args.eval_seed, "max_steps": args.max_steps}
    runs = []
    for d in sorted(p for p in BENCH.iterdir() if p.is_dir() and not p.name.startswith("_")):
        if not (d / "curve.csv").exists():
            continue
        if args.runs and not any(fnmatch.fnmatch(d.name, pat) for pat in args.runs):
            continue
        used = json.loads((d / "eval" / "settings.json").read_text(encoding="utf-8"))
        if used != wanted:
            print(f"skip {d.name}: evaluated with {used}, not {wanted}")
            continue
        info_file = d / "train" / "run_info.json"
        info = json.loads(info_file.read_text(encoding="utf-8")) if info_file.exists() else {}
        runs.append((d.name, read_curve(d / "curve.csv"), info))
    if not runs:
        raise SystemExit("No finished runs to plot. Use: python tools/bench.py run --config <file>")

    baselines = {}
    if args.baselines:
        ensure_baselines(args.episodes, args.eval_seed, args.max_steps)
        for name in ("random", "greedy"):
            baselines[name] = episode_stats(BENCH / "_baselines" / f"{name}_e{args.episodes}_s{args.eval_seed}")

    plt = _pyplot()
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2), constrained_layout=True)
    for i, (name, c, _) in enumerate(runs):
        color = f"C{i}" if len(runs) <= 10 else plt.cm.tab20(i % 20)  # the default cycle has 10 colors
        axes[0].plot(c["step"], c["mean"], marker="o", ms=3, color=color, label=name)
        axes[0].fill_between(c["step"], c["mean"] - c["ci95"], c["mean"] + c["ci95"],
                             color=color, alpha=0.15, linewidth=0)
        axes[1].plot(c["train_wall_s"] / 60, c["mean"], marker="o", ms=3, color=color, label=name)
        axes[2].plot(c["step"], c[f"rate_{args.tile}"] * 100, marker="o", ms=3, color=color, label=name)
    for name, style in (("greedy", "--"), ("random", ":")):
        if name in baselines:
            b = baselines[name]
            for ax in axes[:2]:
                ax.axhline(b["mean"], color="0.4", linestyle=style, linewidth=1, label=f"{name} (no training)")
            axes[2].axhline(b[f"rate_{args.tile}"] * 100, color="0.4", linestyle=style, linewidth=1,
                            label=f"{name} (no training)")
    axes[0].set(xlabel="Environment steps", ylabel="Mean score (band: 95% CI)", title="Score vs training steps")
    axes[1].set(xlabel="Training wall-clock (min)", ylabel="Mean score", title="Score vs training time")
    axes[2].set(xlabel="Environment steps", ylabel=f"Episodes reaching {args.tile} (%)",
                title=f"Max tile >= {args.tile}", ylim=(-3, 103))
    for ax in axes:
        ax.grid(alpha=0.3)
        if args.logx:
            ax.set_xscale("log")
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Development evaluation: {args.episodes} episodes per checkpoint, seeds "
                 f"{args.eval_seed}-{args.eval_seed + args.episodes - 1} (not the official 2026 set)")
    out_png = Path(args.out) if args.out else BENCH / "compare.png"
    temporary = out_png.with_name(out_png.stem + "_new.png")
    fig.savefig(temporary, dpi=130)
    plt.close(fig)
    try:
        temporary.replace(out_png)
    except OSError:  # the old chart is open in a viewer on Windows
        print(f"{out_png.name} is locked; the new chart was kept as {temporary.name}")
        out_png = temporary

    lines = ["| run | last step | last mean ± 95% CI | mean of last 3 ckpts | best mean (step) "
             "| slope, last 5 ckpts (per 10k steps) | train games | steps/s |", "|---|---|---|---|---|---|---|---|"]
    for name, c, info in runs:
        best = int(np.nanargmax(c["mean"]))
        k = min(5, len(c["step"]))
        slope = np.polyfit(c["step"][-k:], c["mean"][-k:], 1)[0] * 10_000 if k >= 3 else np.nan
        sps = info.get("steps_per_second")
        sps_text = f"{sps:,.0f}" if sps else "–"
        slope_text = f"{slope:+,.1f}" if np.isfinite(slope) else "–"
        lines.append(f"| {name} | {int(c['step'][-1]):,} | {c['mean'][-1]:,.0f} ± {c['ci95'][-1]:,.0f} "
                     f"| {np.mean(c['mean'][-3:]):,.0f} | {c['mean'][best]:,.0f} ({int(c['step'][best]):,}) "
                     f"| {slope_text} | {int(c['train_games'][-1]):,} | {sps_text} |")
    for name, b in baselines.items():
        lines.append(f"| {name} (no training) | – | {b['mean']:,.0f} ± {b['ci95']:,.0f} | – | – | – | – | – |")
    table = "\n".join(lines)
    out_png.with_suffix(".md").write_text(table + "\n", encoding="utf-8")
    print(table)
    print(f"\nChart: {out_png}\nTable: {out_png.with_suffix('.md')}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--episodes", type=int, default=100, help="Evaluation episodes per checkpoint")
    common.add_argument("--eval-seed", type=int, default=100000, help="First development seed")
    common.add_argument("--max-steps", type=int, default=20000)

    run = sub.add_parser("run", parents=[common], help="Train, then evaluate every checkpoint")
    run.add_argument("--config", required=True)
    run.add_argument("--name", help="Run name (default: config file name)")
    run.add_argument("--steps", type=int, default=500_000, help="Training budget in environment steps")
    run.add_argument("--every", type=int, default=50_000, help="Checkpoint interval in environment steps")
    run.add_argument("--seed", type=int, help="Override the training seed")
    run.add_argument("--resume", metavar="RUN", help="Continue the final checkpoint of this bench run for --steps more steps")
    run.add_argument("--jobs", type=int, default=3, help="Parallel evaluation processes")
    run.set_defaults(func=cmd_run)

    plot = sub.add_parser("plot", parents=[common], help="Compare all finished runs on one chart")
    plot.add_argument("--runs", nargs="*", help="Only runs matching these name patterns")
    plot.add_argument("--tile", type=int, default=1024, choices=TILES, help="Tile for the rate panel")
    plot.add_argument("--logx", action="store_true", help="Log-scale x axes for long runs")
    plot.add_argument("--baselines", action="store_true", help="Also draw random/greedy reference lines")
    plot.add_argument("--out", help="Chart path (default: outputs/bench/compare.png)")
    plot.set_defaults(func=cmd_plot)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
