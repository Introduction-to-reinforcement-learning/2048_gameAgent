"""Time-budget comparison of model families: n-tuple vs CNN vs MLP (protocol t2h, TIME_PROTOCOL.md).
Does not change train.py or exp.py; any config that train.py accepts can be a run.

Training is step-based, so results do not depend on what else runs at the same time. The time axis comes from
separate solo benchmarks: minutes = integral of 1 / (solo steps per second) over training steps. The wall-clock
time of each checkpoint is recorded too; it is a valid time axis only for runs that trained alone.

    python time_difference_task/exp_time.py bench <run>          # solo speed, fresh agent (nothing else may run)
    python time_difference_task/exp_time.py plan                 # step budget per run -> results/t2h/_plan.csv
    python time_difference_task/exp_time.py run <run>            # train the planned steps, evaluate every checkpoint
    python time_difference_task/exp_time.py bench <run> --late   # solo speed again, from the run's final.pt
    python time_difference_task/exp_time.py table                # time axis, table and figures -> results/t2h/_summary/
    python time_difference_task/exp_time.py status
    python time_difference_task/exp_time.py run <run> --test     # tiny trial into outputs/exp_time_test/

<run> is a row of time_plan.csv beside this file (columns run, config, seed, threads); one config may appear with
several seeds or thread counts. threads sets torch_threads (CPU threads of CNN/MLP; n-tuple uses one either way). This file must sit one folder below the repository root (time_difference_task/ or tools/).
"""
import argparse
import csv
import json
import math
import platform
import random
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from settings import load_config  # noqa: E402
import exp  # noqa: E402  (git, evaluate, real_game_ends)

# Checkpoints every 7.5 solo minutes (x0.9, see plan); 15-minute marks are interpolated between them.
PROTOCOL = {"protocol": "t2h", "budget_min": 120, "interval_min": 7.5, "margin_intervals": 3, "eval_episodes": 100,
            "eval_seed": 2026, "eval_max_steps": 100_000}
OUT = ROOT / "results" / PROTOCOL["protocol"]
PLAN = Path(__file__).resolve().parent / "time_plan.csv"
MIN_STEPS = 1_000_000  # every run of CHECKED_GROUPS should reach this within the budget (TIME_PROTOCOL.md 3.1)
CHECKED_GROUPS = {"A"}
STEP_MARKS = (1_000_000,)  # also report the score at equal steps (sample efficiency)
TARGETS = (10_000, 20_000, 30_000, 50_000)  # first time / step the mean score reaches these
LOCKS = ROOT / "outputs" / "exp_time" / "locks"  # outputs/ is not committed
BENCH_FIELDS = ["run", "config", "seed", "phase", "at_step", "repeat", "sps", "warmup_s", "measure_s", "cpu",
                "platform", "commit", "dirty", "time"]
TILES = (512, 1024, 2048, 4096, 8192, 16384, 32768)
CURVE_FIELDS = ["run", "step", "wall_minutes", "train_games", "episodes", "completed", "truncated", "mean", "std",
                "ci95", "median", "max_tile", "mean_moves"] + [f"rate_{t}" for t in TILES]
MARKS = list(range(15, 121, 15))  # minutes reported in the summary


def code_dirty():
    """Uncommitted changes outside results/ (result files of this protocol change between commands)."""
    return bool(exp.git("status", "--porcelain", "--untracked-files=no", "--", ".", ":(exclude)results"))


# ----- plan rows, locks ---------------------------------------------------------------------------------------
def plan_rows():
    with PLAN.open(encoding="utf-8-sig", newline="") as f:
        rows = {r["run"]: r for r in csv.DictReader(f)}
    for r in rows.values():
        load_config(ROOT / "configs" / f"{r['config']}.json")  # validate early
    return rows


def plan_row(name):
    rows = plan_rows()
    if name not in rows:
        raise SystemExit(f"{name} is not a run of {PLAN.relative_to(ROOT)}")
    return rows[name]


def running_now():
    return sorted(p.stem for p in LOCKS.glob("*.lock")) if LOCKS.exists() else []


class Lock:
    """bench must run alone; training must not start while a benchmark runs."""
    def __init__(self, kind, name, refuse):
        self.path, self.refuse = LOCKS / f"{kind}__{name}.lock", refuse

    def __enter__(self):
        LOCKS.mkdir(parents=True, exist_ok=True)
        busy = [p.name for p in LOCKS.glob("*.lock") if p.name.split("__")[0] in self.refuse]
        if busy:
            raise SystemExit(f"Busy: {busy} in {LOCKS}. Wait, or delete the file if that process is gone.")
        self.path.write_text(time.strftime("%Y-%m-%d %H:%M:%S"), encoding="utf-8")
        return self

    def __exit__(self, *exc):
        self.path.unlink(missing_ok=True)


def run_config(row):
    """configs/<config>.json with the run's seed (and the protocol's checkpoint settings when training)."""
    raw = json.loads((ROOT / "configs" / f"{row['config']}.json").read_text(encoding="utf-8-sig"))
    raw["seed"] = int(row["seed"])
    raw["torch_threads"] = int(row.get("threads") or 1)
    return raw


# ----- bench --------------------------------------------------------------------------------------------------
def bench_once(config_path, checkpoint, warmup, measure):
    """The train.py loop without its csv logging and checkpoints; steps per second after a warm-up."""
    import torch
    from agents.base_agent import Transition
    from agents.registry import create_agent
    from env import Game2048
    from rewards import compute_reward
    config = load_config(config_path).validate()
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    torch.set_num_threads(config.torch_threads)
    if checkpoint:  # the checkpoint holds the run's config (seed, torch_threads): build the agent from it
        from agents.registry import load_agent
        agent = load_agent(checkpoint)
    else:
        agent = create_agent(config)
    env = Game2048(seed=config.seed + (7919 if checkpoint else 0))
    state, info = env.reset()
    start, mark, steps = time.perf_counter(), None, 0
    settle = config.learning_starts + 1000  # replay agents learn only after learning_starts: measure after that
    while True:
        decision = agent.act(state, info["action_mask"], training=True)
        next_state, _, terminated, truncated, next_info = env.step(decision.action)
        reward = compute_reward(state, next_state, next_info, config)
        agent.observe(Transition(state.copy(), decision.action, reward, next_state.copy(), terminated, truncated,
                                 info["action_mask"].copy(), next_info["action_mask"].copy(), decision.info))
        agent.learn()
        state, info = next_state, next_info
        if terminated or truncated:
            board = agent.next_start() if hasattr(agent, "next_start") else None
            state, info = env.reset(board=board) if board is not None else env.reset()
        steps += 1
        if steps % 256 == 0:
            now = time.perf_counter()
            if mark is None and now - start >= warmup and steps >= settle:
                mark = (now, steps)
            elif mark is not None and now - mark[0] >= measure:
                return {"sps": (steps - mark[1]) / (now - mark[0]), "steps": steps - mark[1]}


def cmd_bench(args):
    row = plan_row(args.run)
    checkpoint, at_step = None, 0
    if args.late:
        checkpoint = OUT / args.run / "train" / "final.pt"
        if not checkpoint.exists():
            raise SystemExit(f"{checkpoint} not found: run the training first")
        at_step = json.loads((OUT / args.run / "meta.json").read_text(encoding="utf-8"))["steps"]
    dirty = code_dirty()
    if dirty and not args.test:
        raise SystemExit("Uncommitted code changes: commit first (or use --test, which records nothing).")
    with Lock("bench", args.run, refuse={"bench", "train"}):
        tmp = ROOT / "outputs" / "exp_time" / "bench_config" / f"{args.run}.json"
        tmp.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(run_config(row), indent=2), encoding="utf-8")
        results = []
        for repeat in range(1, args.repeat + 1):  # a new process each time: a new core assignment by the OS
            cmd = [sys.executable, __file__, "_bench_once", str(tmp), str(checkpoint or ""), str(args.warmup),
                   str(args.measure)]
            out = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
            if out.returncode:
                raise SystemExit(out.stderr[-2000:])
            result = json.loads(out.stdout.strip().splitlines()[-1])
            results.append(result["sps"])
            print(f"[{args.run}] {'late' if args.late else 'start'} repeat {repeat}: {result['sps']:,.0f} steps/s",
                  flush=True)
    spread = (max(results) - min(results)) / statistics.median(results)
    if spread > 0.10:
        print(f"WARNING: repeats differ by {spread:.0%}; something else was running or a slower core was used. "
              "Run bench again (rows are added, the table uses the median of all rows).")
    if args.test:
        return
    path = OUT / "_bench.csv"
    new = not path.exists()
    OUT.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=BENCH_FIELDS)
        if new:
            writer.writeheader()
        for repeat, sps in enumerate(results, 1):
            writer.writerow({"run": args.run, "config": row["config"], "seed": row["seed"],
                             "phase": "late" if args.late else "start", "at_step": at_step, "repeat": repeat,
                             "sps": round(sps, 1), "warmup_s": args.warmup, "measure_s": args.measure,
                             "cpu": platform.processor(), "platform": platform.platform(),
                             "commit": exp.git("rev-parse", "--short", "HEAD"), "dirty": dirty,
                             "time": time.strftime("%Y-%m-%d %H:%M:%S")})


def bench_table():
    path = OUT / "_bench.csv"
    if not path.exists():
        return {}
    table = {}
    with path.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            table.setdefault(r["run"], {}).setdefault((r["phase"], int(r["at_step"])), []).append(float(r["sps"]))
    return {run: {key: statistics.median(v) for key, v in by.items()} for run, by in table.items()}


# ----- plan ---------------------------------------------------------------------------------------------------
def cmd_plan(args):
    rows, bench = plan_rows(), bench_table()
    plan_path = OUT / "_plan.csv"
    old = {}
    if plan_path.exists():
        with plan_path.open(encoding="utf-8", newline="") as f:
            old = {r["run"]: r for r in csv.DictReader(f)}
    out = []
    for name, row in rows.items():
        if name in old and (OUT / name / "meta.json").exists():
            out.append(old[name])  # already trained: its plan stays as it was
            continue
        sps = bench.get(name, {}).get(("start", 0))
        if sps is None:
            print(f"{name}: no start benchmark yet (python time_difference_task/exp_time.py bench {name})")
            continue
        # Checkpoints a little closer than the interval (0.9x) so that every reported minute lies between two
        # checkpoints even when the late solo speed turns out lower than the start speed.
        every = max(1000, round(0.9 * sps * PROTOCOL["interval_min"] * 60 / 1000) * 1000)
        intervals = math.ceil(PROTOCOL["budget_min"] / (0.9 * PROTOCOL["interval_min"])) + PROTOCOL["margin_intervals"]
        out.append({"run": name, "config": row["config"], "seed": row["seed"], "threads": row.get("threads") or 1,
                    "sps_start": round(sps),
                    "every": every, "steps": every * intervals, "intervals": intervals})
    if out:
        OUT.mkdir(parents=True, exist_ok=True)
        with plan_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(out[0]))
            writer.writeheader()
            writer.writerows(out)
    for r in out:
        print(f"{r['run']:34s} {int(r['sps_start']):6,d} steps/s -> {int(r['steps']) / 1e6:6.1f}M steps, "
              f"checkpoint every {int(r['every']):,}")
    # Budget rule (TIME_PROTOCOL.md 3.1): every run should get at least MIN_STEPS within the budget.
    groups = {name: row.get("group", "") for name, row in rows.items()}
    short = [r["run"] for r in out if groups.get(r["run"]) in CHECKED_GROUPS
             and float(r["sps_start"]) * PROTOCOL["budget_min"] * 60 < MIN_STEPS]
    if short:
        print(f"WARNING: {short} would not reach {MIN_STEPS:,} steps in {PROTOCOL['budget_min']} minutes. "
              "Decide on a longer budget_min before any run starts (TIME_PROTOCOL.md 3.1).")


# ----- run ----------------------------------------------------------------------------------------------------
def episode_stats(eval_dir):
    with (eval_dir / "episodes.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    done = [r for r in rows if r["terminated"] == "True" and r["truncated"] == "False"]
    scores = np.array([int(r["score"]) for r in done], dtype=float)
    tiles = np.array([int(r["max_tile"]) for r in done], dtype=int)
    n = len(done)
    std = float(scores.std(ddof=1)) if n > 1 else None
    stats = {"episodes": len(rows), "completed": n, "truncated": sum(r["truncated"] == "True" for r in rows),
             "mean": float(scores.mean()) if n else None, "std": std,
             "ci95": 1.96 * std / math.sqrt(n) if std is not None else None,
             "median": float(np.median(scores)) if n else None, "max_tile": int(tiles.max()) if n else None,
             "mean_moves": float(np.mean([int(r["steps"]) for r in done])) if n else None}
    stats.update({f"rate_{t}": float((tiles >= t).mean()) if n else None for t in TILES})
    return stats


def cmd_run(args):
    row = plan_row(args.run)
    if args.test:
        plan = {"every": 5000, "steps": 10000}
        run_dir = ROOT / "outputs" / "exp_time_test" / args.run
        std = {**PROTOCOL, "eval_episodes": 5}
    else:
        if code_dirty():
            raise SystemExit("Uncommitted code changes: commit first so the result records a clean commit.")
        with (OUT / "_plan.csv").open(encoding="utf-8", newline="") as f:
            plans = {r["run"]: r for r in csv.DictReader(f)}
        if args.run not in plans:
            raise SystemExit(f"{args.run} has no plan: bench it, then run plan")
        plan = {k: int(plans[args.run][k]) for k in ("every", "steps", "sps_start")}
        run_dir, std = OUT / args.run, PROTOCOL
    train_dir = run_dir / "train"
    if not (train_dir / "final.pt").exists():
        if run_dir.exists() and any(run_dir.iterdir()):
            raise SystemExit(f"{run_dir} holds an unfinished run; delete it and run again.")
        run_dir.mkdir(parents=True, exist_ok=True)
        raw = run_config(row)
        raw.update(total_steps=plan["steps"], checkpoint_every=plan["every"],
                   output_dir=train_dir.relative_to(ROOT).as_posix())
        (run_dir / "config_input.json").write_text(json.dumps(raw, indent=2), encoding="utf-8")
        meta = {"run": args.run, "config": row["config"], **std, **plan, "seed": int(row["seed"]),
                "commit": exp.git("rev-parse", "--short", "HEAD"), "python": platform.python_version(),
                "platform": platform.platform(), "cpu": platform.processor(),
                "started": time.strftime("%Y-%m-%d %H:%M:%S")}
        print(f"[{args.run}] training {plan['steps']:,} steps (checkpoint every {plan['every']:,})", flush=True)
        meta["other_runs_at_start"] = running_now()
        started = time.time()
        with Lock("train", args.run, refuse={"bench"}):
            with (run_dir / "train_log.txt").open("w", encoding="utf-8") as f:
                code = subprocess.run([sys.executable, "train.py", "--config", str(run_dir / "config_input.json")],
                                      cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
        if code:
            raise SystemExit(f"Training exited with {code}; see {run_dir / 'train_log.txt'}")
        info = json.loads((train_dir / "run_info.json").read_text(encoding="utf-8"))
        # Concurrent runs slow each other: this speed is NOT the time axis (that comes from bench).
        # Wall-clock minutes of each checkpoint from its file time (includes start-up and earlier saves).
        # Valid as a time axis only if this run trained alone: see other_runs_at_start / other_runs_at_end.
        files = [train_dir / f"step_{s}.pt" for s in range(plan["every"], plan["steps"], plan["every"])]
        wall = {str(int(f.stem.split("_")[1])): round((f.stat().st_mtime - started) / 60, 3) for f in files}
        wall[str(plan["steps"])] = round(((train_dir / "final.pt").stat().st_mtime - started) / 60, 3)
        meta.update(finished=time.strftime("%Y-%m-%d %H:%M:%S"), other_runs_at_end=running_now(),
                    concurrent_steps_per_second=round(info["steps_per_second"]), checkpoint_wall_minutes=wall)
        (run_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    steps = list(range(plan["every"], plan["steps"], plan["every"]))
    points = [(s, train_dir / f"step_{s}.pt") for s in steps] + [(plan["steps"], train_dir / "final.pt")]
    missing = [(s, p) for s, p in points if not (run_dir / "eval" / f"step_{s:09d}" / "summary.json").exists()]
    if any(not p.exists() for _, p in missing):
        raise SystemExit(f"{run_dir}: checkpoints for unevaluated steps are gone; delete the run and run again.")
    print(f"[{args.run}] evaluating {len(missing)} checkpoints x {std['eval_episodes']} games", flush=True)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        complete = list(pool.map(lambda p: exp.evaluate(run_dir / "eval" / f"step_{p[0]:09d}", p[1], std), missing))
    if not all(complete):
        print("WARNING: some evaluation games reached the move limit; see the truncated column")
    ends = exp.real_game_ends(train_dir)
    wall = json.loads((run_dir / "meta.json").read_text(encoding="utf-8")).get("checkpoint_wall_minutes", {})
    rows = [{"run": args.run, "step": s, "wall_minutes": wall.get(str(s)), "train_games": sum(e <= s for e in ends),
             **episode_stats(run_dir / "eval" / f"step_{s:09d}")} for s, _ in points]
    with (run_dir / "curve.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CURVE_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    for path in train_dir.glob("step_*.pt"):  # final.pt stays for bench --late
        path.unlink()
    print(f"[{args.run}] done: final mean {rows[-1]['mean']:,.0f}. Next: python time_difference_task/exp_time.py bench {args.run} --late"
          + ("" if args.test else f" (when no training runs). Commit with: git add {run_dir.relative_to(ROOT).as_posix()}"))


# ----- table --------------------------------------------------------------------------------------------------
def minutes_at(points, step):
    """Minutes to train `step` steps when solo speed is linear in steps between benchmark points (step, sps) and
    flat before the first and after the last point."""
    knots = sorted(points)
    if knots[0][0] > 0:
        knots = [(0, knots[0][1])] + knots
    knots.append((math.inf, knots[-1][1]))
    total = 0.0
    for (x0, y0), (x1, y1) in zip(knots, knots[1:]):
        if step <= x0:
            break
        b = min(step, x1)
        if math.isinf(x1) or y1 == y0:
            total += (b - x0) / y0
        else:
            k = (y1 - y0) / (x1 - x0)
            total += math.log((y0 + k * (b - x0)) / y0) / k
    return total / 60


def step_at(points, minutes, hi):
    lo = 0.0
    while minutes_at(points, hi) < minutes:
        hi *= 2
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if minutes_at(points, mid) < minutes else (lo, mid)
    return round(hi)


def interp(xs, ys, x):
    if x < xs[0] or x > xs[-1]:
        return None
    return float(np.interp(x, xs, ys))


def cmd_table(args):
    bench, rows = bench_table(), plan_rows()
    out = OUT / "_summary"
    out.mkdir(parents=True, exist_ok=True)
    summary, curves = [], []
    for name, row in rows.items():
        curve_path = OUT / name / "curve.csv"
        if not curve_path.exists():
            continue
        with curve_path.open(encoding="utf-8", newline="") as f:
            curve = list(csv.DictReader(f))
        points = [(s, v) for (phase, s), v in bench.get(name, {}).items()]
        if not points:
            print(f"{name}: no benchmark, skipped")
            continue
        late = any(s > 0 for s, _ in points)
        steps = [int(r["step"]) for r in curve]
        minutes = [minutes_at(points, s) for s in steps]
        mean = [float(r["mean"]) for r in curve]
        for r, m in zip(curve, minutes):
            curves.append({**r, "minutes": round(m, 2), "group": row.get("group", "")})
        rec = {"run": name, "group": row.get("group", ""), "sps_start": round(bench[name].get(("start", 0), 0)),
               "sps_late": round(max(points)[1]) if late else "",
               "late_bench": "yes" if late else "MISSING (constant speed assumed)",
               "steps_at_120": step_at(points, 120, max(steps)), "minutes_at_last": round(minutes[-1], 1)}
        for m in MARKS:
            rec[f"mean_{m}m"] = None if (v := interp(minutes, mean, m)) is None else round(v)
        for t in (2048, 8192, 16384):
            v = interp(minutes, [float(r[f"rate_{t}"]) for r in curve], 120)
            rec[f"rate_{t}_120m"] = None if v is None else round(100 * v)
        for m in STEP_MARKS:
            v, source = interp(steps, mean, m), "t2h"
            p5m = ROOT / "results" / "p5m" / row["config"] / "curve.csv"
            if v is None and int(row["seed"]) == 42 and p5m.exists():
                # Fast runs checkpoint after 1M steps; p5m has the same config, seed and evaluation games at 0.5M
                # steps intervals (only its move limit differs: 20,000, which no game reaches this early).
                with p5m.open(encoding="utf-8", newline="") as f:
                    p5m_rows = list(csv.DictReader(f))
                v = interp([int(r["step"]) for r in p5m_rows], [float(r["mean"]) for r in p5m_rows], m)
                source = "p5m"
            rec[f"mean_at_{m // 1_000_000}M_steps"] = None if v is None else round(v)
            rec[f"mean_at_{m // 1_000_000}M_steps_source"] = source if v is not None else ""
        for target in TARGETS:
            hit = next((i for i, v in enumerate(mean) if v >= target), None)
            if hit is None:
                rec[f"min_to_{target // 1000}k"] = rec[f"step_to_{target // 1000}k"] = None
            else:  # first crossing, linear between checkpoints
                if hit == 0:
                    m_hit, s_hit = minutes[0], steps[0]
                else:
                    w = (target - mean[hit - 1]) / (mean[hit] - mean[hit - 1])
                    m_hit = minutes[hit - 1] + w * (minutes[hit] - minutes[hit - 1])
                    s_hit = steps[hit - 1] + w * (steps[hit] - steps[hit - 1])
                rec[f"min_to_{target // 1000}k"], rec[f"step_to_{target // 1000}k"] = round(m_hit, 1), round(s_hit)
        marks = [rec[f"mean_{m}m"] for m in MARKS]
        rec["mean_over_15_120m"] = round(sum(marks) / len(marks)) if all(v is not None for v in marks) else None
        rec["truncated_games"] = sum(int(r["truncated"]) for r in curve)
        meta = json.loads((OUT / name / "meta.json").read_text(encoding="utf-8"))
        alone = not meta.get("other_runs_at_start") and not meta.get("other_runs_at_end")
        wall_last = curve[-1].get("wall_minutes")
        rec["trained_alone"] = "yes (checked at start and end only)" if alone else "no"
        rec["wall_min_last"] = wall_last or ""
        # Check of the bench time axis: for a run that trained alone, wall / bench minutes should be near 1.
        rec["wall_over_bench"] = round(float(wall_last) / minutes[-1], 3) if wall_last and alone else ""
        summary.append(rec)
    if not summary:
        raise SystemExit("no results/t2h/*/curve.csv with benchmarks yet")
    for path, data in ((out / "summary.csv", summary), (out / "curves_time.csv", curves)):
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    groups = sorted({r["group"] for r in summary})
    fig, axes = plt.subplots(2, len(groups), figsize=(6 * len(groups), 8.5), sharey=True, squeeze=False)
    for col, group in enumerate(groups):
        for rec in (r for r in summary if r["group"] == group):
            pts = [r for r in curves if r["run"] == rec["run"]]
            ys = [float(r["mean"]) for r in pts]
            axes[0][col].plot([r["minutes"] for r in pts], ys, marker="o", ms=3, lw=1.6, label=rec["run"])
            axes[1][col].plot([int(r["step"]) / 1e6 for r in pts], ys, marker="o", ms=3, lw=1.6, label=rec["run"])
        axes[0][col].axvline(PROTOCOL["budget_min"], color="#999", lw=0.8, ls="--")
        last = PROTOCOL["budget_min"] + PROTOCOL["margin_intervals"] * PROTOCOL["interval_min"]
        axes[0][col].set_xticks(np.arange(0, last + 1, PROTOCOL["interval_min"]))  # grid every 15 min; points
        axes[0][col].set_xlim(0, last)  # sit where the checkpoints are
        axes[0][col].set_title(f"group {group}", loc="left")
        axes[0][col].set_xlabel("solo training minutes (from bench)")
        axes[1][col].set_xlabel("training steps (M)")
        for ax in (axes[0][col], axes[1][col]):
            ax.grid(True, color="#e7e7e7")
            ax.legend(fontsize=7, frameon=False)
    for ax in axes[:, 0]:
        ax.set_ylabel("mean score (seed 2026, 100 games)")
    fig.tight_layout()
    fig.savefig(out / "curves.png", dpi=130)
    plt.close(fig)

    # The same runs at exactly 15, 30, ..., 120 minutes: values interpolated between checkpoints (summary.csv).
    fig, axes = plt.subplots(1, len(groups), figsize=(6 * len(groups), 4.5), sharey=True, squeeze=False)
    for col, group in enumerate(groups):
        ax = axes[0][col]
        for rec in (r for r in summary if r["group"] == group):
            pts = [(m, rec[f"mean_{m}m"]) for m in MARKS if rec[f"mean_{m}m"] is not None]
            ax.plot([m for m, _ in pts], [v for _, v in pts], marker="s", ms=4, lw=1.6, label=rec["run"])
        ax.set_xticks(MARKS)
        ax.set_title(f"group {group} (interpolated between checkpoints)", loc="left", fontsize=10)
        ax.set_xlabel("solo training minutes (from bench)")
        ax.grid(True, color="#e7e7e7")
        ax.legend(fontsize=7, frameon=False)
    axes[0][0].set_ylabel("mean score (seed 2026, 100 games)")
    fig.tight_layout()
    fig.savefig(out / "curves_15min.png", dpi=130)
    plt.close(fig)
    print(f"{len(summary)} runs -> {out / 'summary.csv'}, {out / 'curves_time.csv'}, {out / 'curves.png'}, {out / 'curves_15min.png'}")


def cmd_status(args):
    bench, plans = bench_table(), {}
    if (OUT / "_plan.csv").exists():
        with (OUT / "_plan.csv").open(encoding="utf-8", newline="") as f:
            plans = {r["run"]: r for r in csv.DictReader(f)}
    for name, row in plan_rows().items():
        b = bench.get(name, {})
        state = ("done" if (OUT / name / "curve.csv").exists() else
                 "trained" if (OUT / name / "meta.json").exists() else
                 "planned" if name in plans else "bench start" if ("start", 0) not in b else "plan")
        late = "late ok" if any(s > 0 for _, s in b) else ("late bench" if state == "done" else "")
        print(f"{row.get('group', ''):3s} {name:34s} {state:12s} {late}")
    busy = sorted(p.name for p in LOCKS.glob("*.lock")) if LOCKS.exists() else []
    if busy:
        print("running now:", ", ".join(busy))


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "_bench_once":
        _, _, config_path, checkpoint, warmup, measure = sys.argv
        print(json.dumps(bench_once(config_path, checkpoint or None, float(warmup), float(measure))))
        return
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("bench")
    b.add_argument("run")
    b.add_argument("--late", action="store_true", help="from the run's final.pt instead of a fresh agent")
    b.add_argument("--warmup", type=float, default=30)
    b.add_argument("--measure", type=float, default=120)
    b.add_argument("--repeat", type=int, default=2)
    b.add_argument("--test", action="store_true", help="allow uncommitted code; record nothing")
    r = sub.add_parser("run")
    r.add_argument("run")
    r.add_argument("--jobs", type=int, default=2, help="evaluation processes")
    r.add_argument("--test", action="store_true")
    for name in ("plan", "table", "status"):
        sub.add_parser(name)
    args = parser.parse_args()
    {"bench": cmd_bench, "plan": cmd_plan, "run": cmd_run, "table": cmd_table, "status": cmd_status}[args.command](args)


if __name__ == "__main__":
    main()
