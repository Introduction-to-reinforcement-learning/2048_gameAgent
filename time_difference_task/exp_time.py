"""Time-budget comparison of model families: n-tuple vs CNN vs MLP (protocol t2h, TIME_PROTOCOL.md).
Does not change train.py or exp.py; any config that train.py accepts can be a run.

Everything runs one at a time on one computer, single-threaded, so the wall-clock time of each checkpoint is the
time axis. Training stays step-based (train.py unchanged); the step budget of each run comes from a short solo
speed benchmark and is generous (x1.3), and the wall time of every checkpoint is read from its file time.

Budget T: by default the wall time nt17x4_td0 needs for 5,000,000 steps on this computer (the p5m budget);
BUDGET_MODE = "fixed" uses FIXED_BUDGET_MIN instead. Decide before any run and commit.

    python time_difference_task/exp_time.py bench <run>     # solo speed (planning only); not for the anchor run
    python time_difference_task/exp_time.py run <anchor>    # nt17x4_td0: 5M x 1.3 steps, fixes T
    python time_difference_task/exp_time.py plan            # step budgets of the other runs from T and bench
    python time_difference_task/exp_time.py run <run>       # one run at a time
    python time_difference_task/exp_time.py table           # summary and figures -> results/t2h/_summary/
    python time_difference_task/exp_time.py status
    python time_difference_task/exp_time.py run <run> --test   # tiny trial into outputs/exp_time_test/

<run> is a row of time_plan.csv beside this file (columns group, run, config, seed, threads). This file must sit one
folder below the repository root (time_difference_task/ or tools/).
"""
import argparse
import csv
import json
import math
import os
import platform
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

# Single-threaded everywhere, including the training and evaluation subprocesses (they inherit this).
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from settings import load_config  # noqa: E402
import exp  # noqa: E402  (git, evaluate, real_game_ends)

BUDGET_MODE = "anchor"          # "anchor": T = wall time of ANCHOR_RUN at ANCHOR_STEPS; "fixed": T = FIXED_BUDGET_MIN
ANCHOR_RUN, ANCHOR_STEPS = "nt17x4_td0", 5_000_000
FIXED_BUDGET_MIN = 60
CHECKPOINTS_PER_T = 20          # a checkpoint every T/20 (1.5 min when T = 30 min)
MARGIN = 1.3                    # every run trains 1.3 T (26 checkpoints): speed estimates may be off
PROTOCOL = {"protocol": "t2h", "eval_episodes": 100, "eval_seed": 2026, "eval_max_steps": 100_000}
OUT = ROOT / "results" / PROTOCOL["protocol"]
PLAN = Path(__file__).resolve().parent / "time_plan.csv"
MARK_FRACTIONS = [k / 8 for k in range(1, 9)]  # scores reported at T/8, 2T/8, ..., T (interpolated)
TARGETS = (5_000, 10_000, 20_000)  # first wall minute / step at which the mean score reaches these
LOCKS = ROOT / "outputs" / "exp_time" / "locks"  # outputs/ is not committed
BENCH_FIELDS = ["run", "config", "seed", "sps", "warmup_s", "measure_s", "cpu", "platform", "commit", "dirty", "time"]
TILES = (512, 1024, 2048, 4096, 8192, 16384, 32768)
CURVE_FIELDS = ["run", "step", "wall_minutes", "train_games", "episodes", "completed", "truncated", "mean", "std",
                "ci95", "median", "max_tile", "mean_moves"] + [f"rate_{t}" for t in TILES]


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
    """One process at a time: a benchmark or a training run refuses to start while another one runs."""
    def __init__(self, kind, name):
        self.path = LOCKS / f"{kind}__{name}.lock"

    def __enter__(self):
        LOCKS.mkdir(parents=True, exist_ok=True)
        busy = [p.name for p in LOCKS.glob("*.lock")]
        if busy:
            raise SystemExit(f"Busy: {busy} in {LOCKS}. This protocol runs one process at a time; wait, "
                             "or delete the file if that process is gone.")
        self.path.write_text(time.strftime("%Y-%m-%d %H:%M:%S"), encoding="utf-8")
        return self

    def __exit__(self, *exc):
        self.path.unlink(missing_ok=True)


def run_config(row):
    """configs/<config>.json with the run's seed and torch_threads."""
    raw = json.loads((ROOT / "configs" / f"{row['config']}.json").read_text(encoding="utf-8-sig"))
    raw["seed"] = int(row["seed"])
    raw["torch_threads"] = int(row.get("threads") or 1)
    return raw


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


# ----- bench --------------------------------------------------------------------------------------------------
def bench_once(config_path, warmup, measure):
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
    agent = create_agent(config)
    env = Game2048(seed=config.seed)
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
    dirty = code_dirty()
    if dirty and not args.test:
        raise SystemExit("Uncommitted code changes: commit first (or use --test, which records nothing).")
    with Lock("bench", args.run):
        tmp = ROOT / "outputs" / "exp_time" / "bench_config" / f"{args.run}.json"
        tmp.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(run_config(row), indent=2), encoding="utf-8")
        cmd = [sys.executable, __file__, "_bench_once", str(tmp), str(args.warmup), str(args.measure)]
        out = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        if out.returncode:
            raise SystemExit(out.stderr[-2000:])
        sps = json.loads(out.stdout.strip().splitlines()[-1])["sps"]
    print(f"[{args.run}] {sps:,.0f} steps/s", flush=True)
    if args.test:
        return
    path = OUT / "_bench.csv"
    new = not path.exists()
    OUT.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=BENCH_FIELDS)
        if new:
            writer.writeheader()
        writer.writerow({"run": args.run, "config": row["config"], "seed": row["seed"], "sps": round(sps, 1),
                         "warmup_s": args.warmup, "measure_s": args.measure, "cpu": platform.processor(),
                         "platform": platform.platform(), "commit": exp.git("rev-parse", "--short", "HEAD"),
                         "dirty": dirty, "time": time.strftime("%Y-%m-%d %H:%M:%S")})


def bench_table():
    path = OUT / "_bench.csv"
    if not path.exists():
        return {}
    by = {}
    with path.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            by.setdefault(r["run"], []).append(float(r["sps"]))
    return {run: statistics.median(v) for run, v in by.items()}


# ----- plan ---------------------------------------------------------------------------------------------------
def budget_minutes():
    """T in minutes, or None while the anchor run has not finished."""
    if BUDGET_MODE == "fixed":
        return float(FIXED_BUDGET_MIN)
    meta = OUT / ANCHOR_RUN / "meta.json"
    if not meta.exists():
        return None
    return float(read_json(meta)["checkpoint_wall_minutes"][str(ANCHOR_STEPS)])


def anchor_plan():
    every = ANCHOR_STEPS // CHECKPOINTS_PER_T
    n = math.ceil(CHECKPOINTS_PER_T * MARGIN)
    return {"every": every, "steps": every * n, "checkpoints": n}


def warmup_steps(config):
    """Steps until exploration has decayed and the replay buffer has been filled once (0 without replay)."""
    replay = config.algorithm in ("afterstate", "dqn") or getattr(config, "ntuple_replay", False)
    if not replay:
        return 0
    return config.learning_starts + max(config.epsilon_decay_steps, config.replay_capacity)


def cmd_plan(args):
    rows, bench = plan_rows(), bench_table()
    plan_path = OUT / "_plan.csv"
    old = {}
    if plan_path.exists():
        with plan_path.open(encoding="utf-8", newline="") as f:
            old = {r["run"]: r for r in csv.DictReader(f)}
    T = budget_minutes()
    if T is None:
        raise SystemExit(f"T is not known yet: run the anchor first (exp_time.py run {ANCHOR_RUN}).")
    print(f"T = {T:.1f} minutes ({'wall time of ' + ANCHOR_RUN + ' at 5M steps' if BUDGET_MODE == 'anchor' else 'fixed'})")
    out, short = [], []
    for name, row in rows.items():
        if name in old and (OUT / name / "meta.json").exists():
            out.append(old[name])  # already trained: its plan stays as it was
            continue
        if BUDGET_MODE == "anchor" and name == ANCHOR_RUN:
            continue
        sps = bench.get(name)
        if sps is None:
            print(f"{name}: no benchmark yet (python time_difference_task/exp_time.py bench {name})")
            continue
        every = max(1000, round(sps * T * 60 / CHECKPOINTS_PER_T / 1000) * 1000)
        n = math.ceil(CHECKPOINTS_PER_T * MARGIN)
        out.append({"run": name, "config": row["config"], "seed": row["seed"], "threads": row.get("threads") or 1,
                    "sps_bench": round(sps), "budget_min": round(T, 2), "every": every, "steps": every * n,
                    "checkpoints": n})
        need = warmup_steps(load_config(ROOT / "configs" / f"{row['config']}.json"))
        if sps * T * 60 < need:
            short.append(f"{name} ({sps * T * 60:,.0f} < {need:,} steps)")
    if out:
        with plan_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(out[0]))
            writer.writeheader()
            writer.writerows(out)
    for r in out:
        print(f"{r['run']:28s} {int(r['sps_bench']):6,d} steps/s -> {int(r['steps']) / 1e6:6.2f}M steps "
              f"(~{MARGIN:.1f} T), checkpoint every {int(r['every']):,}")
    if short:  # TIME_PROTOCOL.md 3.1
        print("WARNING: within T these runs would not finish exploring and fill their replay buffer once: "
              + ", ".join(short) + ". Decide before any further run (TIME_PROTOCOL.md 3.1).")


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
        if BUDGET_MODE == "anchor" and args.run == ANCHOR_RUN:
            plan = anchor_plan()
        else:
            if BUDGET_MODE == "anchor" and not (OUT / ANCHOR_RUN / "meta.json").exists():
                raise SystemExit(f"Run the anchor {ANCHOR_RUN} first: it fixes the budget T.")
            plans = {}
            if (OUT / "_plan.csv").exists():
                with (OUT / "_plan.csv").open(encoding="utf-8", newline="") as f:
                    plans = {r["run"]: r for r in csv.DictReader(f)}
            if args.run not in plans:
                raise SystemExit(f"{args.run} has no plan: bench it, then run plan")
            plan = {k: int(plans[args.run][k]) for k in ("every", "steps")}
        run_dir, std = OUT / args.run, PROTOCOL
    train_dir = run_dir / "train"
    if not (run_dir / "meta.json").exists():  # meta.json is written only after training finished
        if run_dir.exists() and any(run_dir.iterdir()):
            raise SystemExit(f"{run_dir} holds an unfinished run; delete it and run again.")
        run_dir.mkdir(parents=True, exist_ok=True)
        raw = run_config(row)
        raw.update(total_steps=plan["steps"], checkpoint_every=plan["every"],
                   output_dir=train_dir.relative_to(ROOT).as_posix())
        (run_dir / "config_input.json").write_text(json.dumps(raw, indent=2), encoding="utf-8")
        meta = {"run": args.run, "config": row["config"], **std, **plan, "seed": int(row["seed"]),
                "threads": raw["torch_threads"], "budget_mode": BUDGET_MODE,
                "commit": exp.git("rev-parse", "--short", "HEAD"), "python": platform.python_version(),
                "platform": platform.platform(), "cpu": platform.processor(),
                "started": time.strftime("%Y-%m-%d %H:%M:%S")}
        print(f"[{args.run}] training {plan['steps']:,} steps (checkpoint every {plan['every']:,}); "
              "do not use the computer meanwhile", flush=True)
        with Lock("train", args.run):
            started = time.time()
            with (run_dir / "train_log.txt").open("w", encoding="utf-8") as f:
                code = subprocess.run([sys.executable, "train.py", "--config", str(run_dir / "config_input.json")],
                                      cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
        if code:
            raise SystemExit(f"Training exited with {code}; see {run_dir / 'train_log.txt'}")
        info = read_json(train_dir / "run_info.json")
        # Wall minutes of each checkpoint from its file time: from the start of train.py (Python start-up and
        # agent set-up included) to the end of that save (earlier saves included; models here are small).
        files = [train_dir / f"step_{s}.pt" for s in range(plan["every"], plan["steps"], plan["every"])]
        wall = {f.stem.split("_")[1]: round((f.stat().st_mtime - started) / 60, 3) for f in files}
        wall[str(plan["steps"])] = round(((train_dir / "final.pt").stat().st_mtime - started) / 60, 3)
        meta.update(finished=time.strftime("%Y-%m-%d %H:%M:%S"), steps_per_second=round(info["steps_per_second"]),
                    checkpoint_wall_minutes=wall)
        (run_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    steps = list(range(plan["every"], plan["steps"], plan["every"])) + [plan["steps"]]
    points = [(s, train_dir / (f"step_{s}.pt" if s != plan["steps"] else "final.pt")) for s in steps]
    missing = [(s, p) for s, p in points if not (run_dir / "eval" / f"step_{s:09d}" / "summary.json").exists()]
    if any(not p.exists() for _, p in missing):
        raise SystemExit(f"{run_dir}: checkpoints for unevaluated steps are gone; delete the run and run again.")
    print(f"[{args.run}] evaluating {len(missing)} checkpoints x {std['eval_episodes']} games, one at a time",
          flush=True)
    with Lock("eval", args.run):
        complete = [exp.evaluate(run_dir / "eval" / f"step_{s:09d}", p, std) for s, p in missing]
    if not all(complete):
        print("WARNING: some evaluation games reached the move limit; see the truncated column")
    ends = exp.real_game_ends(train_dir)
    wall = read_json(run_dir / "meta.json").get("checkpoint_wall_minutes", {})
    rows = [{"run": args.run, "step": s, "wall_minutes": wall.get(str(s)), "train_games": sum(e <= s for e in ends),
             **episode_stats(run_dir / "eval" / f"step_{s:09d}")} for s, _ in points]
    with (run_dir / "curve.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CURVE_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    for path in train_dir.glob("step_*.pt"):
        path.unlink()
    print(f"[{args.run}] done: final mean {rows[-1]['mean']:,.0f}."
          + ("" if args.test else f" Commit with: git add {run_dir.relative_to(ROOT).as_posix()}"))
    if not args.test and BUDGET_MODE == "anchor" and args.run == ANCHOR_RUN:
        print(f"T = {budget_minutes():.1f} minutes. Next: python time_difference_task/exp_time.py plan")


# ----- table --------------------------------------------------------------------------------------------------
def interp(xs, ys, x):
    if x < xs[0] or x > xs[-1]:
        return None
    return float(np.interp(x, xs, ys))


def cmd_table(args):
    rows, bench = plan_rows(), bench_table()
    T = budget_minutes()
    if T is None:
        raise SystemExit("T is not known yet: the anchor run has not finished")
    out = OUT / "_summary"
    out.mkdir(parents=True, exist_ok=True)
    curves = {}
    for name in rows:
        if (OUT / name / "curve.csv").exists():
            with (OUT / name / "curve.csv").open(encoding="utf-8", newline="") as f:
                curves[name] = list(csv.DictReader(f))
    if not curves:
        raise SystemExit("no results/t2h/*/curve.csv yet")
    common = min(int(c[-1]["step"]) for c in curves.values())  # every run has trained at least this many steps
    summary, flat = [], []
    for name, curve in curves.items():
        row = rows[name]
        steps = [int(r["step"]) for r in curve]
        wall = [float(r["wall_minutes"]) for r in curve]
        mean = [float(r["mean"]) for r in curve]
        for r in curve:
            flat.append({**r, "group": row.get("group", ""), "family": row.get("family", "")})
        rec = {"run": name, "group": row.get("group", ""), "family": row.get("family", ""),
               "budget_T_min": round(T, 2), "sps_bench": round(bench[name]) if name in bench else "",
               "sps_train": read_json(OUT / name / "meta.json").get("steps_per_second", ""),
               "steps_at_T": round(interp(wall, steps, T)) if interp(wall, steps, T) is not None else None,
               "wall_min_last": wall[-1]}
        for frac in MARK_FRACTIONS:
            v = interp(wall, mean, frac * T)
            rec[f"mean_at_{round(frac * 100)}pct_T"] = None if v is None else round(v)
        for t in (2048, 4096, 8192):
            v = interp(wall, [float(r[f"rate_{t}"]) for r in curve], T)
            rec[f"rate_{t}_at_T"] = None if v is None else round(100 * v)
        v = interp(steps, mean, common)
        rec["common_steps"], rec["mean_at_common_steps"] = common, (None if v is None else round(v))
        for target in TARGETS:
            hit = next((i for i, v in enumerate(mean) if v >= target), None)
            if hit is None:
                rec[f"min_to_{target // 1000}k"] = rec[f"step_to_{target // 1000}k"] = None
                continue
            if hit == 0:
                m_hit, s_hit = wall[0], steps[0]
            else:  # first crossing, linear between checkpoints
                w = (target - mean[hit - 1]) / (mean[hit] - mean[hit - 1])
                m_hit = wall[hit - 1] + w * (wall[hit] - wall[hit - 1])
                s_hit = steps[hit - 1] + w * (steps[hit] - steps[hit - 1])
            rec[f"min_to_{target // 1000}k"], rec[f"step_to_{target // 1000}k"] = round(m_hit, 2), round(s_hit)
        rec["truncated_games"] = sum(int(r["truncated"]) for r in curve)
        summary.append(rec)
    for path, data in ((out / "summary.csv", summary), (out / "curves_time.csv", flat)):
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    groups = list(dict.fromkeys(r["group"] for r in summary))  # plan order: td, then dqn
    colors = {"n-tuple": "#1f77b4", "CNN": "#d62728", "MLP": "#2ca02c"}  # same family, same colour everywhere
    ticks = np.arange(0, MARGIN * T + 1e-9, T / 4)

    def tick_labels(ax):
        ax.set_xticks(ticks)
        fmt = "{:.0f}" if T >= 8 else "{:.2f}"
        ax.set_xticklabels([f"{fmt.format(t)}\n({t / T:.2g}T)" for t in ticks], fontsize=8)

    fig, axes = plt.subplots(2, len(groups), figsize=(6 * len(groups), 8.5), sharey=True, squeeze=False)
    for col, group in enumerate(groups):
        for rec in (r for r in summary if r["group"] == group):
            pts = [r for r in flat if r["run"] == rec["run"]]
            ys = [float(r["mean"]) for r in pts]
            style = dict(marker="o", ms=2.5, lw=1.5, label=rec["run"], color=colors.get(rec["family"]))
            axes[0][col].plot([float(r["wall_minutes"]) for r in pts], ys, **style)
            axes[1][col].plot([int(r["step"]) / 1e6 for r in pts], ys, **style)
        axes[0][col].axvline(T, color="#999", lw=0.8, ls="--")
        tick_labels(axes[0][col])
        axes[0][col].set_xlim(0, MARGIN * T * 1.02)
        axes[0][col].set_title(f"method: {group.upper()}  (T = {T:.1f} min)", loc="left")
        axes[0][col].set_xlabel("wall-clock training minutes (single thread, one run at a time)")
        axes[1][col].set_xlabel("training steps (M)")
        for ax in (axes[0][col], axes[1][col]):
            ax.grid(True, color="#e7e7e7")
            ax.legend(fontsize=7, frameon=False)
    for ax in axes[:, 0]:
        ax.set_ylabel("mean score (seed 2026, 100 games)")
    fig.tight_layout()
    fig.savefig(out / "curves.png", dpi=130)
    plt.close(fig)

    # The same runs at T/8, 2T/8, ..., T only: values interpolated between checkpoints (summary.csv).
    fig, axes = plt.subplots(1, len(groups), figsize=(6 * len(groups), 4.5), sharey=True, squeeze=False)
    for col, group in enumerate(groups):
        ax = axes[0][col]
        for rec in (r for r in summary if r["group"] == group):
            pts = [(f * T, rec[f"mean_at_{round(f * 100)}pct_T"]) for f in MARK_FRACTIONS]
            pts = [(m, v) for m, v in pts if v is not None]
            ax.plot([m for m, _ in pts], [v for _, v in pts], marker="s", ms=4, lw=1.6, label=rec["run"],
                    color=colors.get(rec["family"]))
        ax.set_xticks([f * T for f in MARK_FRACTIONS])
        ax.set_xticklabels([("{:.0f}" if T >= 8 else "{:.2f}").format(f * T) for f in MARK_FRACTIONS], fontsize=8)
        ax.set_title(f"method: {group.upper()} (interpolated between checkpoints)", loc="left", fontsize=10)
        ax.set_xlabel(f"wall-clock training minutes (T = {T:.1f})")
        ax.grid(True, color="#e7e7e7")
        ax.legend(fontsize=7, frameon=False)
    axes[0][0].set_ylabel("mean score (seed 2026, 100 games)")
    fig.tight_layout()
    fig.savefig(out / "curves_marks.png", dpi=130)
    plt.close(fig)
    print(f"{len(summary)} runs, T = {T:.1f} min -> {out / 'summary.csv'}, {out / 'curves.png'}, "
          f"{out / 'curves_marks.png'}")


def cmd_status(args):
    bench, plans = bench_table(), {}
    if (OUT / "_plan.csv").exists():
        with (OUT / "_plan.csv").open(encoding="utf-8", newline="") as f:
            plans = {r["run"]: r for r in csv.DictReader(f)}
    T = budget_minutes()
    print(f"budget: {BUDGET_MODE}, T = {'not known yet (run ' + ANCHOR_RUN + ')' if T is None else f'{T:.1f} min'}")
    for name, row in plan_rows().items():
        anchor = BUDGET_MODE == "anchor" and name == ANCHOR_RUN
        state = ("done" if (OUT / name / "curve.csv").exists() else
                 "trained, evaluate (run again)" if (OUT / name / "meta.json").exists() else
                 "run (anchor, first)" if anchor else
                 "run" if name in plans else "plan" if name in bench else "bench")
        print(f"{row.get('group', ''):4s} {name:28s} next: {state}")
    if running_now():
        print("running now:", ", ".join(running_now()))


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "_bench_once":
        _, _, config_path, warmup, measure = sys.argv
        print(json.dumps(bench_once(config_path, float(warmup), float(measure))))
        return
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("bench")
    b.add_argument("run")
    b.add_argument("--warmup", type=float, default=30)
    b.add_argument("--measure", type=float, default=90)
    b.add_argument("--test", action="store_true", help="allow uncommitted code; record nothing")
    r = sub.add_parser("run")
    r.add_argument("run")
    r.add_argument("--test", action="store_true")
    for name in ("plan", "table", "status"):
        sub.add_parser(name)
    args = parser.parse_args()
    {"bench": cmd_bench, "plan": cmd_plan, "run": cmd_run, "table": cmd_table, "status": cmd_status}[args.command](args)


if __name__ == "__main__":
    main()
