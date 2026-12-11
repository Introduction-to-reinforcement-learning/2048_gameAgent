"""Standard runner for the n-tuple 5M experiment table (EXPERIMENTS.md, part A).

    python tools/exp.py check                 # environment: Python and package versions, unit tests
    python tools/exp.py status                # which arms of experiments/plan.csv have results
    python tools/exp.py configs               # write missing configs from experiments/plan.csv, check the others
    python tools/exp.py run <config>          # configs/<config>.json with the fixed standard below
    python tools/exp.py run <config> --test   # 20k-step trial into outputs/exp_test/ (allows uncommitted code)
    python tools/exp.py table                 # results/p5m/*/curve.csv -> results/_summary/ (table and figure)

Standard (fixed): train 5M steps with seed 42, checkpoint every 0.5M; evaluate every checkpoint with
evaluate.py's default arguments (seed 2026, 100 games, at most 20,000 moves). The table score is the 5M mean.
Results go to results/p5m/<config>/. Checkpoints and logs stay local (.gitignore); metric files are committed.
"""
import argparse
import csv
import json
import platform
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from settings import load_config  # noqa: E402

STANDARD = {"protocol": "p5m", "steps": 5_000_000, "every": 500_000, "seed": 42,
            "eval_episodes": 100, "eval_seed": 2026, "eval_max_steps": 20_000}
TEST = {**STANDARD, "protocol": "test", "steps": 20_000, "every": 10_000}
RESULTS = ROOT / "results"
PLAN = ROOT / "experiments" / "plan.csv"
# dqn arm: afterstate TD with experience replay and target weights (settings of the HyeongWoo branch, 2b81027)
DQN = {"ntuple_replay": True, "ntuple_target": True, "batch_size": 32, "replay_capacity": 200000,
       "learning_starts": 2000, "train_every": 4, "target_update_every": 1000}
PLAN_NAME = re.compile(r"nt(?P<pattern>17x4|8x6|12x6)(?P<r>r?)(?P<s>s?)(?P<dqn>_rp_tg)?(?:_restart(?P<restart>\d+))?"
                       r"_(?P<learner>td0|tc|btc|btd)(?:_e(?P<e>[\d.]+))?$")
TILES = (512, 1024, 2048, 4096, 8192)
CURVE_FIELDS = ["name", "step", "train_games", "episodes", "completed",
                "mean", "std", "ci95", "median", "max_tile"] + [f"rate_{t}" for t in TILES]


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def evaluate(out_dir, checkpoint, std):
    """evaluate.py once per checkpoint; a finished result is reused. Returns True if no game was truncated."""
    if (out_dir / "summary.json").exists():
        return True
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "evaluate.py", "--checkpoint", str(checkpoint), "--episodes", str(std["eval_episodes"]),
           "--seed", str(std["eval_seed"]), "--max-steps", str(std["eval_max_steps"]), "--device", "cpu",
           "--threads", "1", "--output", str(out_dir)]
    log = out_dir.with_name(out_dir.name + ".log")
    with log.open("w", encoding="utf-8") as f:
        code = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
    if code not in (0, 2):
        raise SystemExit(f"evaluate.py exited with {code}; see {log}")
    log.unlink()
    return code == 0


def episode_stats(eval_dir):
    with (eval_dir / "episodes.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    done = [r for r in rows if r["terminated"] == "True" and r["truncated"] == "False"]
    scores = np.array([int(r["score"]) for r in done], dtype=float)
    tiles = np.array([int(r["max_tile"]) for r in done], dtype=int)
    n = len(done)
    std = float(scores.std(ddof=1)) if n > 1 else None
    stats = {"episodes": len(rows), "completed": n, "mean": float(scores.mean()) if n else None, "std": std,
             "ci95": 1.96 * std / np.sqrt(n) if std is not None else None,
             "median": float(np.median(scores)) if n else None, "max_tile": int(tiles.max()) if n else None}
    stats.update({f"rate_{t}": float((tiles >= t).mean()) if n else None for t in TILES})
    return stats


def real_game_ends(train_dir):
    """env_steps at which a game from an empty board ended. Restart agents report segment_depth > 0 for
    segments that started from a board in the middle of an earlier game."""
    with (train_dir / "train_updates.csv").open(encoding="utf-8-sig", newline="") as f:
        restarted = {int(r["env_steps"]) for r in csv.DictReader(f)
                     if json.loads(r["metrics_json"]).get("segment_depth", 0) > 0}
    with (train_dir / "train_episodes.csv").open(encoding="utf-8-sig", newline="") as f:
        return [int(r["env_steps"]) for r in csv.DictReader(f)
                if r["terminated"] == "True" and int(r["env_steps"]) not in restarted]


def cmd_run(args):
    std = TEST if args.test else STANDARD
    config_path = ROOT / "configs" / f"{args.config}.json"
    load_config(config_path)  # validate before any work
    dirty = bool(git("status", "--porcelain", "--untracked-files=no"))
    if dirty and not args.test:
        raise SystemExit("Uncommitted code changes: commit first so the result records a clean commit (or use --test).")
    run_dir = (ROOT / "outputs" / "exp_test" if args.test else RESULTS / std["protocol"]) / args.config
    train_dir = run_dir / "train"
    if not (train_dir / "final.pt").exists():
        if run_dir.exists() and any(run_dir.iterdir()):
            raise SystemExit(f"{run_dir} holds an unfinished run; delete it and run again.")
        run_dir.mkdir(parents=True, exist_ok=True)
        raw = json.loads(config_path.read_text(encoding="utf-8-sig"))
        raw.update(total_steps=std["steps"], checkpoint_every=std["every"], seed=std["seed"],
                   output_dir=train_dir.relative_to(ROOT).as_posix())
        (run_dir / "config_input.json").write_text(json.dumps(raw, indent=2), encoding="utf-8")
        meta = {"config": args.config, **std, "commit": git("rev-parse", "--short", "HEAD"), "dirty": dirty,
                "python": platform.python_version(), "platform": platform.platform(),
                "cpu": platform.processor(), "started": time.strftime("%Y-%m-%d %H:%M:%S")}
        print(f"[{args.config}] training {std['steps']:,} steps, seed {std['seed']} (commit {meta['commit']})", flush=True)
        with (run_dir / "train_log.txt").open("w", encoding="utf-8") as f:
            code = subprocess.run([sys.executable, "train.py", "--config", str(run_dir / "config_input.json")],
                                  cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
        if code:
            raise SystemExit(f"Training exited with {code}; see {run_dir / 'train_log.txt'}")
        info = json.loads((train_dir / "run_info.json").read_text(encoding="utf-8"))
        meta.update(finished=time.strftime("%Y-%m-%d %H:%M:%S"), steps_per_second=round(info["steps_per_second"]),
                    numpy=info.get("numpy"), torch=info.get("torch"))
        (run_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    steps = list(range(std["every"], std["steps"], std["every"]))
    points = [(s, train_dir / f"step_{s}.pt") for s in steps] + [(std["steps"], train_dir / "final.pt")]
    evaluated = [(s, p) for s, p in points if (run_dir / "eval" / f"step_{s:07d}" / "summary.json").exists()]
    missing = [(s, p) for s, p in points if (s, p) not in evaluated]
    if any(not p.exists() for _, p in missing):
        raise SystemExit(f"{run_dir}: checkpoints for unevaluated steps are gone; delete the run and run again.")
    print(f"[{args.config}] evaluating {len(missing)} checkpoints x {std['eval_episodes']} games", flush=True)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        complete = list(pool.map(lambda p: evaluate(run_dir / "eval" / f"step_{p[0]:07d}", p[1], std), missing))
    if not all(complete):
        print("WARNING: some evaluation games were truncated at the move limit and excluded")

    ends = real_game_ends(train_dir)
    rows = [{"name": args.config, "step": s, "train_games": sum(e <= s for e in ends),
             **episode_stats(run_dir / "eval" / f"step_{s:07d}")} for s, _ in points]
    with (run_dir / "curve.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CURVE_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    for path in train_dir.glob("step_*.pt"):  # all checkpoints are evaluated; final.pt and tc_state.npz stay
        path.unlink()
    print(f"[{args.config}] done: {std['steps'] / 1e6:g}M mean {rows[-1]['mean']:,.0f}"
          + ("" if args.test else f". Commit with: git add {run_dir.relative_to(ROOT).as_posix()}"))


def pattern_of(config):
    found = re.match(r"nt(2x4_2x6|\d+x\d+)", config.get("ntuple_pattern") or config["algorithm"])
    return found.group(1) if found else config.get("ntuple_pattern") or config["algorithm"]


def cmd_table(args, std=STANDARD, results=RESULTS):
    runs = []
    for curve in sorted((results / std["protocol"]).glob("*/curve.csv")):
        with curve.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        meta = json.loads((curve.parent / "meta.json").read_text(encoding="utf-8"))
        config = json.loads((curve.parent / "train" / "config.json").read_text(encoding="utf-8"))
        runs.append({"name": curve.parent.name, "rows": rows, "meta": meta, "pattern": pattern_of(config)})
    if not runs:
        raise SystemExit("no results/p5m/*/curve.csv yet")
    out = results / "_summary"
    out.mkdir(parents=True, exist_ok=True)
    marks = list(range(2 * std["every"], std["steps"] + 1, 2 * std["every"]))  # 1M, 2M, ..., 5M
    header = ["config", *[f"{m / 1e6:g}M" for m in marks], "median", "rate_2048", "rate_4096", "rate_8192",
              "steps_per_second", "commit"]
    table = []
    for run in runs:
        by_step = {int(r["step"]): r for r in run["rows"]}
        last = by_step[marks[-1]]
        table.append([run["name"], *[round(float(by_step[m]["mean"])) for m in marks], round(float(last["median"])),
                      *[round(100 * float(last[f"rate_{t}"])) for t in (2048, 4096, 8192)],
                      run["meta"].get("steps_per_second"), run["meta"].get("commit")])
    with (out / "table.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([header, *table])
    md = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(f"{v:,}" if isinstance(v, int) else str(v) for v in row) + " |" for row in table]
    (out / "table.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    patterns = sorted({r["pattern"] for r in runs})
    fig, axes = plt.subplots(1, len(patterns), figsize=(6 * len(patterns), 4.5), sharey=True, squeeze=False)
    for ax, pattern in zip(axes[0], patterns):
        for run in (r for r in runs if r["pattern"] == pattern):
            ax.plot([int(r["step"]) / 1e6 for r in run["rows"]], [float(r["mean"]) for r in run["rows"]],
                    marker="o", ms=3, lw=1.6, label=run["name"])
        ax.set_title(pattern, loc="left")
        ax.set_xlabel("training steps (M)")
        ax.grid(True, color="#e7e7e7")
        ax.legend(fontsize=7, frameon=False)
    axes[0][0].set_ylabel("mean score (evaluate.py seed 2026, 100 games)")
    fig.tight_layout()
    fig.savefig(out / "curves.png", dpi=130)
    print(f"{len(runs)} runs -> {out / 'table.md'}, {out / 'table.csv'}, {out / 'curves.png'}")


def read_plan():
    with PLAN.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def plan_settings(row):
    """Settings of one arm of the table, only the values that differ from the defaults (settings.py)."""
    settings = {"algorithm": "ntuple", "ntuple_pattern": row["pattern"]}
    if row["pattern"] != "17x4":
        settings["ntuple_symmetric"] = True  # every 6-tuple network shares weights over the 8 symmetries
    if int(row["redundant"]):
        settings["ntuple_redundant"] = True
    if row["learner"] in ("tc", "btc", "btd"):
        settings["ntuple_learner"] = row["learner"]
    if int(row["restart"]):
        settings["ntuple_restart"] = int(row["restart"])
    if row["learner"] == "dqn":
        settings.update(DQN)
    settings.update(learning_rate=float(row["learning_rate"]), gamma=1.0)
    return settings


def name_problems(row):
    """The config name must say what the row says (naming rule in EXPERIMENTS.md, section 2)."""
    m = PLAN_NAME.match(row["config"])
    if not m:
        return ["does not follow the naming rule"]
    learner = "dqn" if m["dqn"] else {"td0": "td", "tc": "tc", "btc": "btc", "btd": "btd"}[m["learner"]]
    checks = [(m["pattern"], row["pattern"], "pattern"), (bool(m["r"]), bool(int(row["redundant"])), "redundant"),
              (bool(m["s"]), row["pattern"] != "17x4", "symmetric"), (learner, row["learner"], "learner"),
              (int(m["restart"] or 0), int(row["restart"]), "restart"),
              (m["dqn"] is None or m["learner"] == "td0", True, "dqn is td0 with replay and target")]
    if m["e"] is not None:
        checks.append((round(float(m["e"]) / 100, 6), round(float(row["learning_rate"]), 6), "learning rate"))
    return [f"name says {label} {a!r}, plan says {b!r}" for a, b, label in checks if a != b]


def cmd_configs(args):
    written, problems = [], []
    for row in read_plan():
        path = ROOT / "configs" / f"{row['config']}.json"
        settings = plan_settings(row)
        problems += [f"{row['config']}: {p}" for p in name_problems(row)]
        if path.exists():
            existing = json.loads(path.read_text(encoding="utf-8-sig"))
            if existing != settings:
                problems.append(f"{row['config']}: configs/ has {existing}, the plan gives {settings}")
            continue
        path.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
        load_config(path)  # validate what was written
        written.append(row["config"])
    print(f"wrote {len(written)} configs" + (": " + ", ".join(written) if written else ""))
    if problems:
        raise SystemExit("plan and configs disagree:\n  " + "\n  ".join(problems))
    print("every config matches experiments/plan.csv")


def cmd_status(args):
    done, todo = [], []
    for row in read_plan():
        curve = RESULTS / STANDARD["protocol"] / row["config"] / "curve.csv"
        rows = list(csv.DictReader(curve.open(encoding="utf-8"))) if curve.exists() else []
        if rows and int(rows[-1]["step"]) == STANDARD["steps"]:
            done.append(f"  {row['config']:34s} {float(rows[-1]['mean']):>9,.0f}")
        else:
            todo.append(f"  {row['config']:34s} {'(unfinished run in results/)' if curve.parent.exists() else ''}")
    print(f"done {len(done)} / {len(done) + len(todo)}")
    print("\n".join(done))
    print(f"to run ({len(todo)}):")
    print("\n".join(todo))


def cmd_check(args):
    ok = True
    if sys.version_info[:2] != (3, 12):
        print(f"WARNING: Python {platform.python_version()}; the standard is 3.12")
        ok = False
    import importlib.metadata as md
    for line in (ROOT / "requirements-tested.txt").read_text(encoding="utf-8").splitlines():
        if "==" in line and not line.startswith("#"):
            name, want = line.split("==")
            have = md.version(name).split("+")[0]
            print(f"{name}: {have} (standard {want})")
            ok &= have == want
    code = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-q"], cwd=ROOT).returncode
    ok &= code == 0
    print("environment OK" if ok else "CHECK the lines above before running experiments")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="train and evaluate one config with the standard")
    run.add_argument("config", help="config file name in configs/ without .json")
    run.add_argument("--jobs", type=int, default=1, help="evaluations in parallel (results are the same)")
    run.add_argument("--test", action="store_true", help="20k-step trial into outputs/exp_test/")
    sub.add_parser("table", help="collect results/p5m into results/_summary")
    sub.add_parser("status", help="arms of experiments/plan.csv with and without results")
    sub.add_parser("configs", help="write missing configs from experiments/plan.csv and check the others")
    sub.add_parser("check", help="check Python, package versions and unit tests")
    args = parser.parse_args()
    {"run": cmd_run, "table": cmd_table, "check": cmd_check, "status": cmd_status,
     "configs": cmd_configs}[args.command](args)


if __name__ == "__main__":
    main()
