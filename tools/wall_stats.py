"""The 32768 wall in a training log, per window of training moves (default 100M).

    python tools/wall_stats.py outputs/long/<run> --output results/<name>/wall_stats.csv

Reads <run>/train_episodes.csv (one row per game, or per restart segment) and train_updates.csv (segment_start and
segment_depth of each restart segment, logged at the same env_steps). The board sum S after m moves of a game is
about 2.2 x (m + 2): every move adds one tile, 2 (0.9) or 4 (0.1), and merges keep S (about +-80 at S = 32768, well
inside the 1024 between levels). Columns per window (a segment counts in the window where it ends):
- segments, moves: games or restart segments, and training moves
- moves_<S>: moves made with the board sum at least S (16384, then + 8192, + 4096, + 2048, + 1024, 32768)
- tries: segments that start without a 32768 tile and reach S = 31,744 (the last stretch before a 32768);
  fresh_tries: those of them that started from the beginning of a game (not restarted)
- made32768: segments that start without a 32768 tile and end with one; pass_rate = made32768 / tries
A restart segment starts from a board of the previous segment of its game (rows follow each other). Tiles never go
away, so that board has no 32768 if the previous segment ended without one; otherwise it has none if S < 32,768 there.
"""
import argparse
import csv
import json
import math
from pathlib import Path

LEVELS = (16384, 24576, 28672, 30720, 31744, 32768)
TRY_FROM, MADE = 31744, 32768


def first_move(level):
    """The first move (counted from the game start) after which the board sum is about `level`."""
    return math.ceil(level / 2.2 - 2)


def segment_starts(path):
    """env_steps -> (segment_start, segment_depth) of every restart segment in train_updates.csv."""
    starts = {}
    with path.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if '"segment_start"' in row["metrics_json"]:
                m = json.loads(row["metrics_json"])
                starts[int(row["env_steps"])] = (int(m["segment_start"]), int(m["segment_depth"]))
    return starts


def wall_stats(run, window):
    run = Path(run)
    starts = segment_starts(run / "train_updates.csv")
    marks = {level: first_move(level) for level in LEVELS}
    rows, previous_made = {}, False
    with (run / "train_episodes.csv").open(encoding="utf-8-sig") as f:
        for e in csv.DictReader(f):
            step, moves = int(e["env_steps"]), int(e["steps"])
            start, depth = starts.get(step, (0, 0))
            end, made = start + moves, int(e["max_tile"]) >= MADE
            clean = depth == 0 or not previous_made or start < marks[MADE]  # no 32768 on the start board
            previous_made = made
            r = rows.setdefault((step - 1) // window, dict.fromkeys(
                ["segments", "moves", *[f"moves_{s}" for s in LEVELS], "tries", "fresh_tries", "made32768"], 0))
            r["segments"] += 1
            r["moves"] += moves
            for level, mark in marks.items():
                r[f"moves_{level}"] += max(0, end - max(start, mark - 1))
            if clean:
                tried = end >= marks[TRY_FROM]
                r["tries"] += tried
                r["fresh_tries"] += tried and depth == 0
                r["made32768"] += made
    out = [{"window_end": (k + 1) * window, **r} for k, r in sorted(rows.items())]
    total = {key: sum(r[key] for r in out) for key in out[0] if key != "window_end"} if out else {}
    out.append({"window_end": "all", **total})
    for r in out:
        r["pass_rate"] = round(r["made32768"] / r["tries"], 4) if r.get("tries") else ""
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", help="a training output folder with train_episodes.csv and train_updates.csv")
    parser.add_argument("--window", type=int, default=100_000_000, help="training moves per row")
    parser.add_argument("--output", help="write the table as CSV here")
    args = parser.parse_args()
    rows = wall_stats(args.run, args.window)
    print(f"{'window':>10} {'moves>=16384':>13} {'>=31744':>10} {'>=32768':>9} {'tries':>7} {'fresh':>6} "
          f"{'made':>5} {'pass':>6}")
    for r in rows:
        w = r["window_end"] if r["window_end"] == "all" else f"{r['window_end'] / 1e6:,.0f}M"
        rate = f"{r['pass_rate']:.1%}" if r["pass_rate"] != "" else "-"
        print(f"{w:>10} {r['moves_16384'] / 1e6:12.2f}M {r['moves_31744'] / 1e6:9.2f}M {r['moves_32768'] / 1e6:8.2f}M "
              f"{r['tries']:7d} {r['fresh_tries']:6d} {r['made32768']:5d} {rate:>6}")
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
