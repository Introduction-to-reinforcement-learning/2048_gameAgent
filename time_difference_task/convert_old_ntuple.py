"""Convert a pre-integration n-tuple checkpoint (base 18, {"model": {"weights"}}) to the current format (base 16, "lut").

    python tools/convert_old_ntuple.py --old outputs/ntuple_afterstate_dqn_5m/final.pt \
        --config configs/nt17x4_td0.json --out outputs/converted/nt17x4_old_dqn.pt \
        --check outputs/ntuple_afterstate_dqn_5m_eval/summary.json

Only the value table is converted: no replay buffer, target copy, TC statistics or RNG state.
Weights of tiles 65536 and 131072 (exponents 16, 17) are dropped and reported. The tuple list and order of
--config must be the ones the old run used; --check re-evaluates and compares with the old evaluation, so a
wrong layout shows up as a different score. Not part of any experiment protocol: the old runs used other code.
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agents.ntuple.agent import NTupleAgent  # noqa: E402
from agents.ntuple.network import PATTERNS, REDUNDANT  # noqa: E402
from evaluate import evaluate_agent  # noqa: E402
from settings import load_config  # noqa: E402

OLD_BASE = 18


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--old", required=True)
    parser.add_argument("--config", required=True, help="current config with the same tuples as the old run")
    parser.add_argument("--out", required=True)
    parser.add_argument("--check", help="old evaluation summary.json to compare against (seed 2026, 100 games)")
    args = parser.parse_args()

    config = load_config(args.config)
    if config.ntuple_tables or config.ntuple_value == "q":
        raise SystemExit("Only plain afterstate value tables can be converted")
    agent = NTupleAgent(config)
    shapes = PATTERNS[config.ntuple_pattern] + (REDUNDANT if config.ntuple_redundant else [])
    old = torch.load(args.old, map_location="cpu", weights_only=False)["model"]["weights"].numpy().reshape(-1)
    expected = sum(OLD_BASE ** len(s) for s in shapes)
    if old.size != expected:
        raise SystemExit(f"Old table has {old.size} weights; {args.config} needs {expected} in base {OLD_BASE}. "
                         "Different tuple set: not convertible.")
    parts, dropped, start = [], 0, 0
    for s in shapes:
        n = len(s)
        digits = np.array(list(itertools.product(range(16), repeat=n)))  # most significant digit first
        keep = digits @ (OLD_BASE ** np.arange(n - 1, -1, -1))
        block = old[start:start + OLD_BASE ** n]
        parts.append(block[keep])
        dropped += int(np.count_nonzero(np.delete(block, keep)))
        start += OLD_BASE ** n
    agent.network.lut = np.concatenate(parts).astype(agent.network.lut.dtype)
    print(f"converted {old.size} -> {agent.network.lut.size} weights; nonzero weights dropped: {dropped}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    agent.save(args.out)
    print(f"saved {args.out}")

    if args.check:
        old_summary = json.loads(Path(args.check).read_text(encoding="utf-8"))
        records = evaluate_agent(agent, episodes=100, seed=2026, max_steps=20000, progress=False)
        mean = float(np.mean([r["score"] for r in records]))
        print(f"re-evaluated mean {mean:.1f}; old summary: {old_summary}")


if __name__ == "__main__":
    main()
