"""Continue training an n-tuple agent from a checkpoint, using the shared train.py loop unchanged.
Not part of the experiment standard (EXPERIMENTS.md); for long runs that stopped or need more steps.

    python tools/resume.py --checkpoint outputs/<run>/final.pt --config <config.json>

The agent is built from --config and loads the checkpoint's weights; a TC agent also picks up the
tc_state.npz saved beside the checkpoint. train.py then runs config.total_steps more steps into a new
output directory. The config may choose other options with the same table layout, for example to
continue a TD run with TC. Use a new seed so the continuation does not replay the first run's games.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import train as shared  # noqa: E402
from agents.registry import create_agent  # noqa: E402
from settings import load_config  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    agent = create_agent(config)
    agent.load(args.checkpoint)
    shared.create_agent = lambda _config: agent  # train.py builds its agent through this name
    shared.train(config)


if __name__ == "__main__":
    main()
