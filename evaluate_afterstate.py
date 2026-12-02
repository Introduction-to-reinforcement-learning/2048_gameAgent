"""Evaluate an afterstate_cnn checkpoint with an optional search-depth override.

Same episodes, seeds, metrics, and output files as evaluate.py. The only addition is
--search-depth, so one trained model can be reported both at 1-ply and with expectimax:

    python evaluate_afterstate.py --checkpoint outputs/afterstate_cnn/final.pt --search-depth 0 --output outputs/ac_eval_1ply
    python evaluate_afterstate.py --checkpoint outputs/afterstate_cnn/final.pt --search-depth 1 --output outputs/ac_eval_search1
"""
import argparse
from datetime import datetime
from pathlib import Path
import torch
from agents.registry import load_agent
from evaluate import evaluate_agent
from reporting import prepare_output, write_csv, write_json, summarize, plot_evaluation


def main():
    parser = argparse.ArgumentParser(description="Evaluate an afterstate_cnn model with optional expectimax search")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--search-depth", type=int, choices=[0, 1], default=None,
                        help="0 = 1-ply greedy, 1 = depth-1 expectimax. Default: value stored in the checkpoint")
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--max-steps", type=int, default=20000)
    parser.add_argument("--output")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    agent = load_agent(args.checkpoint, args.device)
    if agent.config.algorithm != "afterstate_cnn":
        raise SystemExit("This script is for algorithm='afterstate_cnn'; use evaluate.py for other models")
    if args.search_depth is not None:
        agent.search_depth = args.search_depth
    episodes = args.episodes if args.episodes is not None else agent.config.evaluation_episodes
    model_name = f"afterstate_cnn_{agent.config.network}_search{agent.search_depth}"
    output = prepare_output(args.output or f"outputs/eval_{model_name}_{datetime.now():%Y%m%d_%H%M%S_%f}")
    records = evaluate_agent(agent, episodes, args.seed, args.max_steps)
    summary = summarize(records, model_name)
    write_csv(output / "episodes.csv", records)
    write_csv(output / "summary.csv", [summary])
    write_json(output / "summary.json", summary)
    write_json(output / "evaluation_config.json", {
        "checkpoint": str(Path(args.checkpoint).resolve()), "episodes": episodes,
        "environment_seed_start": args.seed, "max_steps": args.max_steps, "device": args.device,
        "search_depth": agent.search_depth,
        "policy": "greedy masked actions; search_depth=1 adds a depth-1 expectimax over tile spawns",
        "metric_denominator": "completed natural-terminal episodes only",
        "training_config": agent.config.to_dict()})
    plot_evaluation(records, summary, output)
    print(f"\nModel: {model_name}; completed {summary['episodes_completed']}/{episodes}")
    print(f"Mean score: {summary['mean_score']}; sample std: {summary['score_std']}")
    for tile in (512, 1024, 2048):
        rate = summary[f"rate_{tile}"]
        print(f">={tile}: {rate:.1%}" if rate is not None else f">={tile}: unavailable")
    print(f"Results: {output}")
    if not summary["evaluation_complete"]:
        print("INCOMPLETE: truncated games were excluded. Increase --max-steps and evaluate again.")
        raise SystemExit(2)


if __name__ == "__main__":
    main()
