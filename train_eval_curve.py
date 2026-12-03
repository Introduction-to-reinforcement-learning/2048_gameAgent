"""Train exactly like train.py, and evaluate the agent at every checkpoint step while training.

At each checkpoint step (config.checkpoint_every, or --eval-every) and at the end, the agent is
evaluated on the evaluate.py protocol (100 games, seeds 2026.., greedy) and one row is appended
to <output>/eval_curve.csv; at the end eval_curve.png is drawn. The evaluation only calls
act(training=False), so the training run itself is identical to train.py with the same config.

    python train_eval_curve.py --config configs/ntuple_8x6_afterstate_dqn_5m.json --eval-every 500000
    python train_eval_curve.py --config configs/ntuple_12x6_afterstate_dqn_5m.json --eval-every 500000 --no-step-files

--no-step-files skips writing the intermediate step_*.pt files (final.pt is still written):
useful for large n-tuple networks, whose checkpoints are 1.1 GB (8x6) or 1.6 GB (12x6) each.
Extra time: one evaluation per point (about 1-3 minutes per 100 games for strong n-tuple agents).
"""
import argparse
from pathlib import Path
import train as train_module
from agents.registry import create_agent
from eval_curve import append_row, evaluate_point
from plot_eval_curves import plot_panels
from settings import load_config


def main():
    parser = argparse.ArgumentParser(description="train.py + an evaluation at every checkpoint step")
    parser.add_argument("--config", required=True)
    parser.add_argument("--steps", type=int, help="override total_steps")
    parser.add_argument("--output", help="override output_dir")
    parser.add_argument("--device", help="override device")
    parser.add_argument("--eval-every", type=int, help="evaluation interval in env steps "
                        "(default: the config's checkpoint_every)")
    parser.add_argument("--no-step-files", action="store_true", help="do not write step_*.pt")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--max-steps", type=int, default=20000)
    args = parser.parse_args()

    config = load_config(args.config)
    if args.steps is not None:
        config.total_steps = args.steps
    if args.output:
        config.output_dir = args.output
    if args.device:
        config.device = args.device
    if args.eval_every is not None:
        config.checkpoint_every = args.eval_every
    config.validate()
    output = Path(config.output_dir)
    curve = output / "eval_curve.csv"

    def create_with_eval(cfg):
        agent = create_agent(cfg)
        save = agent.save

        def save_with_eval(path):
            path = Path(path)
            row = evaluate_point(agent, agent.env_steps, args.episodes, args.seed, args.max_steps,
                                 path.name if (path.name == "final.pt" or not args.no_step_files) else "")
            append_row(curve, row)
            print(f"[eval] steps {agent.env_steps:,}: mean {row['mean_score']} (±{row['score_se']} SE), "
                  f">=2048 {row['rate_2048']}, {row['eval_seconds']}s", flush=True)
            if path.name == "final.pt" or not args.no_step_files:
                save(path)

        agent.save = save_with_eval
        return agent

    train_module.create_agent = create_with_eval   # train() builds its agent through this name
    train_module.train(config)
    plot_panels([(output.name, [(output.name, output)])], output / "eval_curve.png",
                title=f"{output.name}: {args.episodes} games per point")
    print(f"Evaluation curve: {curve} and {output / 'eval_curve.png'}")


if __name__ == "__main__":
    main()
