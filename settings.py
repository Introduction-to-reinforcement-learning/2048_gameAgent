"""Central configuration. Reject unknown fields to catch misspelled settings."""
from dataclasses import asdict, dataclass
import json
from pathlib import Path


@dataclass
class Config:
    algorithm: str = "dqn"
    network: str = "cnn"
    encoding: str = "one_hot"
    channels: int = 32
    conv_depth: int = 32
    hidden_units: int = 128
    reward: str = "score"
    reward_scale: float = 1.0
    gamma: float = 0.99
    learning_rate: float = 0.0003
    batch_size: int = 64
    replay_capacity: int = 20000
    learning_starts: int = 1000
    train_every: int = 4
    target_update_every: int = 500
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 20000
    grad_clip: float = 10.0
    total_steps: int = 20000
    checkpoint_every: int = 5000
    evaluation_episodes: int = 100
    seed: int = 42
    device: str = "cpu"
    torch_threads: int = 1
    output_dir: str = "outputs/dqn_cnn"
    # Added for algorithm='afterstate_cnn' and network='deep_cnn'. Defaults leave the other
    # algorithms unchanged, and checkpoints saved before these fields existed still load.
    conv_layers: int = 4             # deep_cnn: number of 3x3 convolution layers
    n_step: int = 1                  # afterstate_cnn: n-step TD target (1 = TD(0))
    symmetry_augment: str = "none"   # afterstate_cnn: none | random | all (8 board symmetries)
    search_depth: int = 0            # afterstate_cnn evaluation: 0 = 1-ply, 1 = depth-1 expectimax
    # Added for algorithm='ntuple_dqn' (n-tuple network with switchable DQN components).
    ntuple_pattern: str = "17x4"     # 17x4 | 4x6 | 8x6 | 12x6 | hex tuples "012345 456789"; 6-tuples: afterstate only
    ntuple_value: str = "afterstate" # afterstate: V(afterstate) | q: Q(s, a) as in DQN
    ntuple_replay: bool = False      # learn from random minibatches of a replay buffer
    ntuple_target: bool = False      # bootstrap from a target copy of the weights

    def validate(self):
        if not 0 <= self.gamma <= 1:
            raise ValueError("gamma must be in [0, 1]")
        if not 0 <= self.epsilon_end <= self.epsilon_start <= 1:
            raise ValueError("Require 0 <= epsilon_end <= epsilon_start <= 1")
        positive = ("channels", "conv_depth", "hidden_units", "batch_size",
                    "replay_capacity", "train_every", "target_update_every",
                    "epsilon_decay_steps", "total_steps", "checkpoint_every",
                    "evaluation_episodes", "torch_threads", "conv_layers", "n_step")
        for name in positive:
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.channels < 2 or self.learning_starts < 0:
            raise ValueError("Require channels >= 2 and learning_starts >= 0")
        if self.replay_capacity < self.batch_size:
            raise ValueError("replay_capacity must be >= batch_size")
        if self.learning_rate <= 0 or self.grad_clip <= 0 or self.reward_scale <= 0:
            raise ValueError("learning_rate, grad_clip, and reward_scale must be > 0")
        if self.encoding not in {"one_hot", "log2"}:
            raise ValueError("encoding must be one_hot or log2")
        if self.reward not in {"score", "merge_bonus"}:
            raise ValueError("reward must be score or merge_bonus")
        if self.symmetry_augment not in {"none", "random", "all"}:
            raise ValueError("symmetry_augment must be none, random, or all")
        if self.search_depth not in (0, 1) or isinstance(self.search_depth, bool):
            raise ValueError("search_depth must be 0 or 1")
        return self

    def to_dict(self):
        return asdict(self)


def load_config(path):
    return Config(**json.loads(Path(path).read_text(encoding="utf-8-sig"))).validate()
