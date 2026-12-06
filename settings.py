"""Central configuration. Reject unknown fields to catch misspelled settings.

A config file names one experiment arm and lists only the values that differ from the defaults below.
Options added after the template are off by default, so older configs keep their meaning; a value that the
chosen algorithm does not use must stay at its default (validate() rejects it), so nothing is silently ignored.
"""
from dataclasses import MISSING, asdict, dataclass, field, fields
import json
from pathlib import Path

NTUPLE_PATTERNS = ("17x4", "2x4_2x6", "4x6", "8x6", "12x6")
NTUPLE_TABLES = ("stage", "mobility")
# Settings of the neural-network agents (template DQN/REINFORCE and algorithm="afterstate").
TORCH_SETTINGS = ("network", "encoding", "channels", "conv_depth", "hidden_units", "batch_size", "replay_capacity",
                  "learning_starts", "train_every", "target_update_every", "epsilon_start", "epsilon_end",
                  "epsilon_decay_steps", "grad_clip", "conv_layers", "n_step", "symmetry_augment")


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
<<<<<<< HEAD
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
=======
    output_dir: str = ""  # empty: outputs/<config file name> (load_config), or outputs/<algorithm>
    # network="deep_cnn" and algorithm="afterstate" (agents/afterstate_agent.py)
    conv_layers: int = 4  # deep_cnn: number of 3x3 convolution layers
    n_step: int = 1  # afterstate: n-step TD target (1 = TD(0))
    symmetry_augment: str = "none"  # afterstate: none | random | all (8 board symmetries) of training inputs
    # algorithm="ntuple" (agents/ntuple/). learning_rate is the step on V itself; each weight moves by
    # learning_rate / (weights read per board). Every option below is off by default.
    ntuple_pattern: str = ""  # required: 17x4 | 2x4_2x6 | 4x6 | 8x6 | 12x6
    ntuple_symmetric: bool = False  # read each tuple at the 8 rotations/reflections, sharing its table
    ntuple_redundant: bool = False  # add small tuples lying inside the 6-tuples (Jaskowski, 2018)
    ntuple_tables: list = field(default_factory=list)  # global tables: stage (big-tile counts), mobility
    ntuple_learner: str = "td"  # td | tc (temporal coherence) | btc (TC backward over each finished game)
    ntuple_tc_float64: bool = False  # keep the TC statistics in float64 (tc, btc)
    ntuple_restart: int = 0  # restart length L (Matsuzaki, 2017); 0 = off
    ntuple_init_value: float = 0.0  # optimistic initial value of every afterstate (Guei et al., 2021); 0 = off
    ntuple_value: str = "afterstate"  # afterstate: V(afterstate) | q: Q(s, a) with one table set per action
    ntuple_replay: bool = False  # learn from random minibatches (batch_size, replay_capacity, learning_starts, train_every)
    ntuple_target: bool = False  # bootstrap from a copy of the weights synced every target_update_every updates
    ntuple_explore: bool = False  # epsilon-greedy moves while training (epsilon_start, epsilon_end, epsilon_decay_steps)
>>>>>>> main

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
        if not self.output_dir:
            self.output_dir = f"outputs/{self.algorithm}"
        defaults = {f.name: f.default_factory() if f.default_factory is not MISSING else f.default for f in fields(self)}
        unused = [f"{name}={getattr(self, name)!r}" for name in self.unused_settings()
                  if getattr(self, name) != defaults[name]]
        if unused:
            raise ValueError(f"algorithm={self.algorithm!r} does not use {', '.join(unused)}; remove them from the config")
        if self.algorithm == "ntuple":
            self.validate_ntuple()
        return self

    def unused_settings(self):
        """Settings the chosen algorithm ignores; validate() requires them to keep their defaults."""
        if self.algorithm == "ntuple":
            used = set()
            if self.ntuple_replay:
                used |= {"batch_size", "replay_capacity", "learning_starts", "train_every"}
            if self.ntuple_target:
                used.add("target_update_every")
            if self.ntuple_explore:
                used |= {"epsilon_start", "epsilon_end", "epsilon_decay_steps"}
            # Actions compare the raw score gain with V, so the reward must be the plain score.
            return [name for name in TORCH_SETTINGS + ("reward", "reward_scale") if name not in used]
        unused = [f.name for f in fields(self) if f.name.startswith("ntuple_")]
        if self.algorithm != "afterstate":
            unused += ["n_step", "symmetry_augment"]
        if self.network != "deep_cnn":
            unused.append("conv_layers")
        return unused

    def validate_ntuple(self):
        if self.ntuple_pattern not in NTUPLE_PATTERNS:
            raise ValueError(f"ntuple_pattern is required, one of {', '.join(NTUPLE_PATTERNS)}")
        if self.ntuple_learner not in {"td", "tc", "btc"}:
            raise ValueError("ntuple_learner must be td, tc, or btc")
        if self.ntuple_value not in {"afterstate", "q"}:
            raise ValueError("ntuple_value must be afterstate or q")
        tables = self.ntuple_tables
        if not isinstance(tables, list) or len(set(tables)) != len(tables) or not set(tables) <= set(NTUPLE_TABLES):
            raise ValueError(f"ntuple_tables must be a list of distinct names from {', '.join(NTUPLE_TABLES)}")
        if not isinstance(self.ntuple_restart, int) or isinstance(self.ntuple_restart, bool) or self.ntuple_restart < 0:
            raise ValueError("ntuple_restart must be a non-negative integer")
        if self.ntuple_init_value < 0:
            raise ValueError("ntuple_init_value must be >= 0")
        rules = [
            (self.ntuple_redundant and self.ntuple_pattern not in {"4x6", "8x6", "12x6"},
             "ntuple_redundant needs a 6-tuple pattern (4x6, 8x6, 12x6)"),
            (self.ntuple_tc_float64 and self.ntuple_learner == "td", "ntuple_tc_float64 needs ntuple_learner tc or btc"),
            ((self.ntuple_replay or self.ntuple_target) and self.ntuple_learner != "td",
             "ntuple_replay and ntuple_target work with ntuple_learner='td' only"),
            (self.ntuple_value == "q" and self.ntuple_learner != "td", "ntuple_value='q' needs ntuple_learner='td'"),
        ]
        for broken, message in rules:
            if broken:
                raise ValueError(message)

    def to_dict(self):
        return asdict(self)


def load_config(path):
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    data.setdefault("output_dir", f"outputs/{Path(path).stem}")
    return Config(**data).validate()
