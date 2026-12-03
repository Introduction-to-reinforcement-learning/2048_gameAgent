"""n-tuple network with switchable DQN components (algorithm='ntuple_dqn').

The value function is an n-tuple network: a sum of lookup-table weights, one table per tuple of
board cells (a linear function of sparse one-hot features, i.e. tile coding). Three DQN ingredients
can be switched on independently, so their effect can be measured one at a time:

  ntuple_value  = "afterstate" : learn V(afterstate); act by argmax [r(s,a) + gamma V(after(s,a))]
                  "q"          : learn Q(s,a) with one table set per action, as in Q-learning/DQN
  ntuple_replay = true         : store transitions and learn from random minibatches (experience replay)
  ntuple_target = true         : bootstrap from a frozen copy of the weights (target network),
                                 copied every target_update_every updates

All switches off with ntuple_value="afterstate" is plain online TD(0) on afterstates
(Szubert & Jaskowski 2014). ntuple_value="q" with replay and target on is "DQN with an n-tuple
network instead of a deep network".

Targets (0 bootstrap at natural terminal states; budget truncation still bootstraps):
  afterstate: y = max_{a' legal in s'} [ r(s',a') + gamma * V(after(s',a')) ]   for sample after(s,a)
  q:          y = r + gamma * max_{a' legal in s'} Q(s',a')                        for sample (s,a)
Update for every active feature f of the sample:  w_f += (learning_rate / F) * (y - prediction),
where F is the number of active features. learning_rate is therefore the step size on the value
itself (Szubert's per-weight 0.0025 with 17 tuples corresponds to learning_rate ~= 0.0425).
With replay, the errors of a minibatch are computed first and then applied together.

Patterns (ntuple_pattern):
  "17x4": 4 rows, 4 columns and 9 2x2 squares, no weight sharing (Szubert & Jaskowski)
  "4x6" : the four 6-tuples of Yeh et al. with 8-fold symmetric sampling (afterstate only)
  "8x6" : the eight 6-tuples of Matsuzaki, symmetric sampling (afterstate only)
  "12x6": the ten distinct published 6-tuples (Yeh, Jaskowski, Matsuzaki) plus two shapes chosen
          here, 012348 and 0156ab, that no published tuple matches under rotation/reflection.
          Not a network from the literature.
  or a custom pattern in TDL2048+ notation, e.g. "012345 456789": space-separated tuples of
  hexadecimal cells 0-f (row-major, 0 = top-left, f = bottom-right), always symmetric sampling.
  Tuple definitions for 4x6 and 8x6 follow TDL2048+ (github.com/moporgic/TDL2048).
  Memory (float32, 18 tile values per cell): one 6-tuple table = 18^6 weights = 136 MB, so
  4x6 = 544 MB, 8x6 = 1.09 GB, 12x6 = 1.63 GB; ntuple_target doubles it in RAM. Checkpoints
  store only the online weights (the target copy is rebuilt from them on load).

Training:   python train.py --config configs/ntuple_dqn.json
Evaluation: python evaluate.py --checkpoint outputs/ntuple_dqn/final.pt
"""
from pathlib import Path
import numpy as np
import torch
from agents.afterstate_cnn_agent import (BASE, SYMMETRIES, batch_moves, candidate_rewards,
                                         to_exponents)
from agents.base_agent import ENVIRONMENT_ID, ActionResult, BaseAgent
from settings import Config

# name -> (list of tuples of cell indices 0..15 in row-major order, use 8-fold symmetric sampling)
PATTERNS = {
    "17x4": ([[r * 4 + c for c in range(4)] for r in range(4)]
             + [[r * 4 + c for r in range(4)] for c in range(4)]
             + [[r * 4 + c, r * 4 + c + 1, (r + 1) * 4 + c, (r + 1) * 4 + c + 1]
                for r in range(3) for c in range(3)], False),
}


def hex_tuples(text):
    """TDL2048+ notation "012345 456789" -> [[0, 1, 2, 3, 4, 5], [4, 5, 6, 7, 8, 9]]."""
    tuples = []
    for token in text.split():
        if not all(ch in "0123456789abcdefABCDEF" for ch in token) or len(set(token.lower())) != len(token):
            raise ValueError(f"Bad tuple {token!r}: use distinct hexadecimal cells 0-f")
        tuples.append([int(ch, 16) for ch in token])
    if not tuples:
        raise ValueError("A custom n-tuple pattern needs at least one tuple")
    return tuples


PATTERNS["4x6"] = (hex_tuples("012345 456789 012456 45689a"), True)
PATTERNS["8x6"] = (hex_tuples("012456 456789 012345 234569 01259a 345678 134567 01489a"), True)
PATTERNS["12x6"] = (hex_tuples("012456 456789 012345 234569 01259a 345678 134567 01489a "
                               "45689a 89abcd 012348 0156ab"), True)


def resolve_pattern(name):
    if name in PATTERNS:
        return PATTERNS[name]
    try:
        return hex_tuples(name), True
    except ValueError as error:
        raise ValueError(f"ntuple_pattern must be one of {list(PATTERNS)} or hexadecimal tuples "
                         f"such as '012345 456789' ({error})") from None
METRICS_EVERY = 100


class NTupleDQNAgent(BaseAgent):
    def __init__(self, config):
        self.config = config.validate()
        if config.ntuple_value not in {"afterstate", "q"}:
            raise ValueError("ntuple_value must be afterstate or q")
        tuples, symmetric = resolve_pattern(config.ntuple_pattern)
        if config.ntuple_value == "q" and symmetric:
            raise ValueError("Q-values are not symmetric under board transforms; "
                             "use a pattern without symmetric sampling for ntuple_value='q'")
        if len({len(t) for t in tuples}) != 1:
            raise ValueError("All tuples of a pattern must have the same length")
        self.rng = np.random.default_rng(config.seed + 1)
        self.replay_rng = np.random.default_rng(config.seed + 2)
        self.env_steps = 0
        self.updates = 0
        self.q_mode = config.ntuple_value == "q"

        size = len(tuples[0])
        self.table_size = BASE ** size
        cells, tables = [], []
        for k, tup in enumerate(tuples):
            for perm in (SYMMETRIES if symmetric else SYMMETRIES[:1]):
                cells.append(perm[np.array(tup)])
                tables.append(k)
        self.cells = np.array(cells)                                  # (F, size)
        self.offsets = np.array(tables, dtype=np.int64) * self.table_size  # (F,)
        self.powers = BASE ** np.arange(size - 1, -1, -1, dtype=np.int64)
        self.num_features = len(self.cells)
        per_action = len(tuples) * self.table_size
        self.action_stride = per_action
        self.weights = np.zeros(per_action * (4 if self.q_mode else 1), dtype=np.float32)
        # np.zeros pages are only committed when written, so an unused target copy costs no RAM.
        self.target_weights = np.zeros_like(self.weights) if config.ntuple_target else None
        self.target_needs_sync = False

        if config.ntuple_replay:
            capacity = config.replay_capacity
            if self.q_mode:
                self.buffer = {"state": np.zeros((capacity, 16), np.uint8),
                               "action": np.zeros(capacity, np.int64),
                               "reward": np.zeros(capacity, np.float32),
                               "next_state": np.zeros((capacity, 16), np.uint8)}
            else:
                self.buffer = {"after": np.zeros((capacity, 16), np.uint8),
                               "boot_after": np.zeros((capacity, 4, 16), np.uint8),
                               "boot_reward": np.zeros((capacity, 4), np.float32)}
            self.buffer["boot_mask"] = np.zeros((capacity, 4), bool)
            self.buffer["boot_terminal"] = np.zeros(capacity, bool)
        self.size = 0
        self.position = 0
        self.latest = None
        self._stats = [0.0, 0.0, 0.0, 0]   # sum of squared errors, |errors|, predictions, count

    # ----- features and values ---------------------------------------------------------------
    def feature_index(self, boards, actions=None):
        """(M, 16) exponent boards -> (M, F) flat weight indices; actions select Q tables."""
        boards = np.asarray(boards, dtype=np.uint8).reshape(-1, 16)
        index = boards[:, self.cells].astype(np.int64) @ self.powers + self.offsets
        if actions is not None:
            index = index + np.asarray(actions, dtype=np.int64)[:, None] * self.action_stride
        return index

    def evaluate(self, weights, boards, actions=None):
        return weights[self.feature_index(boards, actions)].sum(axis=1, dtype=np.float64)

    def q_values(self, weights, boards):
        """(M, 16) boards -> (M, 4) Q-values."""
        boards = np.asarray(boards, dtype=np.uint8).reshape(-1, 16)
        base = self.feature_index(boards)
        return np.stack([weights[base + a * self.action_stride].sum(axis=1, dtype=np.float64)
                         for a in range(4)], axis=1)

    def bootstrap_weights(self):
        return self.target_weights if self.target_weights is not None else self.weights

    def epsilon(self):
        fraction = min(self.env_steps / self.config.epsilon_decay_steps, 1.0)
        return self.config.epsilon_start + fraction * (
            self.config.epsilon_end - self.config.epsilon_start)

    def check_mask(self, action_mask):
        mask = np.asarray(action_mask, dtype=bool)
        if mask.shape != (4,) or not mask.any():
            raise ValueError("act() requires at least one legal action; do not select actions in terminal states")
        return mask

    def action_scores(self, exps, mask):
        """Scores used for action selection with the online weights; illegal moves are -inf."""
        scores = np.full(4, -np.inf)
        legal = np.flatnonzero(mask)
        if self.q_mode:
            scores[legal] = self.q_values(self.weights, exps.reshape(1, 16))[0, legal]
            return scores
        afters, gains, merges, _ = batch_moves(exps.reshape(1, 4, 4))
        rewards = candidate_rewards(self.config, exps.reshape(1, 4, 4), gains, merges, afters)[0]
        scores[legal] = rewards[legal] + self.config.gamma * self.evaluate(
            self.weights, afters[0, legal].reshape(-1, 16))
        return scores

    def act(self, state, action_mask, training=False):
        mask = self.check_mask(action_mask)
        if training and self.rng.random() < self.epsilon():
            return ActionResult(int(self.rng.choice(np.flatnonzero(mask))))
        scores = self.action_scores(to_exponents(state), mask)
        if training:   # random tie-breaking while learning (all-zero tables tie at the start)
            return ActionResult(int(self.rng.choice(np.flatnonzero(scores == scores.max()))))
        return ActionResult(int(np.argmax(scores)))

    # ----- experience ------------------------------------------------------------------------
    def make_sample(self, transition):
        exps = to_exponents(transition.state).reshape(1, 4, 4)
        next_exps = to_exponents(transition.next_state).reshape(1, 4, 4)
        sample = {"boot_mask": np.asarray(transition.next_action_mask, bool).copy()[None],
                  "boot_terminal": np.array([bool(transition.terminated)])}
        if self.q_mode:
            sample.update(state=exps.reshape(1, 16), action=np.array([transition.action]),
                          reward=np.array([transition.reward], np.float32),
                          next_state=next_exps.reshape(1, 16))
        else:
            afters, _, _, _ = batch_moves(exps)
            n_afters, n_gains, n_merges, _ = batch_moves(next_exps)
            sample.update(after=afters[0, transition.action].reshape(1, 16),
                          boot_after=n_afters.reshape(1, 4, 16),
                          boot_reward=candidate_rewards(self.config, next_exps, n_gains,
                                                        n_merges, n_afters))
        return sample

    def observe(self, transition):
        sample = self.make_sample(transition)
        self.env_steps += 1
        if not self.config.ntuple_replay:
            self.latest = sample
            return
        for key, value in sample.items():
            self.buffer[key][self.position] = value[0]
        self.position = (self.position + 1) % self.config.replay_capacity
        self.size = min(self.size + 1, self.config.replay_capacity)

    # ----- learning --------------------------------------------------------------------------
    def targets(self, batch):
        weights = self.bootstrap_weights()
        terminal, masks = batch["boot_terminal"], batch["boot_mask"]
        if np.any(~terminal & ~masks.any(axis=1)):
            raise ValueError("Nonterminal samples must have a legal next action")
        if self.q_mode:
            values = self.q_values(weights, batch["next_state"])
        else:
            n = len(terminal)
            values = batch["boot_reward"] + self.config.gamma * self.evaluate(
                weights, batch["boot_after"].reshape(-1, 16)).reshape(n, 4)
        best = np.where(masks, values, -np.inf).max(axis=1)
        best = np.where(terminal, 0.0, best)   # select 0, never multiply -inf
        if self.q_mode:
            return batch["reward"] + self.config.gamma * best
        return best

    def sync_target_if_needed(self):
        """After load(), the target copy is filled from the weights on the first update only, so
        evaluation of a large network never holds a second full copy in memory."""
        if self.target_weights is not None and self.target_needs_sync:
            self.target_weights[:] = self.weights
            self.target_needs_sync = False

    def update(self, batch):
        self.sync_target_if_needed()
        if self.q_mode:
            index = self.feature_index(batch["state"], batch["action"])
        else:
            index = self.feature_index(batch["after"])
        predictions = self.weights[index].sum(axis=1, dtype=np.float64)
        errors = self.targets(batch) - predictions
        if not np.all(np.isfinite(errors)):
            raise FloatingPointError("n-tuple TD error is not finite; lower learning_rate")
        step = (self.config.learning_rate / self.num_features) * errors
        # add.at accumulates repeated indices (the same weight hit twice in one batch).
        np.add.at(self.weights, index, step[:, None].astype(np.float32))
        self.updates += 1
        if self.target_weights is not None and self.updates % self.config.target_update_every == 0:
            self.target_weights[:] = self.weights
        stats = self._stats
        stats[0] += float(np.sum(errors ** 2)); stats[1] += float(np.sum(np.abs(errors)))
        stats[2] += float(np.sum(predictions)); stats[3] += len(errors)
        if self.updates % METRICS_EVERY:
            return {}
        count = max(stats[3], 1)
        metrics = {"loss": stats[0] / count, "td_abs": stats[1] / count,
                   "mean_value": stats[2] / count, "epsilon": self.epsilon(),
                   "updates": self.updates, "replay_size": self.size}
        self._stats = [0.0, 0.0, 0.0, 0]
        return metrics

    def learn(self):
        c = self.config
        if not c.ntuple_replay:
            if self.latest is None:
                return {}
            batch, self.latest = self.latest, None
            return self.update(batch)
        if (self.env_steps < c.learning_starts or self.size < c.batch_size
                or self.env_steps % c.train_every != 0):
            return {}
        indices = self.replay_rng.integers(0, self.size, c.batch_size)
        return self.update({key: value[indices] for key, value in self.buffer.items()})

    # ----- checkpoints -----------------------------------------------------------------------
    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"format_version": 1, "environment": ENVIRONMENT_ID,
                   "config": self.config.to_dict(),
                   "model": {"weights": torch.from_numpy(self.weights)},
                   "env_steps": self.env_steps, "updates": self.updates}
        temporary = path.with_suffix(path.suffix + ".tmp")
        torch.save(payload, temporary)
        temporary.replace(path)

    def load(self, path):
        # Memory-mapped: evaluation pages in only the table entries it touches. Writes stay private
        # to this process (copy-on-write), never reaching the checkpoint file.
        payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if payload.get("format_version") != 1 or payload.get("environment") != ENVIRONMENT_ID:
            raise ValueError("Unsupported checkpoint format or mismatched environment/action order")
        old = {**Config().to_dict(), **payload["config"]}
        new = self.config.to_dict()
        old.pop("device", None)
        new.pop("device", None)
        if old != new:
            raise ValueError("Use registry.load_agent to restore the checkpoint configuration automatically")
        weights = payload["model"]["weights"].numpy()
        if weights.shape != self.weights.shape or weights.dtype != np.float32:
            raise ValueError("Checkpoint weights do not match the n-tuple pattern")
        # Use the loaded array itself instead of copying it: one copy of a 1-2 GB table in memory.
        self.weights = weights
        if self.target_weights is not None:
            self.target_weights = np.zeros_like(self.weights)
            self.target_needs_sync = True   # filled from the weights at the first update
        self.env_steps = payload["env_steps"]
        self.updates = payload["updates"]
        return self
