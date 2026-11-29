"""N-tuple network with afterstate TD(0) (Szubert & Jaskowski, 2014).

The value of an afterstate (board after sliding, before the random tile) is the sum of
lookup-table weights indexed by the tile exponents on fixed groups of cells.
Actions maximize immediate score + V(afterstate); the random tile spawns supply exploration.
Use reward='score' so the TD target and the action values share the same scale.
"""
from pathlib import Path
import numpy as np
import torch
from agents.base_agent import ENVIRONMENT_ID, ActionResult, BaseAgent, read_checkpoint
from env import move_board

# Cells are numbered row-major from 0 to 15.
ROWS = [[4 * r + c for c in range(4)] for r in range(4)]
COLUMNS = [[4 * r + c for r in range(4)] for c in range(4)]
SQUARES = [[4 * r + c, 4 * r + c + 1, 4 * r + c + 4, 4 * r + c + 5]
           for r in range(3) for c in range(3)]
PATTERNS = {"17x4": ROWS + COLUMNS + SQUARES}


class NTupleNetwork:
    """Sum of one lookup table per tuple. Exponents run from 0 (empty) to values-1 (2^15 = 32768)."""
    def __init__(self, patterns, values=16):
        self.patterns = np.array(patterns)
        self.values = values
        self.place = values ** np.arange(self.patterns.shape[1] - 1, -1, -1)
        self.lut = np.zeros((len(self.patterns), values ** self.patterns.shape[1]))
        self.rows = np.arange(len(self.patterns))

    def indices(self, board):
        board = np.asarray(board).ravel()
        exponents = np.zeros(16, dtype=np.int64)
        exponents[board > 0] = np.log2(board[board > 0]).astype(np.int64)
        if exponents.max() >= self.values:
            raise ValueError(f"Tile exceeds the n-tuple range (2^{self.values - 1})")
        return exponents[self.patterns] @ self.place

    def value(self, board):
        return float(self.lut[self.rows, self.indices(board)].sum())

    def update(self, board, step):
        self.lut[self.rows, self.indices(board)] += step


class NTupleAgent(BaseAgent):
    """17x4-tuple afterstate TD(0). Subclasses can change `pattern` or the update rule."""
    pattern = "17x4"

    def __init__(self, config):
        self.config = config.validate()
        self.network = NTupleNetwork(PATTERNS[self.pattern])
        self.env_steps = 0
        self.updates = 0
        self.pending = None
        self.previous = None  # afterstate waiting for the next reward to form its target
        self.errors = []

    def act(self, state, action_mask, training=False):
        best_value, best_action = -np.inf, None
        for action in np.flatnonzero(action_mask):
            afterstate, reward, _ = move_board(state, int(action))
            value = reward + self.network.value(afterstate)
            if value > best_value:
                best_value, best_action = value, int(action)
        if best_action is None:
            raise ValueError("act() requires at least one legal action; do not select actions in terminal states")
        return ActionResult(best_action)

    def observe(self, transition):
        self.pending = transition
        self.env_steps += 1

    def learn(self):
        t, self.pending = self.pending, None
        if t is None:
            return {}
        afterstate = move_board(t.state, t.action)[0]
        # V(s'_prev) <- r + gamma * V(s'): the reward of this move closes the previous afterstate.
        if self.previous is not None:
            self.td_update(self.previous, t.reward + self.config.gamma * self.network.value(afterstate))
        self.previous = afterstate
        if t.terminated:
            self.td_update(afterstate, 0.0)
        if not (t.terminated or t.truncated):
            return {}
        # A truncated tail has no target yet, so its last afterstate is left unchanged.
        self.previous = None
        errors, self.errors = np.array(self.errors), []
        return {"loss": float(np.mean(errors ** 2)) if len(errors) else 0.0,
                "mean_abs_td": float(np.mean(np.abs(errors))) if len(errors) else 0.0,
                "updates": self.updates}

    def td_update(self, afterstate, target):
        error = target - self.network.value(afterstate)
        self.network.update(afterstate, self.config.learning_rate * error)
        self.errors.append(error)
        self.updates += 1

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"format_version": 1, "environment": ENVIRONMENT_ID,
                   "config": self.config.to_dict(), "lut": torch.from_numpy(self.network.lut),
                   "env_steps": self.env_steps, "updates": self.updates}
        temporary = path.with_suffix(path.suffix + ".tmp")
        torch.save(payload, temporary)
        temporary.replace(path)

    def load(self, path):
        payload = read_checkpoint(path)
        self.network.lut[...] = payload["lut"].numpy()
        self.env_steps = payload["env_steps"]
        self.updates = payload["updates"]
        return self
