"""Key boards seen while training (ntuple_collect). For the 32768 wall: where games pass its stages, where they end
there, and the boards that led to each 32768, to start later training from them (stage-2 weights, restarts near
the wall). Recording only reads the transitions: weights and random numbers are the same with and without it.

Board sum S = sum of the tiles (about 2.2 x moves; a merge keeps S, a new tile adds 2 or 4), so a game passes each
level of S once. Kinds:
- tile16384:       the board on which the first 16384 tile of a game appears
- sum24576 ... sum31744: the board on which S first reaches 16384 + 8192, + 4096, + 2048, + 1024
- end:             a natural game end with S >= 28,672 (the last board)
- path:            the BEFORE boards up to and including the board on which a 32768 tile appears
A segment restarted from the middle of a game (ntuple_restart) passes the levels after its start board again;
each pass is recorded, as it is another try from the same game.

Boards are stored as exponents (uint8, 0 = empty), the KEEP most recent of each kind, every path, with the training
step. agent.save() writes them to boards.npz beside the checkpoint (one file, rewritten at every save).
"""
from collections import deque
from pathlib import Path
import warnings

import numpy as np

LEVELS = {"sum24576": 24576, "sum28672": 28672, "sum30720": 30720, "sum31744": 31744}
KINDS = ("tile16384", *LEVELS, "end")
END_FROM = 28672
KEEP = 20000
BEFORE = 1024


def exponents(board):
    board = np.asarray(board).ravel()
    out = np.zeros(16, np.uint8)
    filled = board > 0
    out[filled] = np.log2(board[filled]).astype(np.uint8)
    return out


class BoardCollector:
    def __init__(self, uses_history):
        self.uses_history = uses_history  # restart keeps the agent's history of states; otherwise keep our own
        self.recent = deque(maxlen=BEFORE)
        self.boards = {k: np.zeros((KEEP, 16), np.uint8) for k in KINDS}
        self.steps = {k: np.zeros(KEEP, np.int64) for k in KINDS}
        self.seen = dict.fromkeys(KINDS, 0)
        self.paths, self.path_steps = [], []

    def record(self, kind, board, step):
        i = self.seen[kind] % KEEP
        self.boards[kind][i], self.steps[kind][i] = exponents(board), step
        self.seen[kind] += 1

    def observe(self, t, step, history):
        """t: the transition of training step `step`; history: the agent's restart history (state first), or None."""
        before, after = t.state, t.next_state
        if not self.uses_history:
            self.recent.append(before)
        low, high = int(before.max()), int(after.max())
        if low < 16384 <= high:
            self.record("tile16384", after, step)
        if low < 32768 <= high:
            states = [h[0] for h in history[-(BEFORE - 2):]] + [before] if self.uses_history else list(self.recent)
            path = np.zeros((BEFORE, 16), np.uint8)
            boards = states[-(BEFORE - 1):] + [after]
            path[BEFORE - len(boards):] = [exponents(b) for b in boards]
            self.paths.append(path)
            self.path_steps.append(step)
        s0, s1 = int(before.sum()), int(after.sum())
        for kind, level in LEVELS.items():
            if s0 < level <= s1:
                self.record(kind, after, step)
        if t.terminated and s1 >= END_FROM:
            self.record("end", after, step)
        if (t.terminated or t.truncated) and not self.uses_history:
            self.recent.clear()

    def save(self, path, env_steps):
        """Write boards.npz beside the checkpoint at `path`, oldest board of each kind first."""
        arrays = {"env_steps": env_steps, "keep": KEEP, "before": BEFORE}
        for kind in KINDS:
            n = self.seen[kind]
            order = np.arange(n - min(n, KEEP), n) % KEEP
            arrays[kind], arrays[kind + "_steps"], arrays[kind + "_seen"] = (
                self.boards[kind][order], self.steps[kind][order], n)
        arrays["path"] = np.array(self.paths, np.uint8).reshape(-1, BEFORE, 16)
        arrays["path_steps"] = np.array(self.path_steps, np.int64)
        temporary = Path(path).with_name("boards.tmp")
        with temporary.open("wb") as f:
            np.savez_compressed(f, **arrays)
        temporary.replace(Path(path).with_name("boards.npz"))

    def restore(self, file, env_steps):
        """Continue from the boards.npz of the checkpoint being loaded (training continued with tools/resume.py)."""
        if not Path(file).exists():
            return
        with np.load(file) as saved:
            if int(saved["env_steps"]) != env_steps:
                warnings.warn(f"{file} belongs to another checkpoint; board collection starts empty")
                return
            for kind in KINDS:
                boards, steps, n = saved[kind], saved[kind + "_steps"], int(saved[kind + "_seen"])
                start = n - len(boards)
                for j in range(len(boards)):
                    self.boards[kind][(start + j) % KEEP], self.steps[kind][(start + j) % KEEP] = boards[j], steps[j]
                self.seen[kind] = n
            self.paths, self.path_steps = list(saved["path"]), saved["path_steps"].tolist()
