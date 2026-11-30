"""N-tuple networks with afterstate TD(0) (Szubert & Jaskowski, 2014).

The value of an afterstate (board after sliding, before the random tile) is the sum of
lookup-table weights indexed by the tile exponents on fixed groups of cells.
Actions maximize immediate score + V(afterstate); the random tile spawns supply exploration.
Use reward='score' so the TD target and the action values share the same scale.
"""
from functools import lru_cache
from pathlib import Path
import warnings
import numpy as np
import torch
from agents.base_agent import ENVIRONMENT_ID, ActionResult, BaseAgent, read_checkpoint
from env import move_board

# Cells are numbered row-major from 0 to 15.
ROWS = [[4 * r + c for c in range(4)] for r in range(4)]
COLUMNS = [[4 * r + c for r in range(4)] for c in range(4)]
SQUARES = [[4 * r + c, 4 * r + c + 1, 4 * r + c + 4, 4 * r + c + 5]
           for r in range(3) for c in range(3)]
PATTERNS = {
    "17x4": ROWS + COLUMNS + SQUARES,
    # Symmetric shapes: edge and inner lines, corner and middle 2x3 rectangles (Szubert & Jaskowski, 2014).
    "2x4_2x6": [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 2, 4, 5, 6], [4, 5, 6, 8, 9, 10]],
    # Symmetric shapes: a line plus two cells of the next row, and the same rectangles (Wu et al., 2014).
    "4x6": [[0, 1, 2, 3, 4, 5], [4, 5, 6, 7, 8, 9], [0, 1, 2, 4, 5, 6], [4, 5, 6, 8, 9, 10]],
    # "8x6patt" of TDL2048 (github.com/moporgic/TDL2048).
    "8x6": [[0, 1, 2, 4, 5, 6], [4, 5, 6, 7, 8, 9], [0, 1, 2, 3, 4, 5], [2, 3, 4, 5, 6, 9],
            [0, 1, 2, 5, 9, 10], [3, 4, 5, 6, 7, 8], [1, 3, 4, 5, 6, 7], [0, 1, 4, 8, 9, 10]],
    # Twelve 6-tuples from greedy tuple selection, A-L in Fig. 3.4 of bence.io/2048-dissertation.pdf.
    # A-D are the 4x6 shapes up to symmetry.
    "12x6": [[1, 2, 3, 5, 6, 7], [1, 2, 5, 6, 9, 10], [0, 1, 2, 3, 6, 7], [4, 5, 6, 7, 10, 11],
             [0, 1, 2, 5, 6, 7], [0, 1, 2, 3, 7, 11], [3, 4, 5, 6, 7, 10], [0, 1, 5, 6, 7, 11],
             [0, 1, 2, 3, 4, 7], [1, 3, 4, 5, 6, 7], [1, 2, 3, 5, 7, 11], [0, 4, 5, 6, 7, 11]],
}
# Redundant encoding (Jaskowski, 2018): small tuples lying inside the 6-tuples (edge and inner 4-lines, corner
# and edge 2x2 squares, 3-lines). They add no expressiveness, but each sees its patterns far more often, so
# what is learned there generalizes faster. Every one fits inside a 6-tuple of both 8x6 and 12x6.
REDUNDANT = [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 4, 5], [1, 2, 5, 6], [0, 1, 2], [4, 5, 6]]
PATTERNS["8x6r"] = PATTERNS["8x6"] + REDUNDANT
PATTERNS["12x6r"] = PATTERNS["12x6"] + REDUNDANT
# The 8 rotations/reflections as cell maps: the transformed board is board.ravel()[t].
GRID = np.arange(16).reshape(4, 4)
SYMMETRIES = [m.ravel() for k in range(4) for m in (np.rot90(GRID, k), np.rot90(GRID, k).T)]
LINE_CODE = 16 ** np.arange(3, -1, -1)  # a line of 4 exponents as one base-16 number, first cell highest


@lru_cache(maxsize=None)
def slide_table():
    """Every line of 4 exponents slid toward its first cell, and the score of its merges, as in env.move_board."""
    moved = np.zeros((16 ** 4, 4), dtype=np.int64)
    gain = np.zeros(16 ** 4, dtype=np.int64)
    for code in range(16 ** 4):
        tiles = [e for e in (code >> 12, (code >> 8) & 15, (code >> 4) & 15, code & 15) if e]
        out, i = [], 0
        while i < len(tiles):
            if i + 1 < len(tiles) and tiles[i] == tiles[i + 1]:
                out.append(tiles[i] + 1)
                gain[code] += 2 ** (tiles[i] + 1)
                i += 2
            else:
                out.append(tiles[i])
                i += 1
        moved[code, :len(out)] = out
    return moved, gain


def afterstates(exponents):
    """Exponent boards (4, 16) after each move in env action order (up, left, right, down), and the score gains.

    Each move slides the lines of a transposed or mirrored view toward their first cell, then undoes the view.
    """
    e = exponents.reshape(4, 4)
    lines = np.stack([e.T, e, e[:, ::-1], e[::-1].T]) @ LINE_CODE  # (move, line)
    moved, gain = slide_table()
    m = moved[lines]
    boards = np.stack([m[0].T, m[1], m[2][:, ::-1], m[3].T[::-1]])
    return boards.reshape(4, 16), gain[lines].sum(axis=1)


def stage_index(exponents):
    """Numbers of 2048, 4096, 8192 and 16384 tiles, each capped at 3, as one base-4 number (Yeh et al., 2017)."""
    counts = (exponents[:, :, None] == np.arange(11, 15)).sum(axis=1)
    return np.minimum(counts, 3) @ 4 ** np.arange(4)


@lru_cache(maxsize=None)
def pair_table():
    """Mergeable pairs (equal non-empty neighbors) in every line of 4 exponents."""
    cells = (np.arange(16 ** 4)[:, None] >> np.array([12, 8, 4, 0])) & 15
    return ((cells[:, 1:] == cells[:, :-1]) & (cells[:, 1:] > 0)).sum(axis=1)


def mobility_index(exponents):
    """Empty cells and mergeable pairs (equal tiles side by side), each capped at 15, as empty * 16 + pairs."""
    e = exponents.reshape(-1, 4, 4)
    pairs = (pair_table()[e @ LINE_CODE] + pair_table()[e.transpose(0, 2, 1) @ LINE_CODE]).sum(axis=1)
    return np.minimum((e == 0).sum(axis=(1, 2)), 15) * 16 + np.minimum(pairs, 15)


# Global tables: (index function of exponent boards, table size). A board reads one weight of each, once,
# since rotations and reflections do not change these counts.
TABLES = {"stage": (stage_index, 4 ** 4), "mobility": (mobility_index, 16 * 16)}


class NTupleNetwork:
    """Sum of lookup-table weights, one table per shape. Exponents run from 0 (empty) to values-1.

    With symmetric=True each shape is read at its 8 rotations/reflections, all sharing the shape's table.
    Global tables (values of TABLES) add one weight per board each, after the shape tables.
    """
    def __init__(self, shapes, symmetric=False, values=16, dtype=np.float64, tables=()):
        self.values = values
        width = max(len(s) for s in shapes)
        sizes = [values ** len(s) for s in shapes] + [size for _, size in tables]
        starts = np.cumsum([0] + sizes[:-1])
        transforms = SYMMETRIES if symmetric else SYMMETRIES[:1]
        # Shorter shapes are padded at the front with cell 16, whose exponent is always 0.
        self.cells = np.array([[16] * (width - len(s)) + list(t[np.asarray(s)])
                               for t in transforms for s in shapes])
        self.offsets = np.array([starts[i] for _ in transforms for i in range(len(shapes))])
        self.place = values ** np.arange(width - 1, -1, -1)
        self.tables = [(starts[len(shapes) + i], index) for i, (index, _) in enumerate(tables)]
        self.features = len(self.cells) + len(self.tables)  # weights read per board
        self.lut = np.zeros(sum(sizes), dtype=dtype)

    def exponents(self, board):
        board = np.asarray(board).ravel()
        exponents = np.zeros(16, dtype=np.int64)
        filled = np.flatnonzero(board)
        exponents[filled] = np.log2(board[filled]).astype(np.int64)
        return exponents

    def indices(self, board):
        return self.indices_of(self.exponents(board)[None])[0]

    def indices_of(self, exponents):
        """Weight indices (boards, features) for a batch of boards given as exponents (boards, 16)."""
        padded = np.zeros((len(exponents), 17), dtype=np.int64)  # cell 16 is the padding cell
        padded[:, :16] = exponents
        if padded.max() >= self.values:
            raise ValueError(f"Tile exceeds the n-tuple range (2^{self.values - 1})")
        index = self.offsets + padded[:, self.cells] @ self.place
        if self.tables:
            index = np.column_stack([index] + [start + table(exponents) for start, table in self.tables])
        return index

    def value(self, board):
        return float(self.lut[self.indices(board)].sum())

    def update(self, board, step):
        # add.at also counts an entry twice when two symmetric placements read the same weight.
        np.add.at(self.lut, self.indices(board), step)


class NTupleAgent(BaseAgent):
    """17x4-tuple afterstate TD(0). Subclasses change the network shapes, the update rule or the initial value."""
    pattern, symmetric, dtype = "17x4", False, np.float64
    tables = ()  # names of global tables (TABLES) added to the network
    initial_value = 0.0  # value of every afterstate before training; > 0 is optimistic initialization

    def __init__(self, config):
        self.config = config.validate()
        self.network = NTupleNetwork(PATTERNS[self.pattern], self.symmetric, dtype=self.dtype,
                                     tables=[TABLES[name] for name in self.tables])
        if self.initial_value:
            # Spread evenly over the weights one board reads (Guei et al., 2021, eq. 12).
            self.network.lut[:] = self.initial_value / self.network.features
        self.env_steps = 0
        self.updates = 0
        self.pending = None
        self.previous = None  # weight indices of the afterstate waiting for the next reward to form its target
        self.chosen = None  # (state, action, afterstate weight indices) of the last act(), reused by learn()
        self.errors = []

    def act(self, state, action_mask, training=False):
        legal = np.flatnonzero(action_mask)
        if not len(legal):
            raise ValueError("act() requires at least one legal action; do not select actions in terminal states")
        # All moves at once from a table of line moves; same afterstates and scores as env.move_board.
        exponents = self.network.exponents(state)
        if exponents.max() >= self.network.values:
            raise ValueError(f"Tile exceeds the n-tuple range (2^{self.network.values - 1})")
        boards, gains = afterstates(exponents)
        index = self.network.indices_of(boards[legal])
        # Score gain + V(afterstate); argmax keeps the first of equal values, the lowest action id.
        values = [int(g) + float(w.sum()) for g, w in zip(gains[legal], self.network.lut[index])]
        best = int(np.argmax(values))
        self.chosen = (np.array(state), int(legal[best]), index[best])
        return ActionResult(int(legal[best]))

    def observe(self, transition):
        self.pending = transition
        self.env_steps += 1

    def afterstate_index(self, transition):
        """Weight indices of the transition's afterstate, taken from act() when it chose this move."""
        chosen, self.chosen = self.chosen, None
        if chosen is not None and chosen[1] == transition.action and np.array_equal(chosen[0], transition.state):
            return chosen[2]
        return self.network.indices(move_board(transition.state, transition.action)[0])

    def learn(self):
        t, self.pending = self.pending, None
        if t is None:
            return {}
        index = self.afterstate_index(t)
        # V(s'_prev) <- r + gamma * V(s'): the reward of this move closes the previous afterstate.
        if self.previous is not None:
            self.update_weights(self.previous, t.reward + self.config.gamma * float(self.network.lut[index].sum()))
        self.previous = index
        if t.terminated:
            self.update_weights(index, 0.0)
        if not (t.terminated or t.truncated):
            return {}
        # A truncated tail has no target yet, so its last afterstate is left unchanged.
        self.previous = None
        return self.episode_metrics()

    def episode_metrics(self):
        errors, self.errors = np.array(self.errors), []
        return {"loss": float(np.mean(errors ** 2)) if len(errors) else 0.0,
                "mean_abs_td": float(np.mean(np.abs(errors))) if len(errors) else 0.0,
                "updates": self.updates}

    def td_update(self, afterstate, target):
        self.update_weights(self.network.indices(afterstate), target)

    def update_weights(self, index, target):
        """Move V(afterstate), given by its weight indices, toward the target."""
        error = target - float(self.network.lut[index].sum())
        # add.at also counts an entry twice when two symmetric placements read the same weight.
        np.add.at(self.network.lut, index, self.config.learning_rate * error)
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
        self.network.lut = None  # free the empty table first; a large network would otherwise be held three times
        payload = read_checkpoint(path)
        # Use the loaded table in place. Early 17x4 checkpoints stored a (17, 65536) table; it flattens to the same layout.
        self.network.lut = payload["lut"].numpy().reshape(-1).astype(self.dtype, copy=False)
        self.env_steps = payload["env_steps"]
        self.updates = payload["updates"]
        return self


class NTuple2x4x6Agent(NTupleAgent):
    """Two straight 4-tuples and two 2x3 rectangles with symmetric sampling (Szubert & Jaskowski, 2014)."""
    pattern, symmetric, dtype = "2x4_2x6", True, np.float32


class NTuple4x6Agent(NTupleAgent):
    """Four 6-tuples with symmetric sampling (Wu et al., 2014)."""
    pattern, symmetric, dtype = "4x6", True, np.float32


class NTuple8x6Agent(NTupleAgent):
    """Eight 6-tuples with symmetric sampling (TDL2048 8x6patt)."""
    pattern, symmetric, dtype = "8x6", True, np.float32


class NTuple12x6Agent(NTupleAgent):
    """Twelve greedily selected 6-tuples with symmetric sampling (bence.io 2048 dissertation)."""
    pattern, symmetric, dtype = "12x6", True, np.float32


class NTupleTCAgent(NTupleAgent):
    """Temporal coherence learning (Beal & Smith, 1997; Jaskowski, 2018, Algorithm 2 with lambda = 0).

    Each weight steps by learning_rate * |E| / A, where E and A sum its TD errors and their absolute
    values. The rate starts at 1 and falls once the errors of a weight change sign.
    E and A are created on the first update, so evaluation needs no extra memory. Every save also
    writes them to tc_state.npz beside the checkpoint (latest save only, so it matches final.pt);
    training continued from that checkpoint reads them back.
    E and A use the value table's type unless coherence_dtype sets one. In long runs A of a frequently
    read weight passes 1e9, where float32 rounds each added error of a few hundred to a multiple of 64
    or more, or drops it; float64 keeps them exact at twice the memory.
    """
    coherence_dtype = None

    def __init__(self, config):
        super().__init__(config)
        self.coherence = None  # (E, A), same layout as the value table
        self.coherence_file = None  # saved E and A to read when training continues after load()
        self.loaded_steps = None  # env_steps of the loaded checkpoint, which the saved E and A must match

    def update_weights(self, index, target):
        if self.coherence is None:
            self.coherence = self.restore_coherence()
        net, total = self.coherence
        error = target - float(self.network.lut[index].sum())
        seen = total[index]
        rate = np.divide(np.abs(net[index]), seen, out=np.ones_like(seen), where=seen > 0)
        np.add.at(self.network.lut, index, self.config.learning_rate * rate * error)
        np.add.at(net, index, error)
        np.add.at(total, index, abs(error))
        self.errors.append(error)
        self.updates += 1

    def restore_coherence(self):
        dtype = self.coherence_dtype or self.network.lut.dtype
        if self.coherence_file is not None and self.coherence_file.exists():
            with np.load(self.coherence_file) as saved:
                if int(saved["env_steps"]) == self.loaded_steps:
                    return saved["net"].astype(dtype, copy=False), saved["total"].astype(dtype, copy=False)
            warnings.warn(f"{self.coherence_file} belongs to another checkpoint; coherence statistics restart")
        return np.zeros_like(self.network.lut, dtype=dtype), np.zeros_like(self.network.lut, dtype=dtype)

    def save(self, path):
        super().save(path)
        if self.coherence is not None:
            temporary = Path(path).with_name("tc_state.tmp")
            with temporary.open("wb") as f:
                np.savez(f, net=self.coherence[0], total=self.coherence[1], env_steps=self.env_steps)
            temporary.replace(Path(path).with_name("tc_state.npz"))

    def load(self, path):
        super().load(path)
        self.coherence, self.coherence_file = None, Path(path).with_name("tc_state.npz")
        self.loaded_steps = self.env_steps
        return self


class NTupleBackwardTCAgent(NTupleTCAgent):
    """Temporal coherence with backward updates (Matsuzaki, 2017, Algorithm 2).

    The weights stay fixed during an episode. When it ends, its afterstates are updated from the last
    to the first, so each target r + V(s'_next) uses the next value that was just updated and the end
    of the game reaches the first move in one pass. The update count per step is the same as forward TD.
    """
    def __init__(self, config):
        super().__init__(config)
        self.episode = []  # (afterstate weight indices, reward of the move that made it) since the episode began

    def learn(self):
        t, self.pending = self.pending, None
        if t is None:
            return {}
        self.episode.append((self.afterstate_index(t), t.reward))
        if not (t.terminated or t.truncated):
            return {}
        episode, self.episode = self.episode, []
        self.backward_update(episode, t.terminated)
        return self.episode_metrics()

    def backward_update(self, episode, terminated):
        """Update (afterstate weight indices, reward of the move that made it) pairs from the last to the first."""
        if terminated:
            self.update_weights(episode[-1][0], 0.0)
        # As in forward TD, a truncated tail has no target yet and its last afterstate is left unchanged.
        for (index, _), (following, reward) in zip(episode[-2::-1], episode[:0:-1]):
            self.update_weights(index, reward + self.config.gamma * float(self.network.lut[following].sum()))


class NTupleRestartMixin:
    """Restart (Matsuzaki, 2017; Algorithm 3 of his report KUTBTR2017-001), for backward TC agents.

    When a game ends naturally, play again from the board in the middle of the segment that just ended,
    and repeat from the middle of each new segment until at most restart_length (L) moves would follow
    the middle. Restarted segments see the late game again with new random tiles. The training loop
    asks next_start() for the board after every episode, so restarted moves count as training steps.

    Each segment is learned backward as soon as it ends, together with the afterstate just before its
    first board (s'_{m-1}, kept from the earlier segment). A game cut by the step budget is not restarted.
    """
    restart_length = 100  # L: restart only while more than L moves follow the middle
    # Restarts per game, only a guard against endless chains (Algorithm 3 has no limit). A restarted segment
    # often outlives the rest of the old one, so chains run long: 23 restarts at L = 20 in 300k steps.
    restart_cap = 1000

    def __init__(self, config):
        super().__init__(config)
        self.history = []  # (board before the move, afterstate weight indices, reward) of this game and its restarts
        self.segment_start = 0  # index in history where the current segment began
        self.depth = 0  # restarts so far in this game; 0 is the game from an empty board
        self.start_board = None

    def learn(self):
        t, self.pending = self.pending, None
        if t is None:
            return {}
        self.history.append((t.state, self.afterstate_index(t), t.reward))
        if not (t.terminated or t.truncated):
            return {}
        start, depth, end = self.segment_start, self.depth, len(self.history)
        self.backward_update([(index, reward) for _, index, reward in self.history[max(start - 1, 0):]],
                             t.terminated)
        middle = (start + end) // 2
        if t.terminated and end - middle > self.restart_length and depth < self.restart_cap:
            self.start_board = self.history[middle][0].copy()
            del self.history[middle:]
            self.segment_start, self.depth = middle, depth + 1
        else:
            self.history, self.segment_start, self.depth, self.start_board = [], 0, 0, None
        return {**self.episode_metrics(), "segment_depth": depth, "segment_start": start, "segment_moves": end - start}

    def next_start(self):
        """Board to continue from after the episode that just ended, or None for a new game."""
        board, self.start_board = self.start_board, None
        return board


class NTuple8x6TCAgent(NTupleTCAgent, NTuple8x6Agent):
    """8x6-tuple network trained with temporal coherence."""


class NTuple12x6TCAgent(NTupleTCAgent, NTuple12x6Agent):
    """12x6-tuple network trained with temporal coherence."""


class NTuple8x6BTCAgent(NTupleBackwardTCAgent, NTuple8x6Agent):
    """8x6-tuple network trained with backward temporal coherence."""


class NTuple12x6BTCAgent(NTupleBackwardTCAgent, NTuple12x6Agent):
    """12x6-tuple network trained with backward temporal coherence."""


class NTuple8x6RBTCAgent(NTuple8x6BTCAgent):
    """8x6 plus the redundant small tuples (112 features), backward temporal coherence."""
    pattern = "8x6r"


class NTuple12x6RBTCAgent(NTuple12x6BTCAgent):
    """12x6 plus the redundant small tuples (144 features), backward temporal coherence."""
    pattern = "12x6r"


class NTuple8x6RBTC64Agent(NTuple8x6RBTCAgent):
    """8x6r backward TC with float64 E and A (exact in long runs)."""
    coherence_dtype = np.float64


class NTuple8x6RStageBTCAgent(NTuple8x6RBTCAgent):
    """8x6r backward TC plus a stage table (big-tile counts, 113 features). The small tuples are shared by
    all stages; this weight can take the level difference between stages off them."""
    tables = ("stage",)


class NTuple8x6RMobilityBTCAgent(NTuple8x6RBTCAgent):
    """8x6r backward TC plus a table of empty cells x mergeable pairs (113 features)."""
    tables = ("mobility",)


class NTuple12x6RBTC64Agent(NTuple12x6RBTCAgent):
    """12x6r backward TC with float64 E and A (exact in long runs)."""
    coherence_dtype = np.float64


# Restart variants by L. L = 100 is the report's value; games there were over 4x longer than ours (about
# 1,800 moves at 2M), so smaller L restarts as close to the end as the report did.
class NTuple8x6RRestart100BTCAgent(NTupleRestartMixin, NTuple8x6RBTCAgent):
    """8x6r backward TC with restart, L = 100."""
    restart_length = 100


class NTuple8x6RRestart20BTCAgent(NTupleRestartMixin, NTuple8x6RBTCAgent):
    """8x6r backward TC with restart, L = 20."""
    restart_length = 20


class NTuple8x6RRestart5BTCAgent(NTupleRestartMixin, NTuple8x6RBTCAgent):
    """8x6r backward TC with restart, L = 5 (Matsuzaki 2021: a new game once a segment is 10 moves or less)."""
    restart_length = 5


class NTuple12x6RRestart100BTCAgent(NTupleRestartMixin, NTuple12x6RBTCAgent):
    """12x6r backward TC with restart, L = 100."""
    restart_length = 100


class NTuple12x6RRestart20BTCAgent(NTupleRestartMixin, NTuple12x6RBTCAgent):
    """12x6r backward TC with restart, L = 20."""
    restart_length = 20


# Optimistic initialization (Guei et al., 2021): every afterstate starts at V_init, so states the
# agent has not tried look better than tried ones and are explored without random moves. The paper
# sets V_init near the average score expected from the planned training; 80k is about where the
# 40M-step runs ended (57k-70k).
class NTuple8x6OTDAgent(NTuple8x6Agent):
    """8x6 TD(0) with optimistic initialization (OTD)."""
    initial_value = 80_000


class NTuple12x6OTDAgent(NTuple12x6Agent):
    """12x6 TD(0) with optimistic initialization (OTD)."""
    initial_value = 80_000


class NTuple8x6OTCAgent(NTuple8x6TCAgent):
    """8x6 TC with optimistic initialization (OTC)."""
    initial_value = 80_000


class NTuple12x6OTCAgent(NTuple12x6TCAgent):
    """12x6 TC with optimistic initialization (OTC)."""
    initial_value = 80_000
