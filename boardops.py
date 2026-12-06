"""Board operations shared by the agents: tile exponents, moves from a table of line moves, and symmetries.

Boards are handled as tile exponents (0 = empty, 1 = 2, ..., 17 = 131072, the largest tile a 4x4 board can hold).
Every move gives the same afterstate, score gain and merge count as env.move_board; tests/test_boardops.py checks it.
Action ids match env.py: 0 up, 1 left, 2 right, 3 down.
"""
from functools import lru_cache
import numpy as np

BASE = 18  # exponents 0..17
LINE_CODE = BASE ** np.arange(3, -1, -1)  # a line of 4 exponents as one base-18 number, first cell highest

# The 8 rotations/reflections as cell maps: the transformed board is board.ravel()[t].
_GRID = np.arange(16).reshape(4, 4)
SYMMETRIES = np.stack([m.ravel() for k in range(4) for m in (np.rot90(_GRID, k), np.rot90(_GRID, k).T)])


def _slide_left(line):
    """One line of exponents slid toward its first cell; each tile merges at most once, as in env.move_board."""
    tiles = [e for e in line if e]
    out, gain, merges, i = [], 0, 0, 0
    while i < len(tiles):
        if i + 1 < len(tiles) and tiles[i] == tiles[i + 1]:
            out.append(tiles[i] + 1)
            gain += 1 << (tiles[i] + 1)
            merges += 1
            i += 2
        else:
            out.append(tiles[i])
            i += 1
    return out + [0] * (4 - len(out)), gain, merges


@lru_cache(maxsize=None)
def line_table():
    """Every line of 4 exponents (by its base-18 code) slid left: (result line, score gain, merge count)."""
    n = BASE ** 4
    lines = np.zeros((n, 4), dtype=np.uint8)
    gains = np.zeros(n, dtype=np.int64)
    merges = np.zeros(n, dtype=np.int64)
    codes = (np.arange(n)[:, None] // LINE_CODE) % BASE
    for code, line in enumerate(codes.tolist()):
        result, gains[code], merges[code] = _slide_left(line)
        lines[code] = [min(e, BASE - 1) for e in result]  # two 2^17 tiles never coexist, so 18 never occurs
    return lines, gains, merges


def to_exponents(boards):
    """Tile values (..., 4, 4) or (..., 16) -> uint8 exponents of the same shape, 0 for empty cells."""
    boards = np.asarray(boards, dtype=np.int64)
    exps = np.zeros(boards.shape, dtype=np.uint8)
    filled = boards > 0
    exps[filled] = np.log2(boards[filled]).astype(np.uint8)
    if exps.size and exps.max() >= BASE:
        raise ValueError(f"Tiles above 2^{BASE - 1} are not supported")
    return exps


def to_values(exps):
    exps = np.asarray(exps, dtype=np.int64)
    return np.where(exps > 0, np.left_shift(1, exps), 0).astype(np.int64)


@lru_cache(maxsize=None)
def _line_table_int64():
    """line_table() lines as int64 for the single-board path (saves a cast on every call)."""
    lines, gains, _ = line_table()
    return lines.astype(np.int64), gains


def afterstates(exps):
    """One board of exponents (16,) -> afterstates of the four moves (4, 16) as int64 and their score gains (4,).

    Each move slides the lines of a transposed or mirrored view toward their first cell, then undoes the view.
    """
    e = np.asarray(exps, dtype=np.int64).reshape(4, 4)
    lines = np.stack([e.T, e, e[:, ::-1], e[::-1].T]) @ LINE_CODE  # (move, line)
    table, gains = _line_table_int64()
    m = table[lines]
    boards = np.stack([m[0].T, m[1], m[2][:, ::-1], m[3].T[::-1]])
    return boards.reshape(4, 16), gains[lines].sum(axis=1)


def batch_moves(exps):
    """All four moves for many boards. exps (N, 4, 4) uint8 -> afterstates (N, 4, 4, 4) indexed [board, action],
    score gains (N, 4), merge counts (N, 4) and moved/legal flags (N, 4)."""
    table, gains, merges = line_table()
    exps = np.asarray(exps, dtype=np.uint8)

    def slide(lines):  # (N, 4, 4): every line toward index 0
        code = lines.astype(np.int64) @ LINE_CODE
        return table[code], gains[code].sum(axis=1), merges[code].sum(axis=1)

    columns = exps.transpose(0, 2, 1)
    up, g_up, m_up = slide(columns)
    left, g_left, m_left = slide(exps)
    right, g_right, m_right = slide(exps[:, :, ::-1])
    down, g_down, m_down = slide(columns[:, :, ::-1])
    afters = np.stack([up.transpose(0, 2, 1), left, right[:, :, ::-1], down[:, :, ::-1].transpose(0, 2, 1)], axis=1)
    moved = (afters != exps[:, None]).reshape(len(exps), 4, -1).any(axis=2)
    return (np.ascontiguousarray(afters), np.stack([g_up, g_left, g_right, g_down], axis=1),
            np.stack([m_up, m_left, m_right, m_down], axis=1), moved)


@lru_cache(maxsize=None)
def action_maps():
    """(8, 4): ACTION_MAP[t][a] is the move on the transformed board that matches move a on the original board,
    so that the afterstate of (board.ravel()[t], ACTION_MAP[t][a]) is the afterstate of (board, a) transformed by t.
    Rotations cycle the moves and reflections swap them; symmetric Q-values need this (agents/ntuple)."""
    rng = np.random.default_rng(0)
    probes = rng.integers(0, 6, size=(32, 16))  # random exponent boards; together they tell every move apart
    maps = np.zeros((len(SYMMETRIES), 4), dtype=np.int64)
    for k, t in enumerate(SYMMETRIES):
        for a in range(4):
            matches = [b for b in range(4)
                       if all(np.array_equal(afterstates(p[t])[0][b], afterstates(p)[0][a][t]) for p in probes)]
            if len(matches) != 1:
                raise RuntimeError(f"no unique move for transform {k}, action {a}: {matches}")
            maps[k, a] = matches[0]
    return maps
