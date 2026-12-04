"""N-tuple network: the value of a board is a sum of lookup-table weights indexed by the tile exponents on
fixed groups of cells (Szubert & Jaskowski, 2014), plus optional global tables.
"""
from functools import lru_cache
import numpy as np
from boardops import SYMMETRIES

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
LINE_CODE = 16 ** np.arange(3, -1, -1)  # a line of 4 exponents as one base-16 number (pair table)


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
    actions > 1 keeps one full set of tables per action (Q-values); indices_of() then reads action 0 and
    callers add action * stride.
    Tiles above the range (2^16 = 65536 and up, with values=16) read the weights of the largest tile the tables
    hold (2^15), so a strong agent keeps playing instead of failing; boards without such tiles are unaffected.
    """
    def __init__(self, shapes, symmetric=False, values=16, dtype=np.float32, tables=(), actions=1):
        self.values = values
        width = max(len(s) for s in shapes)
        sizes = [values ** len(s) for s in shapes] + [size for _, size in tables]
        starts = np.cumsum([0] + sizes[:-1])
        transforms = SYMMETRIES if symmetric else SYMMETRIES[:1]
        # Shorter shapes are padded at the front with cell 16, whose exponent is always 0.
        self.cells = np.array([[16] * (width - len(s)) + list(t[np.asarray(s)])
                               for t in transforms for s in shapes])
        self.offsets = np.array([starts[i] for _ in transforms for i in range(len(shapes))])
        self.feature_transforms = np.array([k for k in range(len(transforms)) for _ in shapes])  # index in SYMMETRIES
        self.place = values ** np.arange(width - 1, -1, -1)
        self.tables = [(starts[len(shapes) + i], index) for i, (index, _) in enumerate(tables)]
        self.features = len(self.cells) + len(self.tables)  # weights read per board
        self.stride = sum(sizes)  # size of one set of tables
        self.lut = np.zeros(self.stride * actions, dtype=dtype)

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
        if padded.max() >= self.values:  # a 65536 tile or larger: read it as the largest tile in range
            np.minimum(padded, self.values - 1, out=padded)
            exponents = padded[:, :16]
        index = self.offsets + padded[:, self.cells] @ self.place
        if self.tables:
            index = np.column_stack([index] + [start + table(exponents) for start, table in self.tables])
        return index

    def value(self, board):
        return float(self.lut[self.indices(board)].sum())

    def update(self, board, step):
        # add.at also counts an entry twice when two symmetric placements read the same weight.
        np.add.at(self.lut, self.indices(board), step)
