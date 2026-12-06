"""Run: python -m unittest discover -s tests -v"""
import unittest
import numpy as np

from boardops import SYMMETRIES, afterstates, batch_moves, to_exponents, to_values
from env import legal_action_mask, move_board


def random_boards(n, seed=0):
    """Random boards; every other one holds only 2, 4 and 8, so equal neighbors and chained merges are common."""
    rng = np.random.default_rng(seed)
    tops = np.where(np.arange(n) % 2, 4, 16)[:, None, None]
    exps = rng.integers(1, tops, size=(n, 4, 4))
    exps[rng.random((n, 4, 4)) < 0.3] = 0
    return to_values(exps)


class BoardOpsTests(unittest.TestCase):
    def test_batched_moves_match_environment(self):
        boards = random_boards(400)
        afters, gains, merges, moved = batch_moves(to_exponents(boards))
        for i, board in enumerate(boards):
            for action in range(4):
                expected, score, count = move_board(board, action)
                np.testing.assert_array_equal(to_values(afters[i, action]), expected)
                self.assertEqual(gains[i, action], score)
                self.assertEqual(merges[i, action], count)
            np.testing.assert_array_equal(moved[i], legal_action_mask(board))

    def test_single_board_moves_match_environment(self):
        for board in random_boards(300, seed=4):
            boards, gains = afterstates(to_exponents(board).reshape(16))
            for action in range(4):
                expected, score, _ = move_board(board, action)
                np.testing.assert_array_equal(to_values(boards[action]).reshape(4, 4), expected)
                self.assertEqual(gains[action], score)

    def test_large_tiles(self):
        board = np.array([[65536, 65536, 0, 0], [32768, 32768, 0, 0], [0] * 4, [0] * 4])
        boards, gains = afterstates(to_exponents(board).reshape(16))
        np.testing.assert_array_equal(to_values(boards[1]).reshape(4, 4)[:2, 0], [131072, 65536])
        self.assertEqual(gains[1], 131072 + 65536)

    def test_symmetries_are_the_eight_board_transforms(self):
        board = np.arange(16).reshape(4, 4)
        expected = {tuple(np.rot90(b, k).reshape(-1)) for b in (board, board.T) for k in range(4)}
        self.assertEqual({tuple(board.reshape(-1)[p]) for p in SYMMETRIES}, expected)


if __name__ == "__main__":
    unittest.main()
