"""Run: python -m unittest discover -s tests -v"""
import contextlib
import csv
import io
import json
import tempfile
from pathlib import Path
import unittest
from unittest import mock
import numpy as np

import train
from agents.base_agent import Transition
from agents.ntuple_agent import (PATTERNS, REDUNDANT, SYMMETRIES, TABLES, NTupleAgent, NTupleBackwardTCAgent,
                                 NTupleNetwork, NTupleRestartMixin, NTupleTCAgent)
from boardops import afterstates
from agents.registry import create_agent, load_agent
from env import legal_action_mask, move_board
from settings import Config
from tools import bench


def config():
    return Config(algorithm="nt17x4_td0", network="ntuple", learning_rate=0.0025, gamma=1.0)


def transition(state, action, terminated=False, truncated=False):
    # The agent learns from (state, action, reward); the spawned next board does not matter here.
    after, reward, _ = move_board(state, action)
    return Transition(state.copy(), action, float(reward), after, terminated, truncated,
                      legal_action_mask(state), legal_action_mask(after))


def random_agent(seed=0):
    agent = create_agent(config())
    agent.network.lut[:] = np.random.default_rng(seed).normal(size=agent.network.lut.shape)
    return agent


class NTupleTests(unittest.TestCase):
    def test_patterns_and_linear_update(self):
        patterns = np.array(PATTERNS["17x4"])
        self.assertEqual(patterns.shape, (17, 4))
        np.testing.assert_array_equal(np.bincount(patterns.ravel()),
                                      [3, 4, 4, 3, 4, 6, 6, 4, 4, 6, 6, 4, 3, 4, 4, 3])
        network = NTupleNetwork(patterns)
        board = np.array([[2, 4, 0, 0], [0, 8, 0, 0], [0, 0, 0, 0], [0, 0, 0, 32768]])
        self.assertEqual(network.indices(board)[0], 1 * 16**3 + 2 * 16**2)  # first row: (2, 4, 0, 0)
        network.update(board, 0.5)
        self.assertAlmostEqual(network.value(board), 17 * 0.5)
        with self.assertRaises(ValueError):
            network.indices(np.where(board == 32768, 65536, board))

    def test_symmetric_networks(self):
        rng = np.random.default_rng(2)
        board = rng.choice([0, 2, 4, 8, 16, 32], size=(4, 4))
        mirrored = np.zeros((4, 4), dtype=np.int64)
        mirrored[0, 0] = mirrored[0, 3] = 2  # equal to its own left-right reflection
        for shapes in (PATTERNS["2x4_2x6"], PATTERNS["4x6"], PATTERNS["8x6"], PATTERNS["12x6"],
                       PATTERNS["8x6r"], PATTERNS["12x6r"]):
            network = NTupleNetwork(shapes, symmetric=True, values=8)  # small tables for the test
            network.lut[:] = rng.normal(size=network.lut.shape)
            # Every rotation/reflection of a board has the same value.
            values = [network.value(np.rot90(b, k)) for k in range(4) for b in (board, board.T)]
            np.testing.assert_allclose(values, values[0])
            # On a mirrored board two placements read the same weight; the update must count both.
            _, counts = np.unique(network.indices(mirrored), return_counts=True)
            self.assertGreater(counts.max(), 1)
            before = network.value(mirrored)
            network.update(mirrored, 0.5)
            self.assertAlmostEqual(network.value(mirrored) - before, 0.5 * (counts ** 2).sum())
        # Each redundant small tuple lies inside some 6-tuple placement of both networks.
        for big in (PATTERNS["8x6"], PATTERNS["12x6"]):
            for small in REDUNDANT:
                self.assertTrue(any(set(t[small]) <= set(s) for t in SYMMETRIES for s in big))

    def test_global_tables(self):
        network = NTupleNetwork([[0, 1, 2, 3]], tables=[TABLES["stage"], TABLES["mobility"]])
        board = np.array([[2048, 2048, 4, 0], [16384, 4096, 4, 2], [0, 0, 8, 2], [0, 2, 0, 0]])
        # Two 2048s, one 4096, one 16384: 2 + 4 * 1 + 64 * 1. Six empty cells and three pairs (2048-2048, 4-4, 2-2).
        stage, mobility = 2 + 4 + 64, 6 * 16 + 3
        np.testing.assert_array_equal(network.indices(board), [11 * 16**3 + 11 * 16**2 + 2 * 16, 16**4 + stage,
                                                               16**4 + 256 + mobility])
        for t in SYMMETRIES:  # one weight per board, the same at every rotation/reflection
            np.testing.assert_array_equal(network.indices(board.ravel()[t])[1:],
                                          [16**4 + stage, 16**4 + 256 + mobility])
        # Counts are capped: sixteen 2048s give 3 in the stage index, and 24 pairs give 15.
        np.testing.assert_array_equal(network.indices(np.full((4, 4), 2048))[1:], [16**4 + 3, 16**4 + 256 + 15])

        # The tables learn like any other weight: fresh TC rates move each of the 17 + 2 weights by alpha * error.
        class Tables(NTupleTCAgent):
            tables = ("stage", "mobility")

        agent = Tables(config())
        self.assertEqual(agent.network.features, 19)
        before = agent.network.value(board)
        agent.td_update(board, before + 10.0)
        self.assertAlmostEqual(agent.network.value(board) - before, 19 * agent.config.learning_rate * 10.0)

    def test_td_targets_terminal_and_truncation(self):
        s1 = np.zeros((4, 4), dtype=np.int64)
        s1[0, :2] = 2
        s2 = s1.copy()
        s2[1, 0] = 4
        a1, a2 = 1, 3
        after1 = move_board(s1, a1)[0]
        after2, r2, _ = move_board(s2, a2)

        # The reward of the next move closes the previous afterstate: each of the 17 weights
        # moves by alpha * (r2 + V(after2) - V(after1)).
        agent = random_agent()
        alpha = agent.config.learning_rate
        agent.observe(transition(s1, a1))
        self.assertEqual(agent.learn(), {})
        v1, v2 = agent.network.value(after1), agent.network.value(after2)
        agent.observe(transition(s2, a2))
        self.assertEqual(agent.learn(), {})
        self.assertAlmostEqual(agent.network.value(after1), v1 + 17 * alpha * (r2 + v2 - v1))

        # Natural termination pulls the last afterstate toward zero and ends the episode.
        agent = random_agent()
        v1 = agent.network.value(after1)
        agent.observe(transition(s1, a1, terminated=True))
        metrics = agent.learn()
        self.assertAlmostEqual(agent.network.value(after1), v1 * (1 - 17 * alpha))
        self.assertEqual(metrics["updates"], 1)
        self.assertIsNone(agent.previous)

        # Truncation ends the episode without treating the last afterstate as terminal.
        before = agent.network.lut.copy()
        agent.observe(transition(s1, a1, truncated=True))
        self.assertIn("loss", agent.learn())
        np.testing.assert_array_equal(agent.network.lut, before)
        self.assertIsNone(agent.previous)

    def test_temporal_coherence_rates(self):
        # The 17x4 network has no repeated weights on this board, so each update moves V by 17 * step.
        agent = NTupleTCAgent(config())
        board = np.zeros((4, 4), dtype=np.int64)
        board[0, :2] = 2
        alpha = agent.config.learning_rate
        changes = []
        for error in (10.0, -10.0, 10.0):  # the first two errors cancel: E = 0, A = 20
            before = agent.network.value(board)
            agent.td_update(board, before + error)
            changes.append(agent.network.value(board) - before)
        # Untouched weights learn at the full rate, like TD(0); opposite errors then stop them.
        np.testing.assert_allclose(changes, [17 * alpha * 10, -17 * alpha * 10, 0.0], atol=1e-9)

        # The statistics survive a checkpoint: after E = 10, A = 30 the next rate is 1/3, not a fresh 1.
        with tempfile.TemporaryDirectory() as d:
            agent.save(Path(d) / "final.pt")
            restored = NTupleTCAgent(config()).load(Path(d) / "final.pt")
            self.assertIsNone(restored.coherence)  # read only when training continues
            restored.env_steps += 2  # resumed training observes steps before its first update
            before = restored.network.value(board)
            restored.td_update(board, before + 10.0)
            self.assertAlmostEqual(restored.network.value(board) - before, 17 * alpha * 10 / 3)

        # float64 statistics beside a float32 value table: A of a frequent weight past 1e10 still counts
        # an error of 300 (float32 statistics would drop it).
        class Float32TC(NTupleTCAgent):
            dtype, coherence_dtype = np.float32, np.float64

        agent = Float32TC(config())
        agent.td_update(board, 0.0)
        agent.coherence[1][:] = 1e10
        agent.td_update(board, agent.network.value(board) + 300.0)
        np.testing.assert_allclose(agent.coherence[1][agent.network.indices(board)] - 1e10, 300.0, atol=1e-3)

    def test_backward_updates(self):
        # Rows (2, 2), (4, 4), (8, 8) merged left: rewards 4, 8, 16.
        boards = []
        for tile in (2, 4, 8):
            board = np.zeros((4, 4), dtype=np.int64)
            board[0, :2] = tile
            boards.append(board)
        afters = [move_board(b, 1)[0] for b in boards]
        rewards = [move_board(b, 1)[1] for b in boards]
        # alpha * 17 features = 1 and fresh TC rates of 1: each update sets V(afterstate) to its target.
        agent = NTupleBackwardTCAgent(Config(algorithm="nt17x4_td0", network="ntuple", learning_rate=1 / 17, gamma=1.0))
        for board in boards[:2]:
            agent.observe(transition(board, 1))
            self.assertEqual(agent.learn(), {})
        self.assertEqual(agent.updates, 0)  # weights stay fixed during the episode
        agent.observe(transition(boards[2], 1, terminated=True))
        self.assertEqual(agent.learn()["updates"], 3)
        # The last reward reaches the first afterstate in one pass (forward TD(0) would give only 8).
        self.assertAlmostEqual(agent.network.value(afters[0]), rewards[1] + rewards[2])

        # Truncation: the last afterstate has no target, so a two-move tail makes one update.
        agent.observe(transition(boards[0], 1))
        agent.learn()
        agent.observe(transition(boards[1], 1, truncated=True))
        self.assertEqual(agent.learn()["updates"], 4)
        self.assertEqual(agent.episode, [])

    def test_restart_segments(self):
        class Restart(NTupleRestartMixin, NTupleBackwardTCAgent):
            restart_length = 2

        agent = Restart(config())
        rng = np.random.default_rng(5)

        def boards(n):
            return [rng.choice([0, 2, 4, 8, 16], size=(4, 4)) for _ in range(n)]

        def play(game, end="terminated"):
            for k, board in enumerate(game):
                last = k == len(game) - 1
                agent.observe(transition(board, 1, terminated=last and end == "terminated",
                                         truncated=last and end == "truncated"))
                metrics = agent.learn()
            m = metrics
            return m["segment_depth"], m["segment_start"], m["segment_moves"], m["updates"]

        game = boards(10)
        self.assertEqual(play(game), (0, 0, 10, 10))
        # Moves 0..9 end: restart from the board of move 5, handed out once.
        np.testing.assert_array_equal(agent.next_start(), game[5])
        self.assertIsNone(agent.next_start())
        # The restarted segment of 4 moves is learned together with the afterstate of move 4: 4 + 1 updates.
        self.assertEqual(play([game[5]] + boards(3)), (1, 5, 4, 15))
        # Its middle (5 + 9) // 2 = 7 leaves 2 <= L moves after it, so the next game starts from an empty board.
        self.assertIsNone(agent.next_start())
        self.assertEqual(agent.history, [])

        # restart_cap stops a chain even when the segment is long.
        agent.restart_cap = 1
        play(game)
        self.assertEqual(play([agent.next_start()] + boards(9))[:3], (1, 5, 10))
        self.assertIsNone(agent.next_start())
        # A game cut by the step budget is learned without a terminal update and never restarted.
        updates = agent.updates
        self.assertEqual(play(game, end="truncated")[:3], (0, 0, 10))
        self.assertEqual(agent.updates - updates, 9)
        self.assertIsNone(agent.next_start())
        self.assertEqual(agent.history, [])

    def test_train_loop_restart_hook(self):
        class SmallRestart(NTupleRestartMixin, NTupleBackwardTCAgent):  # 17x4 network: fast to build
            restart_length = 5

        def run(directory):
            cfg = Config(algorithm="nt17x4_td0", network="ntuple", learning_rate=0.0025, gamma=1.0,
                         total_steps=3000, checkpoint_every=3000, output_dir=str(Path(directory) / "run")).validate()
            agent = SmallRestart(cfg)
            handed, continued = [], []
            next_start, act = agent.next_start, agent.act

            def record_start():
                handed.append(next_start())
                return handed[-1]

            def record_act(state, mask, training=False):
                if len(continued) < len(handed):  # first move after the training loop asked for a board
                    continued.append(state.copy())
                return act(state, mask, training)

            agent.next_start, agent.act = record_start, record_act
            with mock.patch("train.create_agent", lambda _config: agent), contextlib.redirect_stdout(io.StringIO()):
                train.train(cfg)
            out = Path(cfg.output_dir)
            with (out / "train_episodes.csv").open(encoding="utf-8-sig") as f:
                episodes = list(csv.DictReader(f))
            with (out / "train_updates.csv").open(encoding="utf-8-sig") as f:
                depth = {int(r["env_steps"]): json.loads(r["metrics_json"])["segment_depth"] for r in csv.DictReader(f)}
            return agent, handed, continued, episodes, depth, bench.restarted_segments(out)

        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            agent, handed, continued, episodes, depth, restarted = run(d1)
            again = run(d2)
        # A handed-out board is where the next episode continues, with no new tile; None starts a fresh game.
        for board, state in zip(handed, continued):
            if board is not None:
                np.testing.assert_array_equal(state, board)
            else:
                self.assertEqual(np.count_nonzero(state), 2)
        self.assertGreater(sum(b is not None for b in handed), 0)
        # Restarted moves are ordinary training steps: segment lengths add up to the budget.
        self.assertEqual(sum(int(e["steps"]) for e in episodes), 3000)
        self.assertEqual(restarted, {step for step, d in depth.items() if d > 0})
        self.assertEqual({int(e["env_steps"]) for e in episodes}, set(depth))
        # Same seed, same run.
        self.assertEqual(episodes, again[3])
        np.testing.assert_array_equal(agent.network.lut, again[0].network.lut)

    def test_optimistic_initialization(self):
        class Optimistic(NTupleAgent):
            initial_value = 1000.0

        agent = Optimistic(config())
        rng = np.random.default_rng(3)
        for board in [np.zeros((4, 4), dtype=np.int64)] + [rng.choice([0, 2, 4, 8], size=(4, 4)) for _ in range(3)]:
            self.assertAlmostEqual(agent.network.value(board), 1000.0)  # every afterstate starts at V_init
        # Loading a checkpoint keeps the trained weights instead of re-initializing them.
        agent.network.update(board, -1.0)
        with tempfile.TemporaryDirectory() as d:
            agent.save(Path(d) / "final.pt")
            loaded = Optimistic(config()).load(Path(d) / "final.pt")
        self.assertAlmostEqual(loaded.network.value(board), 1000.0 - 17)

    def test_table_moves_match_env(self):
        network = NTupleNetwork(PATTERNS["17x4"])
        rng = np.random.default_rng(4)
        for k in range(300):
            top = 4 if k % 2 else 16  # every other board holds only 2, 4 and 8: equal neighbors and chained merges
            board = np.where(rng.random((4, 4)) < 0.3, 0, 2 ** rng.integers(1, top, size=(4, 4)))
            boards, gains = afterstates(network.exponents(board))
            for action in range(4):
                after, score, _ = move_board(board, action)
                np.testing.assert_array_equal(boards[action], network.exponents(after))
                self.assertEqual(gains[action], score)

    def test_act_is_legal_and_checkpoint_roundtrip(self):
        agent = random_agent()
        rng = np.random.default_rng(1)
        boards = [rng.choice([0, 2, 4, 8, 16], size=(4, 4)) for _ in range(20)]
        boards = [b for b in boards if legal_action_mask(b).any()]
        for board in boards:  # act() picks the first legal move with the highest score gain + V(afterstate)
            q = [(r + agent.network.value(after), -a) for a in np.flatnonzero(legal_action_mask(board))
                 for after, r, _ in [move_board(board, a)]]
            self.assertEqual(agent.act(board, legal_action_mask(board)).action, -max(q)[1])
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "model.pt"
            agent.env_steps = 123
            agent.save(path)
            loaded = load_agent(path)
        self.assertIsInstance(loaded, NTupleAgent)
        self.assertEqual(loaded.env_steps, 123)
        for board in boards:
            mask = legal_action_mask(board)
            action = agent.act(board, mask).action
            self.assertTrue(mask[action])
            self.assertEqual(loaded.act(board, mask).action, action)
            self.assertEqual(loaded.network.value(board), agent.network.value(board))


if __name__ == "__main__":
    unittest.main()
