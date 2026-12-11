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
from agents.ntuple import NTupleAgent
from agents.ntuple.network import PATTERNS, REDUNDANT, TABLES, NTupleNetwork
from agents.registry import create_agent, load_agent
from boardops import SYMMETRIES, action_maps
from env import Game2048, legal_action_mask, move_board
from evaluate import evaluate_agent
from settings import Config, load_config
from tools import exp


def nt(**overrides):
    """17x4 TD(0) with Szubert's per-weight step 0.0025 (0.0425 / 17 weights per board)."""
    return Config(**{"algorithm": "ntuple", "ntuple_pattern": "17x4", "learning_rate": 0.0425, "gamma": 1.0,
                     **overrides}).validate()


def transition(state, action, terminated=False, truncated=False):
    # The agent learns from (state, action, reward); the spawned next board does not matter here.
    after, reward, _ = move_board(state, action)
    return Transition(state.copy(), action, float(reward), after, terminated, truncated,
                      legal_action_mask(state), legal_action_mask(after))


def random_agent(seed=0, **overrides):
    agent = create_agent(nt(**overrides))
    agent.network.lut[:] = np.random.default_rng(seed).normal(size=agent.network.lut.shape)
    return agent


def two_tile_board(tile):
    board = np.zeros((4, 4), dtype=np.int64)
    board[0, :2] = tile
    return board


class NetworkTests(unittest.TestCase):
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
        # A 65536 tile is read as the largest tile in range (32768) instead of failing.
        np.testing.assert_array_equal(network.indices(np.where(board == 32768, 65536, board)), network.indices(board))

    def test_symmetric_networks(self):
        rng = np.random.default_rng(2)
        board = rng.choice([0, 2, 4, 8, 16, 32], size=(4, 4))
        mirrored = np.zeros((4, 4), dtype=np.int64)
        mirrored[0, 0] = mirrored[0, 3] = 2  # equal to its own left-right reflection
        for shapes in (PATTERNS["2x4_2x6"], PATTERNS["4x6"], PATTERNS["8x6"], PATTERNS["12x6"],
                       PATTERNS["8x6"] + REDUNDANT, PATTERNS["12x6"] + REDUNDANT):
            network = NTupleNetwork(shapes, symmetric=True, values=8, dtype=np.float64)  # small tables for the test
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

        # The tables learn like any other weight: fresh TC rates move each of the 17 + 2 weights by the step.
        agent = create_agent(nt(ntuple_tables=["stage", "mobility"], ntuple_learner="tc"))
        self.assertEqual(agent.network.features, 19)
        before = agent.network.value(board)
        agent.update_weights(agent.network.indices(board), before + 10.0)
        self.assertAlmostEqual(agent.network.value(board) - before, 0.0425 * 10.0, places=5)


class ConfigTests(unittest.TestCase):
    def test_validation(self):
        broken = [dict(ntuple_pattern=""), dict(ntuple_pattern="3x3"), dict(ntuple_learner="sarsa"),
                  dict(ntuple_value="v"), dict(ntuple_tables=["stage", "stage"]), dict(ntuple_restart=-1),
                  dict(ntuple_tc_float64=True), dict(ntuple_learner="tc", ntuple_replay=True),
                  dict(ntuple_value="q", ntuple_learner="tc"), dict(ntuple_redundant=True),
                  dict(ntuple_learner="btd", ntuple_tc_float64=True), dict(ntuple_learner="btd", ntuple_replay=True),
                  # settings the n-tuple agent does not use must keep their defaults
                  dict(network="ntuple"), dict(epsilon_start=0.0), dict(batch_size=32), dict(reward_scale=0.01)]
        nt(ntuple_explore=True, epsilon_start=0.1, epsilon_end=0.0)  # exploration uses the epsilon schedule
        for overrides in broken:
            with self.subTest(**{k: str(v) for k, v in overrides.items()}), self.assertRaises(ValueError):
                nt(**overrides)
        nt(ntuple_replay=True, batch_size=32)  # replay uses batch_size
        with self.assertRaises(ValueError):  # other algorithms do not use the n-tuple settings
            Config(algorithm="dqn", ntuple_pattern="17x4").validate()
        with self.assertRaises(ValueError):
            Config(algorithm="dqn", n_step=3).validate()

    def test_every_config_loads_and_names_one_arm(self):
        seen = {}
        for path in sorted(Path("configs").glob("*.json")):
            config = load_config(path).to_dict()
            self.assertEqual(config["output_dir"], f"outputs/{path.stem}")
            key = json.dumps({k: v for k, v in config.items() if k != "output_dir"}, sort_keys=True)
            self.assertNotIn(key, seen, f"{path.stem} has the same settings as {seen.get(key)}")
            seen[key] = path.stem


def wall_transition(state, next_state, terminated=False):
    """A transition between two given boards (the collector reads only the boards and the end flags)."""
    state, next_state = np.array(state).reshape(4, 4), np.array(next_state).reshape(4, 4)
    return Transition(state, 0, 0.0, next_state, terminated, False, legal_action_mask(state),
                      legal_action_mask(next_state))


class CollectTests(unittest.TestCase):
    # Board sum 24,572 (16384 + 8188): a chain down to 8, two 2s and three empty cells.
    CHAIN = [16384, 4096, 2048, 1024, 512, 256, 128, 64, 32, 16, 8, 2, 2, 0, 0, 0]

    def test_wall_boards(self):
        from agents.ntuple.collect import BoardCollector, exponents
        collector = BoardCollector(uses_history=False)
        crossing = self.CHAIN[:13] + [4, 0, 0]  # a 4 lands: 24,576 = 16384 + 8192
        collector.observe(wall_transition(self.CHAIN, crossing), 7, None)
        collector.observe(wall_transition(crossing, crossing[:14] + [2, 0]), 8, None)  # already past the level
        self.assertEqual(collector.seen["sum24576"], 1)
        np.testing.assert_array_equal(collector.boards["sum24576"][0], exponents(crossing))
        self.assertEqual(collector.steps["sum24576"][0], 7)
        first = [8192, 8192, 2] + [0] * 13
        collector.observe(wall_transition(first, [16384, 2, 2] + [0] * 13), 9, None)
        self.assertEqual(collector.seen["tile16384"], 1)
        end = [16384, 8192, 4096, 2, 4, 2, 4, 2, 4, 2, 4, 2, 4, 2, 4, 2]  # 28,698, no move left
        collector.observe(wall_transition(end, end, terminated=True), 10, None)
        self.assertEqual(collector.seen["end"], 1)
        self.assertEqual(collector.recent, collector.recent.__class__(maxlen=collector.recent.maxlen))  # game over
        self.assertEqual(collector.paths, [])

        # The boards before a 32768 (own record without restart): the last row is the board with the 32768.
        boards = [np.roll(self.CHAIN, k) for k in range(3)]
        for k in range(2):
            collector.observe(wall_transition(boards[k], boards[k + 1]), 20 + k, None)
        made = [32768] + [0] * 15
        collector.observe(wall_transition(boards[2], made), 22, None)
        path = collector.paths[0]
        np.testing.assert_array_equal(path[-4:], [exponents(b) for b in boards + [made]])
        self.assertFalse(path[:-4].any())
        self.assertEqual(collector.path_steps, [22])

        with tempfile.TemporaryDirectory() as d:
            collector.save(Path(d) / "final.pt", env_steps=22)
            with np.load(Path(d) / "boards.npz") as saved:
                self.assertEqual(int(saved["sum24576_seen"]), collector.seen["sum24576"])
                self.assertEqual(saved["path"].shape, (1, collector.paths[0].shape[0], 16))
            restored = BoardCollector(uses_history=False)
            restored.restore(Path(d) / "boards.npz", env_steps=22)
        self.assertEqual(restored.seen, collector.seen)
        np.testing.assert_array_equal(restored.boards["end"][:1], collector.boards["end"][:1])
        np.testing.assert_array_equal(restored.paths[0], collector.paths[0])

    def test_path_from_restart_history(self):
        from agents.ntuple.collect import exponents
        agent = create_agent(nt(ntuple_learner="btd", ntuple_restart=100, ntuple_collect=True))
        boards = [np.roll(self.CHAIN, k) for k in range(4)]
        for k in range(3):
            agent.observe(wall_transition(boards[k], boards[k + 1]))
            agent.learn()
        made = [32768] + [0] * 15
        agent.observe(wall_transition(boards[3], made))
        agent.learn()
        np.testing.assert_array_equal(agent.collector.paths[0][-5:], [exponents(b) for b in boards + [made]])

    def test_collecting_keeps_training_the_same(self):
        def run(directory, collect):
            cfg = nt(ntuple_learner="btd", ntuple_restart=5, ntuple_collect=collect, total_steps=3000,
                     checkpoint_every=3000, output_dir=str(Path(directory) / "run"))
            agent = create_agent(cfg)
            with mock.patch("train.create_agent", lambda _config: agent), contextlib.redirect_stdout(io.StringIO()):
                train.train(cfg)
            return agent, Path(cfg.output_dir)

        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            plain, out1 = run(d1, False)
            collecting, out2 = run(d2, True)
            self.assertFalse((out1 / "boards.npz").exists())
            self.assertTrue((out2 / "boards.npz").exists())
            loaded = create_agent(collecting.config).load(out2 / "final.pt")
        np.testing.assert_array_equal(plain.network.lut, collecting.network.lut)
        self.assertEqual(loaded.collector.seen, collecting.collector.seen)

    def test_wall_stats_from_logs(self):
        from tools.wall_stats import wall_stats
        # (env_steps, segment_start, moves, max_tile, depth): a fresh game reaching the last stretch, a restart that
        # makes a 32768, one more from before that 32768 that makes it again, one from a board that already has it.
        segments = [(15000, 0, 15000, 16384, 0), (22600, 7500, 7600, 32768, 1), (26400, 11300, 3800, 32768, 2),
                    (26600, 15000, 200, 32768, 3)]
        with tempfile.TemporaryDirectory() as d:
            with open(Path(d) / "train_episodes.csv", "w", newline="", encoding="utf-8-sig") as f:
                writer = csv.writer(f)
                writer.writerow(["episode", "env_steps", "score", "training_return", "max_tile", "steps", "terminated",
                                 "truncated"])
                writer.writerows([k, step, 0, 0.0, tile, moves, True, False]
                                 for k, (step, _, moves, tile, _) in enumerate(segments, 1))
            with open(Path(d) / "train_updates.csv", "w", newline="", encoding="utf-8-sig") as f:
                writer = csv.writer(f)
                writer.writerow(["env_steps", "updates", "loss", "epsilon", "metrics_json"])
                writer.writerows([step, 0, 0.0, "", json.dumps({"segment_start": start, "segment_depth": depth})]
                                 for step, start, _, _, depth in segments)
            first, second, total = wall_stats(d, window=20000)
        self.assertEqual((first["tries"], first["fresh_tries"], first["made32768"]), (1, 1, 0))
        self.assertEqual(first["moves_32768"], 15000 - 14892)  # boards past 32,768 = 2.2 x (moves + 2)
        self.assertEqual((second["tries"], second["made32768"]), (2, 2))
        self.assertEqual((total["tries"], total["made32768"], total["pass_rate"]), (3, 2, 0.6667))


class LearningTests(unittest.TestCase):
    def test_td_targets_terminal_and_truncation(self):
        s1 = two_tile_board(2)
        s2 = s1.copy()
        s2[1, 0] = 4
        a1, a2 = 1, 3
        after1 = move_board(s1, a1)[0]
        after2, r2, _ = move_board(s2, a2)

        # The reward of the next move closes the previous afterstate: each of the 17 weights
        # moves by step * (r2 + V(after2) - V(after1)).
        agent = random_agent()
        step = agent.step_size
        agent.observe(transition(s1, a1))
        self.assertEqual(agent.learn(), {})
        v1, v2 = agent.network.value(after1), agent.network.value(after2)
        agent.observe(transition(s2, a2))
        self.assertEqual(agent.learn(), {})
        self.assertAlmostEqual(agent.network.value(after1), v1 + 17 * step * (r2 + v2 - v1), places=4)

        # Natural termination pulls the last afterstate toward zero and ends the episode.
        agent = random_agent()
        v1 = agent.network.value(after1)
        agent.observe(transition(s1, a1, terminated=True))
        metrics = agent.learn()
        self.assertAlmostEqual(agent.network.value(after1), v1 * (1 - 17 * step), places=4)
        self.assertEqual(metrics["updates"], 1)
        self.assertIsNone(agent.previous)

        # Truncation ends the episode without treating the last afterstate as terminal.
        before = agent.network.lut.copy()
        agent.observe(transition(s1, a1, truncated=True))
        self.assertIn("loss", agent.learn())
        np.testing.assert_array_equal(agent.network.lut, before)
        self.assertIsNone(agent.previous)

    def test_online_target_weights(self):
        # With ntuple_target the previous afterstate bootstraps from the copy, at the copy's own best move.
        s1, s2 = two_tile_board(2), two_tile_board(4)
        agent = random_agent(ntuple_target=True, target_update_every=1000)
        agent.target = np.random.default_rng(9).normal(size=agent.network.lut.shape).astype(np.float32)
        after1 = move_board(s1, 1)[0]
        expected = max(move_board(s2, a)[1] + float(agent.target[agent.network.indices(move_board(s2, a)[0])].sum())
                       for a in np.flatnonzero(legal_action_mask(s2)))
        agent.observe(transition(s1, 1))
        agent.learn()
        v1 = agent.network.value(after1)
        agent.observe(transition(s2, 1))
        agent.learn()
        self.assertAlmostEqual(agent.network.value(after1), v1 + 17 * agent.step_size * (expected - v1), places=3)

    def test_q_learning_target_and_terminal(self):
        game = Game2048(seed=5)
        state, info = game.reset()
        action = int(np.flatnonzero(info["action_mask"])[0])
        next_state, reward, _, _, next_info = game.step(action)
        for terminated in (False, True):
            agent = random_agent(seed=3, ntuple_value="q")
            stride = agent.network.stride
            q_before = agent.q_values(agent.network.lut, agent.network.indices(state)[None])[0, action]
            q_next = agent.q_values(agent.network.lut, agent.network.indices(next_state)[None])[0]
            target = reward if terminated else reward + max(q_next[a] for a in np.flatnonzero(next_info["action_mask"]))
            agent.observe(Transition(state, action, reward, next_state, terminated, False, info["action_mask"],
                                     np.zeros(4, bool) if terminated else next_info["action_mask"]))
            agent.learn()
            q_after = float(agent.network.lut[agent.network.indices(state) + action * stride].sum())
            # Each of the 17 weights of (s, a) moves by step * error: Q moves by learning_rate * error.
            self.assertAlmostEqual(q_after - q_before, 0.0425 * (target - q_before), places=3)

    def test_symmetric_q_maps_actions(self):
        # Q(T(s), T(a)) = Q(s, a) for every rotation/reflection T; without mapping the action this fails.
        agent = random_agent(seed=7, ntuple_value="q", ntuple_symmetric=True)
        rng = np.random.default_rng(8)
        for _ in range(5):
            board = rng.choice([0, 2, 4, 8, 16, 32], size=16)
            q = agent.q_values(agent.network.lut, agent.network.indices(board)[None])[0]
            for t, mapping in zip(SYMMETRIES, action_maps()):
                moved = agent.q_values(agent.network.lut, agent.network.indices(board[t])[None])[0]
                np.testing.assert_allclose(moved[mapping], q, rtol=1e-5)
        # The mapping itself: the afterstate of the transformed board under the mapped move is the transformed afterstate.
        board = np.array([2, 4, 8, 0, 2, 0, 0, 16, 0, 4, 2, 2, 0, 0, 0, 8])
        for t, mapping in zip(SYMMETRIES, action_maps()):
            for a in range(4):
                np.testing.assert_array_equal(move_board(board[t].reshape(4, 4), mapping[a])[0].ravel(),
                                              move_board(board.reshape(4, 4), a)[0].ravel()[t])

    def test_target_weights_are_frozen_between_syncs(self):
        agent = create_agent(nt(ntuple_replay=True, ntuple_target=True, replay_capacity=64, batch_size=4,
                                learning_starts=0, train_every=1, target_update_every=3))
        env = Game2048(seed=0)
        state, info = env.reset()
        for _ in range(12):
            action = agent.act(state, info["action_mask"], training=True).action
            next_state, reward, terminated, truncated, next_info = env.step(action)
            agent.observe(Transition(state, action, reward, next_state, terminated, truncated,
                                     info["action_mask"], next_info["action_mask"]))
            frozen = agent.target_weights().copy()
            agent.learn()
            if agent.updates and agent.updates % 3 == 0:
                np.testing.assert_array_equal(agent.target_weights(), agent.network.lut)
            elif agent.updates:
                np.testing.assert_array_equal(agent.target_weights(), frozen)
            state, info = env.reset() if terminated else (next_state, next_info)
        self.assertGreaterEqual(agent.updates, 6)

    def test_temporal_coherence_rates(self):
        # The 17x4 network has no repeated weights on this board, so each update moves V by 17 * step.
        agent = create_agent(nt(ntuple_learner="tc"))
        board = two_tile_board(2)
        index = agent.network.indices(board)
        changes = []
        for error in (10.0, -10.0, 10.0):  # the first two errors cancel: E = 0, A = 20
            before = agent.network.value(board)
            agent.update_weights(index, before + error)
            changes.append(agent.network.value(board) - before)
        # Untouched weights learn at the full step, like TD(0); opposite errors then stop them.
        np.testing.assert_allclose(changes, [0.425, -0.425, 0.0], atol=1e-5)

        # The statistics survive a checkpoint: after E = 10, A = 30 the next rate is 1/3, not a fresh 1.
        with tempfile.TemporaryDirectory() as d:
            agent.save(Path(d) / "final.pt")
            restored = create_agent(nt(ntuple_learner="tc")).load(Path(d) / "final.pt")
            self.assertIsNone(restored.coherence)  # read only when training continues
            restored.env_steps += 2  # resumed training observes steps before its first update
            before = restored.network.value(board)
            restored.update_weights(index, before + 10.0)
            self.assertAlmostEqual(restored.network.value(board) - before, 0.425 / 3, places=5)

        # float64 statistics beside a float32 value table: A of a frequent weight past 1e10 still counts
        # an error of 300 (float32 statistics would drop it).
        agent = create_agent(nt(ntuple_learner="tc", ntuple_tc_float64=True))
        agent.update_weights(index, 0.0)
        agent.coherence[1][:] = 1e10
        agent.update_weights(index, agent.network.value(board) + 300.0)
        np.testing.assert_allclose(agent.coherence[1][index] - 1e10, 300.0, atol=1e-3)

    def test_backward_updates(self):
        for learner in ("btc", "btd"):  # btd is btc with the fixed rate of td
            with self.subTest(learner=learner):
                self.check_backward_updates(learner)

    def check_backward_updates(self, learner):
        # Rows (2, 2), (4, 4), (8, 8) merged left: rewards 4, 8, 16.
        boards = [two_tile_board(tile) for tile in (2, 4, 8)]
        afters = [move_board(b, 1)[0] for b in boards]
        rewards = [move_board(b, 1)[1] for b in boards]
        # learning_rate 1 (and, for btc, fresh TC rates of 1): each update sets V(afterstate) to its target.
        agent = create_agent(nt(ntuple_learner=learner, learning_rate=1.0))
        for board in boards[:2]:
            agent.observe(transition(board, 1))
            self.assertEqual(agent.learn(), {})
        self.assertEqual(agent.updates, 0)  # weights stay fixed during the episode
        agent.observe(transition(boards[2], 1, terminated=True))
        self.assertEqual(agent.learn()["updates"], 3)
        # The last reward reaches the first afterstate in one pass (forward TD(0) would give only 8).
        self.assertAlmostEqual(agent.network.value(afters[0]), rewards[1] + rewards[2], places=4)

        # Truncation: the last afterstate has no target, so a two-move tail makes one update.
        agent.observe(transition(boards[0], 1))
        agent.learn()
        agent.observe(transition(boards[1], 1, truncated=True))
        self.assertEqual(agent.learn()["updates"], 4)
        self.assertEqual(agent.episode, [])
        if learner == "btd":
            self.assertIsNone(agent.coherence)  # no TC statistics, so checkpoints write no tc_state.npz

    def test_restart_segments(self):
        agent = create_agent(nt(ntuple_learner="btc", ntuple_restart=2))
        rng = np.random.default_rng(5)

        def boards(n):
            return [rng.choice([0, 2, 4, 8, 16], size=(4, 4)) for _ in range(n)]

        def play(game, end="terminated"):
            for k, board in enumerate(game):
                last = k == len(game) - 1
                agent.observe(transition(board, 1, terminated=last and end == "terminated",
                                         truncated=last and end == "truncated"))
                m = agent.learn()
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

        # The cap on restarts per game stops a chain even when the segment is long.
        with mock.patch("agents.ntuple.agent.RESTART_CAP", 1):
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
        for learner in ("btc", "btd", "td"):  # btc, btd learn each segment backward; td only changes where episodes start
            with self.subTest(learner=learner):
                self.check_restart_hook(learner)

    def check_restart_hook(self, learner):
        def run(directory):
            cfg = nt(ntuple_learner=learner, ntuple_restart=5, total_steps=3000, checkpoint_every=3000,
                     output_dir=str(Path(directory) / "run"))
            agent = create_agent(cfg)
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
            return agent, handed, continued, episodes, depth, exp.real_game_ends(out)

        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            agent, handed, continued, episodes, depth, real_ends = run(d1)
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
        self.assertEqual({int(e["env_steps"]) for e in episodes}, set(depth))
        finished = {int(e["env_steps"]) for e in episodes if e["terminated"] == "True"}
        self.assertEqual(set(real_ends), finished - {step for step, d in depth.items() if d > 0})
        # Same seed, same run.
        self.assertEqual(episodes, again[3])
        np.testing.assert_array_equal(agent.network.lut, again[0].network.lut)

    def test_optimistic_initialization(self):
        agent = create_agent(nt(ntuple_init_value=1000.0))
        rng = np.random.default_rng(3)
        for board in [np.zeros((4, 4), dtype=np.int64)] + [rng.choice([0, 2, 4, 8], size=(4, 4)) for _ in range(3)]:
            self.assertAlmostEqual(agent.network.value(board), 1000.0, places=3)  # every afterstate starts at V_init
        # Loading a checkpoint keeps the trained weights instead of re-initializing them.
        agent.network.update(board, -1.0)
        with tempfile.TemporaryDirectory() as d:
            agent.save(Path(d) / "final.pt")
            loaded = create_agent(nt(ntuple_init_value=1000.0)).load(Path(d) / "final.pt")
        self.assertAlmostEqual(loaded.network.value(board), 1000.0 - 17, places=3)

    def test_tiles_beyond_the_table_range(self):
        # 32768 + 32768 makes 65536: acting, learning and the global tables keep working, and an agent plays such a
        # board to the end of the game.
        board = np.array([[32768, 32768, 16384, 2], [8192, 4096, 2048, 4], [2, 4, 8, 16], [0, 0, 0, 0]])
        for overrides in (dict(), dict(ntuple_learner="btc", ntuple_restart=5),
                          dict(ntuple_learner="tc", ntuple_tables=["stage", "mobility"])):
            with self.subTest(**{k: str(v) for k, v in overrides.items()}):
                agent = random_agent(seed=4, **overrides)
                env = Game2048(seed=1)
                state, info = env.reset(board=board)
                seen = 0
                for _ in range(3000):
                    action = agent.act(state, info["action_mask"], training=True).action
                    next_state, reward, terminated, truncated, next_info = env.step(action)
                    agent.observe(Transition(state, action, reward, next_state, terminated, truncated,
                                             info["action_mask"], next_info["action_mask"]))
                    agent.learn()
                    seen = max(seen, int(next_state.max()))
                    if terminated:
                        break
                    state, info = next_state, next_info
                self.assertTrue(terminated)
                self.assertGreaterEqual(seen, 65536)
                self.assertTrue(np.all(np.isfinite(agent.network.lut)))

    def test_expectimax_matches_manual_expectation(self):
        # 2-ply: my move -> every spawn (2: 0.9, 4: 0.1, empty cells equally likely) -> my best move -> V.
        agent = random_agent(seed=6)
        rng = np.random.default_rng(10)
        boards = [rng.choice([0, 0, 2, 4, 8, 16, 32], size=(4, 4)) for _ in range(6)]
        boards.append(np.array([[32768, 32768, 16384, 2], [8192, 4096, 2048, 4], [2, 4, 8, 16], [4, 2, 0, 2]]))
        # every spawn after every legal move leaves no legal move: all children are worth 0
        boards.append(np.array([[256, 32, 128, 16], [512, 64, 1024, 512], [256, 16, 512, 8], [0, 64, 1024, 16]]))
        for board in boards:
            mask = legal_action_mask(board)
            if not mask.any():
                continue
            legal = np.flatnonzero(mask)
            expected = []
            for a in legal:
                after, gain, _ = move_board(board, a)
                empty = list(zip(*np.nonzero(after == 0)))
                total = 0.0
                for r, c in empty:
                    for tile, p in ((2, 0.9), (4, 0.1)):
                        child = after.copy()
                        child[r, c] = tile
                        moves = [move_board(child, b)[1] + agent.network.value(move_board(child, b)[0])
                                 for b in np.flatnonzero(legal_action_mask(child))]
                        total += p / len(empty) * (max(moves) if moves else 0.0)
                expected.append(gain + total)
            agent.search_depth = 1
            np.testing.assert_allclose(agent.expectimax_scores(agent.network.exponents(board), legal), expected, rtol=1e-6)
            self.assertEqual(agent.act(board, mask).action, legal[int(np.argmax(expected))])
            # Training always acts 1-ply, whatever search_depth says.
            searched = agent.act(board, mask, training=True).action
            agent.search_depth = 0
            self.assertEqual(searched, agent.act(board, mask, training=True).action)
        q_agent = random_agent(ntuple_value="q")
        q_agent.search_depth = 1
        with self.assertRaises(ValueError):
            q_agent.act(boards[0], legal_action_mask(boards[0]))

    def test_three_ply_matches_manual_expectation(self):
        # 3-ply: my move -> spawn -> my best move -> spawn -> my best move -> V, written out with env.move_board.
        agent = random_agent(seed=7)

        def best_move(board, spawns):  # a board I move on: best gain + (spawn layers left, or V); 0 if stuck
            moves = []
            for b in np.flatnonzero(legal_action_mask(board)):
                after, gain, _ = move_board(board, b)
                moves.append(gain + (expectation(after, spawns) if spawns else agent.network.value(after)))
            return max(moves) if moves else 0.0

        def expectation(after, spawns):  # an afterstate: every spawn, then the best move with one layer less
            empty = list(zip(*np.nonzero(after == 0)))
            total = 0.0
            for r, c in empty:
                for tile, p in ((2, 0.9), (4, 0.1)):
                    child = after.copy()
                    child[r, c] = tile
                    total += p / len(empty) * best_move(child, spawns - 1)
            return total

        rng = np.random.default_rng(11)
        boards = [rng.choice([0, 2, 2, 4, 8, 16, 32, 64, 128], size=(4, 4)) for _ in range(3)]
        boards.append(np.array([[2, 4, 8, 16], [32, 64, 128, 256], [2, 4, 8, 16], [0, 2, 4, 0]]))  # few moves left
        agent.search_depth = 2
        for board in boards:
            mask = legal_action_mask(board)
            if not mask.any():
                continue
            legal = np.flatnonzero(mask)
            expected = [move_board(board, a)[1] + expectation(move_board(board, a)[0], 2) for a in legal]
            np.testing.assert_allclose(agent.expectimax_scores(agent.network.exponents(board), legal), expected, rtol=1e-6)
            self.assertEqual(agent.act(board, mask).action, legal[int(np.argmax(expected))])
        agent.search_depth = 3
        with self.assertRaises(ValueError):
            agent.act(boards[0], legal_action_mask(boards[0]))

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

    def test_every_variant_trains_saves_loads_and_evaluates(self):
        replay = dict(ntuple_replay=True, replay_capacity=64, batch_size=4, learning_starts=0, train_every=1)
        variants = [dict(), dict(ntuple_learner="tc"), dict(ntuple_learner="btc"),
                    dict(ntuple_learner="btc", ntuple_restart=20, ntuple_tc_float64=True),
                    dict(ntuple_learner="btd"), dict(ntuple_learner="btd", ntuple_restart=20),
                    dict(ntuple_learner="tc", ntuple_tables=["stage", "mobility"]), dict(ntuple_init_value=500.0),
                    dict(ntuple_target=True, target_update_every=3), dict(**replay),
                    dict(**replay, ntuple_target=True, target_update_every=3), dict(ntuple_value="q"),
                    dict(ntuple_value="q", ntuple_target=True, target_update_every=3),
                    dict(ntuple_value="q", **replay, ntuple_target=True, target_update_every=3),
                    dict(ntuple_explore=True, epsilon_start=0.2, epsilon_end=0.0, epsilon_decay_steps=100),
                    dict(ntuple_value="q", ntuple_explore=True, epsilon_start=0.2, epsilon_end=0.0, **replay),
                    dict(ntuple_learner="btc", ntuple_explore=True, epsilon_start=0.2, epsilon_end=0.0),
                    dict(ntuple_restart=20), dict(ntuple_learner="tc", ntuple_restart=20),
                    dict(ntuple_value="q", ntuple_symmetric=True),
                    dict(ntuple_value="q", ntuple_symmetric=True, **replay, ntuple_target=True,
                         target_update_every=3, ntuple_restart=20)]
        for overrides in variants:
            with self.subTest(**{k: str(v) for k, v in overrides.items()}):
                agent = create_agent(nt(**overrides))
                env = Game2048(seed=0)
                state, info = env.reset()
                for _ in range(400):  # long enough for btc to finish a game
                    action = agent.act(state, info["action_mask"], training=True).action
                    next_state, reward, terminated, truncated, next_info = env.step(action)
                    agent.observe(Transition(state, action, reward, next_state, terminated, truncated,
                                             info["action_mask"], next_info["action_mask"]))
                    agent.learn()
                    state, info = env.reset() if terminated else (next_state, next_info)
                self.assertTrue(np.all(np.isfinite(agent.network.lut)))
                self.assertGreater(agent.updates, 0)
                with tempfile.TemporaryDirectory() as folder:
                    path = Path(folder) / "nt.pt"
                    agent.save(path)
                    loaded = load_agent(path)
                np.testing.assert_array_equal(loaded.network.lut, agent.network.lut)
                self.assertIsNone(loaded.target)  # checkpoints keep the weights only; evaluation builds no copy
                before = (loaded.network.lut.copy(), loaded.env_steps, loaded.updates)
                self.assertTrue(evaluate_agent(loaded, episodes=1, progress=False)[0]["terminated"])
                np.testing.assert_array_equal(loaded.network.lut, before[0])
                self.assertEqual((loaded.env_steps, loaded.updates), before[1:])


if __name__ == "__main__":
    unittest.main()
