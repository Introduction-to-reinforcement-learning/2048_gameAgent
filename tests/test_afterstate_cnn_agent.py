"""Run: python -m unittest discover -s tests -v"""
import tempfile
from pathlib import Path
import unittest
import numpy as np
import torch

from agents.afterstate_cnn_agent import (SYMMETRIES, batch_moves, to_exponents, to_values)
from agents.base_agent import Transition
from agents.registry import create_agent, load_agent
from encoders import encode_state
from env import Game2048, legal_action_mask, move_board
from evaluate import evaluate_agent
from settings import Config

torch.set_num_threads(1)


def ac_config(**overrides):
    values = dict(algorithm="afterstate_cnn", network="mlp", encoding="one_hot", channels=18,
                  hidden_units=16, batch_size=4, replay_capacity=64, learning_starts=0,
                  train_every=1, target_update_every=2, reward_scale=0.01, gamma=0.9,
                  epsilon_start=0.0, epsilon_end=0.0)
    values.update(overrides)
    return Config(**values).validate()


def random_boards(n, seed=0, max_exp=12):
    rng = np.random.default_rng(seed)
    exps = rng.integers(0, max_exp, size=(n, 4, 4))
    exps[rng.random((n, 4, 4)) < 0.3] = 0
    return to_values(exps)


def step(state, action, reward, next_state, terminated=False, truncated=False):
    return Transition(state, action, reward, next_state, terminated, truncated,
                      legal_action_mask(state),
                      np.zeros(4, dtype=bool) if terminated else legal_action_mask(next_state))


class LookupMoveTests(unittest.TestCase):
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

    def test_symmetries_are_the_eight_board_transforms(self):
        board = np.arange(16).reshape(4, 4)
        expected = {tuple(np.rot90(b, k).reshape(-1)) for b in (board, board.T) for k in range(4)}
        got = {tuple(board.reshape(-1)[p]) for p in SYMMETRIES}
        self.assertEqual(got, expected)


class AfterstateCNNTests(unittest.TestCase):
    def test_value_network_and_encoding(self):
        for network, encoding in [("mlp", "one_hot"), ("cnn", "one_hot"),
                                  ("deep_cnn", "one_hot"), ("mlp", "log2")]:
            with self.subTest(network=network, encoding=encoding):
                agent = create_agent(ac_config(network=network, encoding=encoding,
                                               conv_depth=4, conv_layers=2))
                boards = random_boards(5, seed=1)
                boards[0, 0, 0] = 2 ** 17
                expected = np.stack([encode_state(b, encoding, 18) for b in boards])
                encoded = agent.encode_batch(list(boards))
                np.testing.assert_array_equal(encoded.numpy(), expected)
                self.assertEqual(agent.model(encoded).shape, (5, 1))

    def test_act_is_legal_and_greedy(self):
        agent = create_agent(ac_config())
        for board in random_boards(20, seed=2):
            mask = legal_action_mask(board)
            if not mask.any():
                continue
            for depth in (0, 1):
                agent.search_depth = depth
                action = agent.act(board, mask, training=False).action
                self.assertTrue(mask[action])
        board = np.zeros((4, 4), dtype=np.int64)
        board[0] = [2, 2, 0, 0]
        agent.search_depth = 0
        mask = legal_action_mask(board)
        with torch.no_grad():
            scores = agent.greedy_scores(to_exponents(board), mask)
        self.assertTrue(np.all(np.isinf(scores[~mask])))
        self.assertEqual(agent.act(board, mask).action, int(np.argmax(scores)))

    def test_expectimax_matches_manual_expectation(self):
        agent = create_agent(ac_config())
        board = np.zeros((4, 4), dtype=np.int64)
        board[0] = [2, 2, 4, 8]
        board[1] = [4, 8, 16, 32]
        board[2] = [8, 16, 32, 64]
        board[3] = [16, 32, 64, 0]
        mask = legal_action_mask(board)
        with torch.no_grad():
            scores = agent.expectimax_scores(to_exponents(board), mask)
            for action in np.flatnonzero(mask):
                after, gain, _ = move_board(board, action)
                empty = np.argwhere(after == 0)
                expected = 0.0
                for (r, c) in empty:
                    for tile, p in ((2, 0.9), (4, 0.1)):
                        child = after.copy()
                        child[r, c] = tile
                        child_mask = legal_action_mask(child)
                        best = 0.0
                        if child_mask.any():
                            best = max(
                                move_board(child, a)[1] * 0.01 + 0.9 * float(agent.model(
                                    agent.encode_batch([move_board(child, a)[0]]))[0, 0])
                                for a in np.flatnonzero(child_mask))
                        expected += p / len(empty) * best
                self.assertAlmostEqual(scores[action], gain * 0.01 + 0.9 * expected, places=4)

    def test_n_step_returns_bootstrap_and_terminal_flush(self):
        agent = create_agent(ac_config(n_step=3, gamma=0.5))
        game = Game2048(seed=3)
        state, info = game.reset()
        transitions = []
        for _ in range(5):
            action = int(np.flatnonzero(info["action_mask"])[0])
            next_state, _, terminated, truncated, next_info = game.step(action)
            transitions.append((state, action, float(len(transitions) + 1), next_state))
            state, info = next_state, next_info
        for i, (s, a, r, n) in enumerate(transitions):
            agent.observe(step(s, a, r, n, terminated=(i == 4)))
        b = agent.buffer
        self.assertEqual(agent.size, 5)
        # t=0: r1 + 0.5 r2, bootstrap from s3 with discount 0.25
        self.assertAlmostEqual(b["ret"][0], 2 + 0.5 * 3)
        self.assertAlmostEqual(b["disc"][0], 0.25)
        np.testing.assert_array_equal(
            to_values(b["after"][0].reshape(4, 4)), move_board(transitions[0][0], transitions[0][1])[0])
        np.testing.assert_array_equal(
            to_values(b["boot_after"][0].reshape(4, 4, 4)[1]),
            move_board(transitions[2][3], 1)[0])
        self.assertFalse(b["boot_terminal"][0])
        # Episode ends at t=4: t=2 uses r4 + 0.5 r5 and terminal bootstrap, t=4 uses no reward.
        self.assertAlmostEqual(b["ret"][2], 4 + 0.5 * 5)
        self.assertTrue(b["boot_terminal"][2])
        self.assertAlmostEqual(b["ret"][4], 0.0)
        self.assertAlmostEqual(b["disc"][4], 1.0)
        self.assertTrue(b["boot_terminal"][4])
        self.assertEqual(len(agent.pending), 0)

    def test_truncation_bootstraps_and_n1_matches_td_agent_target(self):
        config = ac_config(n_step=1)
        agent = create_agent(config)
        td = create_agent(ac_config(algorithm="td_afterstate", network="mlp"))
        td.model.load_state_dict(agent.model.state_dict())
        td.target_model.load_state_dict(agent.target_model.state_dict())
        game = Game2048(seed=4)
        state, info = game.reset()
        for i in range(6):
            action = int(np.flatnonzero(info["action_mask"])[0])
            next_state, reward, terminated, _, next_info = game.step(action)
            transition = step(state, action, reward * 0.01, next_state, terminated, truncated=(i == 5))
            agent.observe(transition)
            td.observe(transition)
            state, info = next_state, next_info
        self.assertFalse(agent.buffer["boot_terminal"][5])
        targets = agent.compute_targets(np.arange(6))
        samples = td.replay.data
        expected = td.compute_td_target(
            np.stack([s.next_afterstates for s in samples]),
            np.stack([s.next_rewards for s in samples]),
            np.stack([s.next_mask for s in samples]),
            torch.tensor([s.terminated for s in samples]))
        torch.testing.assert_close(targets, expected)

    def test_training_save_load_evaluate_and_old_checkpoints(self):
        for augment in ("none", "random", "all"):
            with self.subTest(augment=augment):
                agent = create_agent(ac_config(symmetry_augment=augment, n_step=2))
                env = Game2048(seed=0)
                state, info = env.reset()
                losses = []
                for _ in range(60):
                    decision = agent.act(state, info["action_mask"], training=True)
                    next_state, reward, terminated, truncated, next_info = env.step(decision.action)
                    agent.observe(Transition(state, decision.action, reward * 0.01, next_state,
                                             terminated, truncated, info["action_mask"],
                                             next_info["action_mask"]))
                    metrics = agent.learn()
                    if metrics:
                        losses.append(metrics["loss"])
                    state, info = (env.reset() if terminated else (next_state, next_info))
                self.assertTrue(losses and all(np.isfinite(losses)))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ac.pt"
            agent.save(path)
            loaded = load_agent(path)
            x = agent.encode_batch([state])
            agent.model.eval()
            with torch.no_grad():
                self.assertTrue(torch.allclose(agent.model(x), loaded.model(x)))
            records = evaluate_agent(loaded, episodes=1, progress=False)
            self.assertTrue(records[0]["terminated"])
            # A checkpoint written before the new settings existed must still load.
            dqn = create_agent(Config(network="mlp", hidden_units=8))
            dqn.save(path)
            payload = torch.load(path, weights_only=True)
            for key in ("conv_layers", "n_step", "symmetry_augment", "search_depth"):
                payload["config"].pop(key)
            torch.save(payload, path)
            self.assertEqual(load_agent(path).config.algorithm, "dqn")

    def test_evaluation_does_not_change_agent(self):
        agent = create_agent(ac_config())
        before = (agent.env_steps, agent.updates, agent.size,
                  {k: v.clone() for k, v in agent.model.state_dict().items()})
        evaluate_agent(agent, episodes=1, progress=False)
        self.assertEqual((agent.env_steps, agent.updates, agent.size), before[:3])
        for k, v in agent.model.state_dict().items():
            self.assertTrue(torch.equal(v, before[3][k]))


if __name__ == "__main__":
    unittest.main()
