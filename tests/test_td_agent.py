"""Run: python -m unittest discover -s tests -v"""
import tempfile
from pathlib import Path
import unittest
import numpy as np
import torch

from agents.base_agent import Transition
from agents.registry import create_agent, load_agent
from env import Game2048, legal_action_mask, move_board
from evaluate import evaluate_agent
from settings import Config

torch.set_num_threads(1)


def td_config(**overrides):
    values = dict(algorithm="td_afterstate", network="mlp", encoding="log2", hidden_units=16,
                  batch_size=4, replay_capacity=50, learning_starts=0, train_every=1,
                  target_update_every=2, reward_scale=0.01)
    values.update(overrides)
    return Config(**values).validate()


class TDAfterstateTests(unittest.TestCase):
    def test_value_network_has_one_output(self):
        agent = create_agent(td_config())
        self.assertEqual(agent.model(torch.zeros(3, 1, 4, 4)).shape, (3, 1))

    def test_vectorized_one_hot_matches_shared_encoder(self):
        from encoders import encode_state
        agent = create_agent(td_config(encoding="one_hot", network="cnn", conv_depth=4))
        boards = [Game2048(seed=i).reset()[0] for i in range(5)]
        boards[0][0, 0] = 2 ** 17
        expected = np.stack([encode_state(b, "one_hot", agent.config.channels) for b in boards])
        np.testing.assert_array_equal(agent.encode_batch(boards).numpy(), expected)

    def test_act_picks_best_legal_afterstate(self):
        agent = create_agent(td_config())
        board = np.zeros((4, 4), dtype=np.int64)
        board[0] = [2, 2, 0, 0]
        mask = legal_action_mask(board)
        afterstates, rewards = agent.expand(board)
        with torch.no_grad():
            scores = agent.action_values(agent.model, afterstates[None], rewards[None], mask[None])[0]
        self.assertTrue(torch.all(torch.isinf(scores[~torch.as_tensor(mask)])))
        action = agent.act(board, mask, training=False).action
        self.assertTrue(mask[action])
        self.assertEqual(action, int(scores.argmax()))

    def test_terminal_target_is_zero_and_nonterminal_bootstraps(self):
        agent = create_agent(td_config(gamma=0.5))
        board = np.zeros((4, 4), dtype=np.int64)
        board[0, 0] = 2
        after, rewards = agent.expand(board)
        mask = legal_action_mask(board)
        next_after = np.stack([after, after])
        next_rewards = np.stack([rewards, rewards])
        masks = np.stack([np.zeros(4, dtype=bool), mask])
        terminated = torch.tensor([True, False])
        targets = agent.compute_td_target(next_after, next_rewards, masks, terminated)
        self.assertEqual(float(targets[0]), 0.0)
        with torch.no_grad():
            expected = agent.action_values(agent.target_model, after[None], rewards[None],
                                           mask[None]).max()
        self.assertAlmostEqual(float(targets[1]), float(expected), places=5)

    def test_short_training_save_load_and_evaluate(self):
        agent = create_agent(td_config())
        env = Game2048(seed=0)
        state, info = env.reset()
        losses = []
        for _ in range(40):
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
        afterstate = move_board(state, int(np.flatnonzero(info["action_mask"])[0]))[0]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "td.pt"
            agent.save(path)
            loaded = load_agent(path)
            x = agent.encode_batch([afterstate])
            agent.model.eval()
            with torch.no_grad():
                self.assertTrue(torch.allclose(agent.model(x), loaded.model(x)))
            records = evaluate_agent(loaded, episodes=1, progress=False)
            self.assertTrue(records[0]["terminated"])


if __name__ == "__main__":
    unittest.main()
