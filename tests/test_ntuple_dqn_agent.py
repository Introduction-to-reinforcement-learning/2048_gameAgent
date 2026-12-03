"""Run: python -m unittest discover -s tests -v"""
import tempfile
from pathlib import Path
import unittest
import numpy as np

from agents import ntuple_dqn_agent
from agents.afterstate_cnn_agent import BASE, SYMMETRIES, to_exponents, to_values
from agents.base_agent import Transition
from agents.registry import create_agent, load_agent
from env import Game2048, legal_action_mask, move_board
from evaluate import evaluate_agent
from settings import Config


def nt_config(**overrides):
    values = dict(algorithm="ntuple_dqn", reward_scale=1.0, learning_rate=0.04, gamma=1.0,
                  epsilon_start=0.0, epsilon_end=0.0, replay_capacity=64, batch_size=4,
                  learning_starts=0, train_every=1, target_update_every=3)
    values.update(overrides)
    return Config(**values).validate()


def random_board(rng, max_exp=10):
    exps = rng.integers(0, max_exp, size=16)
    exps[rng.random(16) < 0.3] = 0
    return to_values(exps.reshape(4, 4))


def transition(state, action, reward, next_state, terminated=False):
    return Transition(state, action, reward, next_state, terminated, False, legal_action_mask(state),
                      np.zeros(4, bool) if terminated else legal_action_mask(next_state))


class FeatureTests(unittest.TestCase):
    def test_17x4_value_is_sum_of_row_column_square_tables(self):
        agent = create_agent(nt_config())
        rng = np.random.default_rng(0)
        agent.weights[:] = rng.normal(size=agent.weights.shape).astype(np.float32)
        board = random_board(rng)
        exps = to_exponents(board).reshape(16)
        tuples, _ = ntuple_dqn_agent.PATTERNS["17x4"]
        expected = 0.0
        for k, cells in enumerate(tuples):
            index = 0
            for cell in cells:
                index = index * BASE + int(exps[cell])
            expected += agent.weights[k * BASE ** 4 + index]
        self.assertAlmostEqual(agent.evaluate(agent.weights, exps[None])[0], expected, places=3)

    def test_symmetric_sampling_gives_symmetric_values(self):
        # A small symmetric pattern keeps the test light (4x6 needs 544 MB of weights).
        ntuple_dqn_agent.PATTERNS["test_sym"] = ([[0, 1, 4], [1, 2, 5]], True)
        try:
            agent = create_agent(nt_config(ntuple_pattern="test_sym"))
            self.assertEqual(agent.num_features, 16)
            rng = np.random.default_rng(1)
            agent.weights[:] = rng.normal(size=agent.weights.shape).astype(np.float32)
            exps = to_exponents(random_board(rng)).reshape(16)
            values = [agent.evaluate(agent.weights, exps[perm][None])[0] for perm in SYMMETRIES]
            np.testing.assert_allclose(values, values[0], rtol=1e-6)
            with self.assertRaises(ValueError):
                create_agent(nt_config(ntuple_pattern="test_sym", ntuple_value="q"))
        finally:
            del ntuple_dqn_agent.PATTERNS["test_sym"]

    def test_6tuple_patterns_match_published_definitions(self):
        P = ntuple_dqn_agent.PATTERNS
        self.assertEqual(P["4x6"][0], [[0, 1, 2, 3, 4, 5], [4, 5, 6, 7, 8, 9], [0, 1, 2, 4, 5, 6], [4, 5, 6, 8, 9, 10]])
        self.assertEqual(P["8x6"][0][-1], [0, 1, 4, 8, 9, 10])
        self.assertEqual([len(P[k][0]) for k in ("4x6", "8x6", "12x6")], [4, 8, 12])
        # The 12 tuples of 12x6 are distinct shapes: none is a rotation/reflection of another.
        def canon(cells):
            return min(tuple(sorted(int(np.argsort(p)[c]) for c in cells)) for p in SYMMETRIES)
        self.assertEqual(len({canon(t) for t in P["12x6"][0]}), 12)

    def test_custom_hex_pattern(self):
        agent = create_agent(nt_config(ntuple_pattern="015 26a"))
        self.assertEqual(agent.num_features, 16)
        rng = np.random.default_rng(4)
        agent.weights[:] = rng.normal(size=agent.weights.shape).astype(np.float32)
        exps = to_exponents(random_board(rng)).reshape(16)
        values = [agent.evaluate(agent.weights, exps[perm][None])[0] for perm in SYMMETRIES]
        np.testing.assert_allclose(values, values[0], rtol=1e-6)
        for bad in ("01g", "0110", ""):
            with self.assertRaises(ValueError):
                create_agent(nt_config(ntuple_pattern=bad))

    def test_invalid_switches(self):
        with self.assertRaises(ValueError):
            create_agent(nt_config(ntuple_pattern="3x3"))
        with self.assertRaises(ValueError):
            create_agent(nt_config(ntuple_value="v"))


class UpdateTests(unittest.TestCase):
    def setUp(self):
        game = Game2048(seed=5)
        self.state, info = game.reset()
        self.action = int(np.flatnonzero(info["action_mask"])[0])
        self.next_state, self.reward, _, _, _ = game.step(self.action)

    def test_online_afterstate_td_update(self):
        agent = create_agent(nt_config(learning_rate=0.5))
        rng = np.random.default_rng(2)
        agent.weights[:] = rng.normal(size=agent.weights.shape).astype(np.float32)
        before = agent.weights.copy()
        after = to_exponents(move_board(self.state, self.action)[0]).reshape(1, 16)
        prediction = agent.evaluate(before, after)[0]
        mask = legal_action_mask(self.next_state)
        target = max(move_board(self.next_state, a)[1] + agent.evaluate(
            before, to_exponents(move_board(self.next_state, a)[0]).reshape(1, 16))[0]
            for a in np.flatnonzero(mask))
        agent.observe(transition(self.state, self.action, self.reward, self.next_state))
        agent.learn()
        new_prediction = agent.evaluate(agent.weights, after)[0]
        # Each of the 17 active weights moves by lr/17 * error (no index repeats for one board).
        self.assertAlmostEqual(new_prediction - prediction, 0.5 * (target - prediction), places=2)
        self.assertEqual(agent.updates, 1)

    def test_q_learning_target_and_terminal(self):
        agent = create_agent(nt_config(ntuple_value="q"))
        rng = np.random.default_rng(3)
        agent.weights[:] = rng.normal(size=agent.weights.shape).astype(np.float32)
        sample = agent.make_sample(transition(self.state, self.action, self.reward, self.next_state))
        q_next = agent.q_values(agent.weights, to_exponents(self.next_state).reshape(1, 16))[0]
        expected = self.reward + max(q_next[a] for a in np.flatnonzero(legal_action_mask(self.next_state)))
        self.assertAlmostEqual(agent.targets(sample)[0], expected, places=3)
        terminal = agent.make_sample(transition(self.state, self.action, self.reward,
                                                self.next_state, terminated=True))
        self.assertAlmostEqual(agent.targets(terminal)[0], self.reward, places=5)

    def test_target_network_is_frozen_between_syncs(self):
        agent = create_agent(nt_config(ntuple_replay=True, ntuple_target=True, target_update_every=3))
        env = Game2048(seed=0)
        state, info = env.reset()
        for step in range(12):
            decision = agent.act(state, info["action_mask"], training=True)
            next_state, reward, terminated, truncated, next_info = env.step(decision.action)
            agent.observe(Transition(state, decision.action, reward, next_state, terminated,
                                     truncated, info["action_mask"], next_info["action_mask"]))
            frozen = agent.target_weights.copy()
            agent.learn()
            if agent.updates and agent.updates % 3 == 0:
                np.testing.assert_array_equal(agent.target_weights, agent.weights)
            elif agent.updates:
                np.testing.assert_array_equal(agent.target_weights, frozen)
            state, info = (env.reset() if terminated else (next_state, next_info))
        self.assertGreaterEqual(agent.updates, 6)


class IntegrationTests(unittest.TestCase):
    def test_all_switch_combinations_train_save_load_evaluate(self):
        for value in ("afterstate", "q"):
            for replay in (False, True):
                for target in (False, True):
                    with self.subTest(value=value, replay=replay, target=target):
                        agent = create_agent(nt_config(ntuple_value=value, ntuple_replay=replay,
                                                       ntuple_target=target, epsilon_start=0.1))
                        env = Game2048(seed=0)
                        state, info = env.reset()
                        for _ in range(150):
                            decision = agent.act(state, info["action_mask"], training=True)
                            next_state, reward, terminated, truncated, next_info = env.step(decision.action)
                            agent.observe(Transition(state, decision.action, reward, next_state,
                                                     terminated, truncated, info["action_mask"],
                                                     next_info["action_mask"]))
                            agent.learn()
                            state, info = (env.reset() if terminated else (next_state, next_info))
                        self.assertTrue(np.all(np.isfinite(agent.weights)))
                        self.assertGreater(agent.updates, 0)
                        with tempfile.TemporaryDirectory() as folder:
                            path = Path(folder) / "nt.pt"
                            agent.save(path)
                            loaded = load_agent(path)
                            np.testing.assert_array_equal(loaded.weights, agent.weights)
                            if target:  # checkpoints keep only the weights; the target copy is rebuilt
                                loaded.sync_target_if_needed()
                                np.testing.assert_array_equal(loaded.target_weights, agent.weights)
                            self.assertEqual(loaded.env_steps, agent.env_steps)
                            before = (loaded.weights.copy(), loaded.env_steps, loaded.updates)
                            records = evaluate_agent(loaded, episodes=1, progress=False)
                            self.assertTrue(records[0]["terminated"])
                            np.testing.assert_array_equal(loaded.weights, before[0])
                            self.assertEqual((loaded.env_steps, loaded.updates), before[1:])


if __name__ == "__main__":
    unittest.main()
