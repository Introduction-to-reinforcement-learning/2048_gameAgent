"""Run: python -m unittest discover -s tests -v"""
import tempfile
from pathlib import Path
import unittest
import numpy as np

from agents.registry import create_agent, load_agent
from evaluate import evaluate_agent
from settings import Config
from tools import search_eval


class SearchEvalTests(unittest.TestCase):
    def test_split_games_equal_one_evaluate_run(self):
        # Game i of evaluate.py uses seed + i - 1, so evaluating games in parts gives the same games.
        agent = create_agent(Config(algorithm="ntuple", ntuple_pattern="17x4", learning_rate=0.0425, gamma=1.0).validate())
        agent.network.lut[:] = np.random.default_rng(0).normal(size=agent.network.lut.shape)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "final.pt"
            agent.save(path)
            whole = evaluate_agent(load_agent(path), 5, 2026, 20000, progress=False)
            parts = search_eval.play(path, 0, 1, 3, 2026, 20000) + search_eval.play(path, 0, 4, 2, 2026, 20000)
            searched = search_eval.play(path, 1, 1, 2, 2026, 20000)
            deeper = search_eval.play(path, 2, 2, 1, 2026, 20000)
        self.assertEqual(whole, parts)
        self.assertEqual([r["episode"] for r in searched + deeper], [1, 2, 2])
        self.assertTrue(all(r["terminated"] for r in searched + deeper))


if __name__ == "__main__":
    unittest.main()
