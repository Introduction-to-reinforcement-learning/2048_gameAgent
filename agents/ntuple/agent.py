"""N-tuple agent (algorithm="ntuple"). The config chooses every part once, in __init__ (settings.py, ntuple_*):

- network: ntuple_pattern, ntuple_symmetric, ntuple_redundant, ntuple_tables
- value:   ntuple_value="afterstate" learns V(afterstate) and acts by argmax [score gain + gamma V(afterstate)]
           (Szubert & Jaskowski, 2014); "q" learns Q(s, a) with one table set per action, as in Q-learning/DQN.
           With ntuple_symmetric, a placement read on a rotated/reflected board also maps the action
           (boardops.action_maps), so Q(T(s), T(a)) = Q(s, a); sharing a table without mapping the action
           would force Q(s, left) = Q(mirror(s), left), which is wrong
- learner: td    TD(0), online after every move
           tc    temporal coherence: each weight steps by its own rate |E| / A (Jaskowski, 2018, Algorithm 2)
           btc   TC applied backward over each finished game (Matsuzaki, 2017, Algorithm 2)
           btd   TD(0) applied backward over each finished game with the fixed rate of td (the backward update
                 of TDL2048+, "-tt backward"); btc without the adaptive rates
- ntuple_restart: start the next episode from the middle of the finished segment (Matsuzaki, 2017, Alg. 3).
  With btc and btd each segment is learned backward as in the paper; td and tc learn online as usual and only the
  start positions change (the first afterstate of a restarted segment is not linked to the one before it)
- ntuple_replay, ntuple_target (td): minibatches from a replay buffer, bootstrap from a synced copy of the weights
- ntuple_explore: epsilon-greedy moves while training (template epsilon schedule). Online td then learns from the
  move taken; with ntuple_target or ntuple_replay the target is the best move's value, as in DQN
- ntuple_init_value: optimistic initial value of every afterstate (Guei et al., 2021)
- ntuple_collect: record key boards of the 32768 wall while training, saved as boards.npz beside each checkpoint
  (agents/ntuple/collect.py). It only reads the transitions: training is the same with and without it
- search_depth (an attribute, not a setting; evaluation only): 1 plays by 2-ply expectimax over the learned V,
  my move -> every tile spawn (2: 0.9, 4: 0.1, empty cells equally likely) -> my best move -> V(afterstate);
  2 plays by 3-ply, one more spawn and move before V. Training always acts 1-ply, so a model trained as usual can be
  evaluated every way (tools/search_eval.py)

learning_rate is the step on the value itself: each weight a board reads moves by learning_rate / features * error.
Targets are 0 at natural game ends; a game cut by the step budget is not terminal, so its last position keeps
bootstrapping. Use reward='score' (validated): actions add the raw score gain to V.
"""
from pathlib import Path
import warnings
import numpy as np
import torch
from agents.base_agent import ENVIRONMENT_ID, ActionResult, BaseAgent, read_checkpoint
from agents.ntuple.collect import BoardCollector
from agents.ntuple.network import PATTERNS, REDUNDANT, TABLES, NTupleNetwork
from boardops import action_maps, afterstates, batch_moves
from env import move_board

# Restarts per game, only a guard against endless chains (Algorithm 3 has no limit). A restarted segment
# often outlives the rest of the old one, so chains run long: 23 restarts at L = 20 in 300k steps.
RESTART_CAP = 1000


class NTupleAgent(BaseAgent):
    def __init__(self, config):
        c = self.config = config.validate()
        shapes = PATTERNS[c.ntuple_pattern] + (REDUNDANT if c.ntuple_redundant else [])
        self.q_mode = c.ntuple_value == "q"
        self.network = NTupleNetwork(shapes, c.ntuple_symmetric, tables=[TABLES[name] for name in c.ntuple_tables],
                                     actions=4 if self.q_mode else 1)
        self.step_size = c.learning_rate / self.network.features
        if c.ntuple_init_value:
            # Spread evenly over the weights one board reads (Guei et al., 2021, eq. 12).
            self.network.lut[:] = c.ntuple_init_value / self.network.features
        self.target = None  # ntuple_target: synced copy of the weights, made when first needed (target_weights)
        if self.q_mode:  # (features, 4): where each feature reads action a; global tables keep the action
            maps = action_maps()[self.network.feature_transforms]
            maps = np.vstack([maps, np.tile(np.arange(4), (len(self.network.tables), 1))])
            self.action_offset = maps * self.network.stride
        self.rng = np.random.default_rng(c.seed + 1)
        self.env_steps = 0
        self.updates = 0
        self.pending = None
        self.chosen = None  # what act() computed for its move, reused by learn()
        self.previous = None  # td: weight indices of the afterstate waiting for the next reward
        self.errors = []
        # TC statistics E and A (same layout as the value table), created on the first update. Every save writes
        # them to tc_state.npz beside the checkpoint; training continued from that checkpoint reads them back.
        # In long runs A of a frequent weight passes 1e9, where float32 drops small errors; ntuple_tc_float64 keeps them.
        self.coherence = None
        self.coherence_file = None
        self.loaded_steps = None
        self.coherence_dtype = np.float64 if c.ntuple_tc_float64 else self.network.lut.dtype
        self.episode = []  # btc, btd: (afterstate weight indices, reward of the move that made it) since the game began
        self.history, self.segment_start, self.depth, self.start_board = [], 0, 0, None  # restart
        self.search_depth = 0  # evaluation only: 1 = 2-ply, 2 = 3-ply expectimax (set on a loaded agent, never in training)
        self.update_weights = self.update_tc if c.ntuple_learner in ("tc", "btc") else self.update_td
        if c.ntuple_replay:
            self.learn_step = self.learn_replay
            self.buffer = self.new_buffer(c.replay_capacity)
            self.size = self.position = 0
        elif c.ntuple_learner in ("btc", "btd"):
            self.learn_step = self.learn_restart if c.ntuple_restart else self.learn_backward
        else:
            self.learn_step = self.learn_online_q if self.q_mode else self.learn_online
        if c.ntuple_restart and c.ntuple_learner not in ("btc", "btd"):
            self.forward_learn, self.learn_step = self.learn_step, self.learn_forward_restart
        # With restart the agent keeps the states of the game in self.history; the collector reads them there.
        self.collector = BoardCollector(uses_history=bool(c.ntuple_restart)) if c.ntuple_collect else None

    # ----- acting -----------------------------------------------------------------------------------
    def act(self, state, action_mask, training=False):
        legal = np.flatnonzero(action_mask)
        if not len(legal):
            raise ValueError("act() requires at least one legal action; do not select actions in terminal states")
        exponents = self.network.exponents(state)
        if not training and self.search_depth:
            self.chosen = None
            return ActionResult(int(legal[int(np.argmax(self.expectimax_scores(exponents, legal)))]))
        if training and self.config.ntuple_explore and self.rng.random() < self.epsilon():
            self.chosen = None  # learn() recomputes what it needs for this move
            return ActionResult(int(self.rng.choice(legal)))
        if self.q_mode:
            index = self.network.indices_of(exponents[None])[0]
            values = self.q_values(self.network.lut, index[None])[0, legal]
            # Random tie-breaking while learning: all-zero tables tie at the start.
            best = self.rng.choice(np.flatnonzero(values == values.max())) if training else int(np.argmax(values))
            self.chosen = (np.array(state), int(legal[best]), index)
            return ActionResult(int(legal[best]))
        # All moves at once from a table of line moves; same afterstates and scores as env.move_board.
        boards, gains = afterstates(exponents)
        index = self.network.indices_of(boards[legal])
        # Score gain + gamma V(afterstate); argmax keeps the first of equal values, the lowest action id.
        values = [int(g) + self.config.gamma * float(w.sum()) for g, w in zip(gains[legal], self.network.lut[index])]
        best = int(np.argmax(values))
        self.chosen = (np.array(state), int(legal[best]), index[best], gains[legal], index)
        return ActionResult(int(legal[best]))

    def expectimax_scores(self, exponents, legal):
        """Expectimax score of each legal move with search_depth spawn layers (1: 2-ply, 2: 3-ply):
        gain + gamma E_spawn[max_a' (gain' + gamma ...)], where the innermost move is worth gain + gamma V(afterstate).
        A spawned board with no legal move is worth 0, as in the TD target. Values are summed like act() (float32
        rows, then float64), so the leaves match the 1-ply evaluation exactly."""
        if self.q_mode or self.search_depth not in (1, 2):
            raise ValueError("search_depth 1 (2-ply) or 2 (3-ply expectimax) needs ntuple_value='afterstate'")
        boards, gains = afterstates(exponents)
        return gains[legal] + self.config.gamma * self.spawn_expectation(boards[legal], self.search_depth - 1)

    def spawn_expectation(self, boards, depth):
        """Afterstates (M, 16) -> expected value over every tile spawn (a 2 or a 4 in each empty cell, equally likely
        cells) of the best next move. That move is worth gain + gamma V(afterstate) at depth 0, and
        gain + gamma (this expectation one layer deeper) otherwise."""
        owner, cell = np.nonzero(boards == 0)
        empty = np.bincount(owner, minlength=len(boards))
        children = np.concatenate([boards[owner], boards[owner]])  # every 2-spawn, then every 4-spawn
        children[np.arange(len(owner)), cell] = 1
        children[len(owner) + np.arange(len(owner)), cell] = 2
        weights = np.concatenate([0.9 / empty[owner], 0.1 / empty[owner]])
        afters, child_gains, _, moved = batch_moves(children.reshape(-1, 4, 4))
        values = np.full(moved.shape, -np.inf)
        if moved.any():  # near the end every spawned board may be stuck
            following = afters[moved].reshape(-1, 16)
            if depth == 0:
                index = self.network.indices_of(following.astype(np.int64))
                later = self.network.lut[index].sum(axis=1).astype(np.float64)
            else:
                later = self.spawn_expectation(following, depth - 1)
            values[moved] = child_gains[moved] + self.config.gamma * later
        best = np.where(moved.any(axis=1), values.max(axis=1), 0.0)  # no legal move: the game ends there
        return np.bincount(np.concatenate([owner, owner]), weights=weights * best, minlength=len(boards))

    def epsilon(self):
        c = self.config
        return c.epsilon_start + min(self.env_steps / c.epsilon_decay_steps, 1.0) * (c.epsilon_end - c.epsilon_start)

    def q_values(self, weights, index):
        """(boards, features) state indices -> (boards, 4) Q-values."""
        return np.stack([weights[index + self.action_offset[:, a]].sum(axis=1, dtype=np.float64) for a in range(4)],
                        axis=1)

    def target_weights(self):
        """The synced copy for ntuple_target, made from the weights when training first needs it. Before the first
        update the weights are still the initial ones, so this equals a copy made in __init__; evaluation never
        builds it, and checkpoints do not store it (training continued from a checkpoint starts from a new copy)."""
        if self.target is None:
            self.target = self.network.lut.copy()
        return self.target

    def next_start(self):
        """Board to continue from after the episode that just ended (restart), or None for a new game."""
        board, self.start_board = self.start_board, None
        return board

    # ----- experience -------------------------------------------------------------------------------
    def observe(self, transition):
        self.pending = transition
        self.env_steps += 1

    def learn(self):
        t, self.pending = self.pending, None
        if t is None:
            return {}
        if self.collector is not None:  # before learning: a restart may cut self.history when the segment ends
            self.collector.observe(t, self.env_steps, self.history)
        return self.learn_step(t)

    def afterstate_index(self, t):
        """Weight indices of the transition's afterstate, taken from act() when it chose this move."""
        chosen = self.chosen
        if chosen is not None and chosen[1] == t.action and np.array_equal(chosen[0], t.state):
            return chosen[2]
        return self.network.indices(move_board(t.state, t.action)[0])

    def best_next(self, t, weights):
        """max over legal moves a of [score gain + gamma W(afterstate(s, a))] for the transition's state."""
        chosen = self.chosen
        if chosen is not None and chosen[1] == t.action and np.array_equal(chosen[0], t.state):
            gains, index = chosen[3], chosen[4]
        else:
            legal = np.flatnonzero(t.action_mask)
            boards, gains = afterstates(self.network.exponents(t.state))
            gains, index = gains[legal], self.network.indices_of(boards[legal])
        return float(np.max(gains + self.config.gamma * weights[index].sum(axis=1, dtype=np.float64)))

    # ----- online learning --------------------------------------------------------------------------
    def learn_online(self, t):
        """V(s'_prev) <- r + gamma V(s'): the reward of this move closes the previous afterstate."""
        index = self.afterstate_index(t)
        if self.previous is not None:
            if not self.config.ntuple_target:
                target = t.reward + self.config.gamma * float(self.network.lut[index].sum())
            else:  # bootstrap from the synced copy, at its own best move
                target = self.best_next(t, self.target_weights())
            self.update_weights(self.previous, target)
        self.previous = index
        if t.terminated:
            self.update_weights(index, 0.0)
        if not (t.terminated or t.truncated):
            return {}
        # A truncated tail has no target yet, so its last afterstate is left unchanged.
        self.previous = None
        return self.episode_metrics()

    def learn_online_q(self, t):
        """Q(s, a) <- r + gamma max_a' Q(s', a'); the target is r alone at a natural game end."""
        chosen = self.chosen
        if chosen is not None and chosen[1] == t.action and np.array_equal(chosen[0], t.state):
            state_index = chosen[2]
        else:
            state_index = self.network.indices(t.state)
        target = t.reward
        if not t.terminated:
            weights = self.target_weights() if self.config.ntuple_target else self.network.lut
            q = self.q_values(weights, self.network.indices(t.next_state)[None])[0]
            target += self.config.gamma * float(q[np.flatnonzero(t.next_action_mask)].max())
        self.update_weights(state_index + self.action_offset[:, t.action], target)
        return self.episode_metrics() if t.terminated or t.truncated else {}

    # ----- backward learning (btc, btd) and restart -------------------------------------------------
    def learn_backward(self, t):
        """The weights stay fixed during a game. When it ends, its afterstates are updated from the last to the
        first, so each target r + V(s'_next) uses the value just updated and the game end reaches the first move."""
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

    def learn_restart(self, t):
        """When a game ends naturally, play again from the board in the middle of the segment that just ended,
        and repeat from the middle of each new segment while more than L = ntuple_restart moves follow it.
        Each segment is learned backward as soon as it ends, together with the afterstate just before its first
        board (kept from the earlier segment). A game cut by the step budget is not restarted."""
        self.history.append((t.state, self.afterstate_index(t), t.reward))
        if not (t.terminated or t.truncated):
            return {}
        start = self.segment_start
        self.backward_update([(index, reward) for _, index, reward in self.history[max(start - 1, 0):]],
                             t.terminated)
        return {**self.episode_metrics(), **self.restart_segment(t)}

    def learn_forward_restart(self, t):
        """Restart for the other learners: they learn as usual; only the next start position is chosen here."""
        self.history.append((t.state, None, None))
        metrics = self.forward_learn(t)
        if not (t.terminated or t.truncated):
            return metrics
        return {**metrics, **self.restart_segment(t)}

    def restart_segment(self, t):
        """After a segment ends: hand out the board in its middle while more than L moves followed it."""
        start, depth, end = self.segment_start, self.depth, len(self.history)
        middle = (start + end) // 2
        if t.terminated and end - middle > self.config.ntuple_restart and depth < RESTART_CAP:
            self.start_board = self.history[middle][0].copy()
            del self.history[middle:]
            self.segment_start, self.depth = middle, depth + 1
        else:
            self.history, self.segment_start, self.depth, self.start_board = [], 0, 0, None
        return {"segment_depth": depth, "segment_start": start, "segment_moves": end - start}

    # ----- replay -----------------------------------------------------------------------------------
    def new_buffer(self, capacity):
        boards = {"state": (capacity, 16)} if self.q_mode else {"after": (capacity, 16), "next_after": (capacity, 4, 16)}
        buffer = {name: np.zeros(shape, np.uint8) for name, shape in boards.items()}
        buffer.update(action=np.zeros(capacity, np.int64), reward=np.zeros(capacity), next_state=np.zeros((capacity, 16), np.uint8),
                      next_gain=np.zeros((capacity, 4)), next_mask=np.zeros((capacity, 4), bool),
                      terminal=np.zeros(capacity, bool))
        return buffer

    def store(self, t):
        b, i = self.buffer, self.position
        next_exponents = self.network.exponents(t.next_state)
        if self.q_mode:
            b["state"][i] = self.network.exponents(t.state)
        else:
            b["after"][i] = self.network.exponents(move_board(t.state, t.action)[0])
            b["next_after"][i], b["next_gain"][i] = afterstates(next_exponents)
        b["action"][i], b["reward"][i], b["next_state"][i] = t.action, t.reward, next_exponents
        b["next_mask"][i], b["terminal"][i] = t.next_action_mask, t.terminated
        self.position = (i + 1) % len(b["action"])
        self.size = min(self.size + 1, len(b["action"]))

    def learn_replay(self, t):
        c = self.config
        self.store(t)
        if self.env_steps >= c.learning_starts and self.size >= c.batch_size and self.env_steps % c.train_every == 0:
            rows = self.rng.integers(0, self.size, c.batch_size)
            b = {name: values[rows] for name, values in self.buffer.items()}
            weights = self.target_weights() if self.config.ntuple_target else self.network.lut
            if self.q_mode:
                q = self.q_values(weights, self.network.indices_of(b["next_state"].astype(np.int64)))
                best = np.where(b["next_mask"], q, -np.inf).max(axis=1)
                targets = b["reward"] + c.gamma * np.where(b["terminal"], 0.0, best)
                index = self.network.indices_of(b["state"].astype(np.int64)) + self.action_offset[:, b["action"]].T
            else:
                n = len(b["terminal"])
                after = self.network.indices_of(b["next_after"].reshape(-1, 16).astype(np.int64))
                values = b["next_gain"] + c.gamma * weights[after].sum(axis=1, dtype=np.float64).reshape(n, 4)
                best = np.where(b["next_mask"], values, -np.inf).max(axis=1)
                targets = np.where(b["terminal"], 0.0, best)  # select 0, never multiply -inf
                index = self.network.indices_of(b["after"].astype(np.int64))
            self.update_batch(index, targets)
        return self.episode_metrics() if t.terminated or t.truncated else {}

    # ----- weight updates ---------------------------------------------------------------------------
    def update_td(self, index, target):
        """Move V (or Q), given by its weight indices, toward the target."""
        error = target - float(self.network.lut[index].sum())
        # add.at also counts an entry twice when two symmetric placements read the same weight.
        np.add.at(self.network.lut, index, self.step_size * error)
        self.errors.append(error)
        self.count_update()

    def update_batch(self, index, targets):
        """Minibatch: all errors first, then the steps together."""
        errors = targets - self.network.lut[index].sum(axis=1, dtype=np.float64)
        if not np.all(np.isfinite(errors)):
            raise FloatingPointError("n-tuple TD error is not finite; lower learning_rate")
        np.add.at(self.network.lut, index, (self.step_size * errors)[:, None].astype(self.network.lut.dtype))
        self.errors.extend(errors.tolist())
        self.count_update()

    def count_update(self):
        self.updates += 1
        if self.config.ntuple_target and self.updates % self.config.target_update_every == 0:
            self.target_weights()[:] = self.network.lut

    def update_tc(self, index, target):
        """Temporal coherence: the step of each weight is scaled by |E| / A, the agreement of its past errors.
        Untouched weights start at the full step, like TD(0); errors of opposite sign slow them down."""
        if self.coherence is None:
            self.coherence = self.restore_coherence()
        net, total = self.coherence
        error = target - float(self.network.lut[index].sum())
        seen = total[index]
        rate = np.divide(np.abs(net[index]), seen, out=np.ones_like(seen), where=seen > 0)
        np.add.at(self.network.lut, index, self.step_size * rate * error)
        np.add.at(net, index, error)
        np.add.at(total, index, abs(error))
        self.errors.append(error)
        self.updates += 1

    def restore_coherence(self):
        if self.coherence_file is not None and self.coherence_file.exists():
            with np.load(self.coherence_file) as saved:
                if int(saved["env_steps"]) == self.loaded_steps:
                    return (saved["net"].astype(self.coherence_dtype, copy=False),
                            saved["total"].astype(self.coherence_dtype, copy=False))
            warnings.warn(f"{self.coherence_file} belongs to another checkpoint; coherence statistics restart")
        lut = self.network.lut
        return np.zeros_like(lut, dtype=self.coherence_dtype), np.zeros_like(lut, dtype=self.coherence_dtype)

    def episode_metrics(self):
        errors, self.errors = np.array(self.errors), []
        return {"loss": float(np.mean(errors ** 2)) if len(errors) else 0.0,
                "mean_abs_td": float(np.mean(np.abs(errors))) if len(errors) else 0.0,
                "updates": self.updates}

    # ----- checkpoints ------------------------------------------------------------------------------
    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"format_version": 1, "environment": ENVIRONMENT_ID, "config": self.config.to_dict(),
                   "lut": torch.from_numpy(self.network.lut), "env_steps": self.env_steps, "updates": self.updates}
        temporary = path.with_suffix(path.suffix + ".tmp")
        torch.save(payload, temporary)
        temporary.replace(path)
        if self.coherence is not None:
            temporary = path.with_name("tc_state.tmp")
            with temporary.open("wb") as f:
                np.savez(f, net=self.coherence[0], total=self.coherence[1], env_steps=self.env_steps)
            temporary.replace(path.with_name("tc_state.npz"))
        if self.collector is not None:
            self.collector.save(path, self.env_steps)

    def load(self, path):
        dtype, self.network.lut, self.target = self.network.lut.dtype, None, None  # free the empty tables first
        payload = read_checkpoint(path)
        self.network.lut = payload["lut"].numpy().reshape(-1).astype(dtype, copy=False)
        self.env_steps = payload["env_steps"]
        self.updates = payload["updates"]
        self.coherence, self.coherence_file = None, Path(path).with_name("tc_state.npz")
        self.loaded_steps = self.env_steps
        if self.collector is not None:
            self.collector.restore(Path(path).with_name("boards.npz"), self.env_steps)
        return self
