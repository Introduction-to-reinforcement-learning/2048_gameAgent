"""Afterstate value learning with a neural value network (algorithm='afterstate').

V(afterstate) is learned with any registered network (config.network: cnn, mlp, deep_cnn) and the DQN
machinery of the template (replay, target network, epsilon, Huber loss), plus:

1. n-step afterstate TD target (config.n_step; n_step=1 is one-step afterstate TD(0))
2. 8-fold board symmetry augmentation of training inputs (config.symmetry_augment)
3. Fast batched moves (boardops.batch_moves), plus a NumPy ring-buffer replay
4. Optional depth-1 expectimax at evaluation time (agent.search_depth = 1; not a config setting, since search is
   a way to evaluate a trained model, not part of the model); training always uses 1-ply action selection

One 2048 step:  state --(move a, deterministic, reward r)--> afterstate --(random tile)--> next state

Action selection (1-ply):
    a* = argmax_{legal a} [ r(s, a) + gamma * V(afterstate(s, a)) ]

n-step target for the afterstate s'_t (rewards r_{t+k} are those of the moves actually taken):
    y = r_{t+1} + gamma r_{t+2} + ... + gamma^(n-2) r_{t+n-1}
        + gamma^(n-1) * max_{legal a} [ r(s_{t+n}, a) + gamma * V_target(afterstate(s_{t+n}, a)) ]
    The bootstrap term is 0 when s_{t+n} is a natural terminal state. When the episode ends
    earlier, the sum stops at the last move. Budget truncation is not terminal: it bootstraps.
    With n = 1 this is one-step afterstate TD(0).

Caveat: with epsilon > 0, n > 1 uses exploratory moves inside the n-step sum without
importance-sampling correction (slightly biased toward the behaviour policy). Keep epsilon small.

Rewards for candidate moves follow rewards.compute_reward(state, afterstate, info, config) with
info = {'score_delta', 'merges'}. For reward='score' this is
identical to the trainer's reward; for 'merge_bonus' the max-tile bonus is measured before the
new tile spawns.

Training:   python train.py --config configs/as_dcnn4_n3_augr.json
Evaluation: python evaluate.py --checkpoint outputs/as_dcnn4_n3_augr/final.pt
"""
from collections import deque
from copy import deepcopy
import numpy as np
import torch
from torch.nn import functional as F
from agents.base_agent import ActionResult, TorchAgent
from models import build_model
from rewards import compute_reward
from boardops import SYMMETRIES, batch_moves, line_table, to_exponents, to_values

def candidate_rewards(config, exps, gains, merges, afters):
    """Training reward of every candidate move, shape (N, 4), via rewards.compute_reward."""
    if config.reward == "score":
        return (gains.astype(np.float64) * config.reward_scale).astype(np.float32)
    out = np.zeros(gains.shape, dtype=np.float32)
    states, after_values = to_values(exps), to_values(afters)
    for i in range(len(exps)):
        for a in range(4):
            info = {"score_delta": int(gains[i, a]), "merges": int(merges[i, a])}
            out[i, a] = compute_reward(states[i], after_values[i, a], info, config)
    return out




class AfterstateAgent(TorchAgent):
    def __init__(self, config):
        super().__init__(config)
        # Value network V(afterstate): any registered network with a single output.
        self.model = build_model(config, output_dim=1).to(self.device)
        self.target_model = deepcopy(self.model).eval()
        self.target_model.requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=config.learning_rate)
        self.search_depth = 0  # 1: depth-1 expectimax when not training (set on a loaded agent)
        self.replay_rng = np.random.default_rng(config.seed + 2)
        line_table()
        capacity = config.replay_capacity
        self.buffer = {
            "after": np.zeros((capacity, 16), dtype=np.uint8),
            "ret": np.zeros(capacity, dtype=np.float32),
            "disc": np.zeros(capacity, dtype=np.float32),
            "boot_after": np.zeros((capacity, 4, 16), dtype=np.uint8),
            "boot_reward": np.zeros((capacity, 4), dtype=np.float32),
            "boot_mask": np.zeros((capacity, 4), dtype=bool),
            "boot_terminal": np.zeros(capacity, dtype=bool),
        }
        self.size = 0
        self.position = 0
        self.pending = deque()

    # ----- encoding and value helpers -------------------------------------------------------
    def encode_exponents(self, exps):
        """(M, 16) or (M, 4, 4) exponents -> network input, identical to encoders.encode_state."""
        exps = np.asarray(exps, dtype=np.uint8).reshape(-1, 16)
        if self.config.encoding == "one_hot":
            if exps.size and int(exps.max()) >= self.config.channels:
                raise ValueError(f"Tile exceeds encoding range; increase channels "
                                 f"(currently {self.config.channels})")
            indices = torch.as_tensor(exps, device=self.device).long()
            encoded = F.one_hot(indices, self.config.channels).permute(0, 2, 1)
            return encoded.reshape(-1, self.config.channels, 4, 4).float().contiguous()
        if self.config.encoding == "log2":
            return (torch.as_tensor(exps, device=self.device).float() / 32.0).view(-1, 1, 4, 4)
        raise ValueError(f"Unknown encoding: {self.config.encoding}")

    def encode_batch(self, states):
        return self.encode_exponents(to_exponents(np.stack([np.asarray(s) for s in states])))

    def values(self, model, exps):
        """V for (M, 16) exponent boards, returned as a NumPy array of shape (M,)."""
        if len(exps) == 0:
            return np.zeros(0, dtype=np.float32)
        return model(self.encode_exponents(exps)).view(-1).float().cpu().numpy()

    def move_rewards(self, exps, gains, merges, afters):
        """Training reward of each candidate move, shape (N, 4)."""
        return candidate_rewards(self.config, exps, gains, merges, afters)

    def epsilon(self):
        fraction = min(self.env_steps / self.config.epsilon_decay_steps, 1.0)
        return self.config.epsilon_start + fraction * (
            self.config.epsilon_end - self.config.epsilon_start)

    # ----- action selection -----------------------------------------------------------------
    def greedy_scores(self, state_exps, mask):
        """r + gamma * V(afterstate) for each move of one board; illegal moves are -inf."""
        afters, gains, merges, _ = batch_moves(state_exps[None])
        rewards = self.move_rewards(state_exps[None], gains, merges, afters)[0]
        legal = np.flatnonzero(mask)
        scores = np.full(4, -np.inf)
        scores[legal] = rewards[legal] + self.config.gamma * self.values(
            self.model, afters[0, legal].reshape(-1, 16))
        return scores

    def expectimax_scores(self, state_exps, mask):
        """Depth-1 expectimax: move -> every tile spawn (2: 0.9, 4: 0.1) -> best next move -> V.

        score(a) = r(s, a) + gamma * E_spawn[ max_{a'} ( r(s'', a') + gamma * V(after(s'', a')) ) ]
        A spawned board with no legal move contributes 0, matching the TD target.
        """
        afters, gains, merges, _ = batch_moves(state_exps[None])
        rewards = self.move_rewards(state_exps[None], gains, merges, afters)[0]
        legal = np.flatnonzero(mask)
        children, probabilities, owners = [], [], []
        for action in legal:
            board = afters[0, action].reshape(16)
            empty = np.flatnonzero(board == 0)
            for cell in empty:
                for exponent, p in ((1, 0.9), (2, 0.1)):
                    child = board.copy()
                    child[cell] = exponent
                    children.append(child)
                    probabilities.append(p / len(empty))
                    owners.append(action)
        children = np.stack(children).reshape(-1, 4, 4)
        c_afters, c_gains, c_merges, c_legal = batch_moves(children)
        c_rewards = self.move_rewards(children, c_gains, c_merges, c_afters)
        best = np.full(c_legal.shape, -np.inf)
        best[c_legal] = c_rewards[c_legal] + self.config.gamma * self.values(
            self.model, c_afters[c_legal].reshape(-1, 16))
        child_values = np.where(c_legal.any(axis=1), best.max(axis=1), 0.0)
        expected = np.bincount(owners, weights=np.asarray(probabilities) * child_values,
                               minlength=4)
        scores = np.full(4, -np.inf)
        scores[legal] = rewards[legal] + self.config.gamma * expected[legal]
        return scores

    @torch.no_grad()
    def act(self, state, action_mask, training=False):
        mask = self.check_mask(action_mask)
        if training and self.rng.random() < self.epsilon():
            return ActionResult(int(self.rng.choice(np.flatnonzero(mask))))
        self.model.eval()
        exps = to_exponents(state)
        if not training and self.search_depth >= 1:
            scores = self.expectimax_scores(exps, mask)
        else:
            scores = self.greedy_scores(exps, mask)
        return ActionResult(int(np.argmax(scores)))

    # ----- experience and n-step bookkeeping ------------------------------------------------
    def _store(self, after, ret, disc, boot):
        i = self.position
        b = self.buffer
        b["after"][i] = after
        b["ret"][i] = ret
        b["disc"][i] = disc
        b["boot_after"][i], b["boot_reward"][i], b["boot_mask"][i], b["boot_terminal"][i] = boot
        self.position = (self.position + 1) % self.config.replay_capacity
        self.size = min(self.size + 1, self.config.replay_capacity)

    def _emit_oldest(self):
        """Store the oldest pending afterstate with the newest entry's state as bootstrap."""
        first, last = self.pending[0], self.pending[-1]
        ret, discount = 0.0, 1.0
        for entry in list(self.pending)[1:]:
            ret += discount * entry["reward"]
            discount *= self.config.gamma
        self._store(first["after"], ret, discount, last["boot"])
        self.pending.popleft()

    def observe(self, transition):
        exps = to_exponents(transition.state)
        afters, _, _, _ = batch_moves(exps[None])
        next_exps = to_exponents(transition.next_state)[None]
        n_afters, n_gains, n_merges, _ = batch_moves(next_exps)
        n_rewards = self.move_rewards(next_exps, n_gains, n_merges, n_afters)[0]
        boot = (n_afters[0].reshape(4, 16), n_rewards,
                np.asarray(transition.next_action_mask, dtype=bool).copy(),
                bool(transition.terminated))
        self.pending.append({"after": afters[0, transition.action].reshape(16).copy(),
                             "reward": float(transition.reward), "boot": boot})
        self.env_steps += 1
        if len(self.pending) == self.config.n_step:
            self._emit_oldest()
        if transition.terminated or transition.truncated:
            while self.pending:
                self._emit_oldest()

    # ----- learning -------------------------------------------------------------------------
    @torch.no_grad()
    def compute_targets(self, indices):
        b = self.buffer
        terminal = torch.as_tensor(b["boot_terminal"][indices], device=self.device)
        masks = torch.as_tensor(b["boot_mask"][indices], device=self.device)
        if torch.any((~terminal) & (~masks.any(dim=1))):
            raise ValueError("Nonterminal samples must have a legal next action")
        batch = len(indices)
        values = self.target_model(self.encode_exponents(
            b["boot_after"][indices].reshape(-1, 16))).view(batch, 4)
        rewards = torch.as_tensor(b["boot_reward"][indices], device=self.device)
        q = (rewards + self.config.gamma * values).masked_fill(~masks, -torch.inf)
        best = q.max(dim=1).values
        # Terminal rows are all -inf; select 0 instead of multiplying (0 * -inf = NaN).
        best = torch.where(terminal, torch.zeros_like(best), best)
        ret = torch.as_tensor(b["ret"][indices], device=self.device)
        disc = torch.as_tensor(b["disc"][indices], device=self.device)
        return ret + disc * best

    def augment(self, afters):
        mode = self.config.symmetry_augment
        if mode == "random":
            choice = self.replay_rng.integers(0, 8, len(afters))
            return np.take_along_axis(afters, SYMMETRIES[choice], axis=1), 1
        if mode == "all":
            return afters[:, SYMMETRIES].reshape(-1, 16), 8
        return afters, 1

    def compute_loss(self, predictions, targets):
        return F.smooth_l1_loss(predictions, targets)

    def learn(self):
        c = self.config
        if (self.env_steps < c.learning_starts or self.size < c.batch_size
                or self.env_steps % c.train_every != 0):
            return {}
        indices = self.replay_rng.integers(0, self.size, c.batch_size)
        targets = self.compute_targets(indices)
        inputs, copies = self.augment(self.buffer["after"][indices])
        if copies > 1:
            targets = targets.repeat_interleave(copies)
        self.model.train()
        predictions = self.model(self.encode_exponents(inputs)).view(-1)
        loss = self.compute_loss(predictions, targets)
        if not torch.isfinite(loss):
            raise FloatingPointError("Afterstate TD loss is not finite; check reward_scale and gamma")
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), c.grad_clip)
        self.optimizer.step()
        self.updates += 1
        if self.updates % c.target_update_every == 0:
            self.target_model.load_state_dict(self.model.state_dict())
        return {"loss": float(loss.item()), "epsilon": self.epsilon(), "updates": self.updates,
                "mean_value": float(predictions.mean().item()),
                "mean_target": float(targets.mean().item()), "replay_size": self.size}
