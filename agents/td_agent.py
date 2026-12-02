"""TD(0) afterstate value learning for 2048 (algorithm='td_afterstate').

One 2048 step has two parts:
    state --(chosen move, deterministic, reward r)--> afterstate --(random tile spawn)--> next state
The agent learns the value of the afterstate, V(afterstate), with a network that has one output.
Because the move part is known exactly (env.move_board), the agent can try all four moves and
pick the best one without a Q-network:

    act:     a* = argmax_{legal a} [ r(s, a) + gamma * V(afterstate(s, a)) ]

TD target for the afterstate reached at time t:
    next state is terminal:  y = 0
    otherwise:               y = max_{legal a'} [ r(s_{t+1}, a') + gamma * V_target(afterstate(s_{t+1}, a')) ]

The target network, replay buffer, epsilon schedule, and Huber loss reuse the DQN settings in
config (replay_capacity, batch_size, learning_starts, train_every, target_update_every, epsilon_*).
Rewards for candidate moves are computed by rewards.compute_reward(state, afterstate, info, config)
with info = {'score_delta', 'merges'}. Custom rewards that need the spawned tile are not supported.
Budget truncation is not a terminal state, so those samples still bootstrap.
"""
from copy import deepcopy
from dataclasses import dataclass
import numpy as np
import torch
from torch.nn import functional as F
from agents.base_agent import ActionResult, TorchAgent
from env import move_board
from models import build_model
from replay import ReplayBuffer
from rewards import compute_reward


@dataclass
class AfterstateSample:
    afterstate: np.ndarray        # (4,4) board right after the move, before the new tile
    next_afterstates: np.ndarray  # (4,4,4) afterstates of each move from the next state
    next_rewards: np.ndarray      # (4,) training reward of each move from the next state
    next_mask: np.ndarray         # (4,) legal moves in the next state
    terminated: bool


class TDAfterstateAgent(TorchAgent):
    def __init__(self, config):
        super().__init__(config)
        # Value network V(afterstate): same architecture choices as DQN, but one output.
        self.model = build_model(config, output_dim=1).to(self.device)
        self.target_model = deepcopy(self.model).eval()
        self.target_model.requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=config.learning_rate)
        self.replay = ReplayBuffer(config.replay_capacity, config.seed + 2)

    def epsilon(self):
        fraction = min(self.env_steps / self.config.epsilon_decay_steps, 1.0)
        return self.config.epsilon_start + fraction * (
            self.config.epsilon_end - self.config.epsilon_start)

    def encode_batch(self, states):
        """Same result as encoders.encode_state, but one_hot is vectorized because TD encodes
        five boards per sample (the afterstate and four next afterstates)."""
        if self.config.encoding != "one_hot":
            return super().encode_batch(states)
        boards = np.asarray(states, dtype=np.int64).reshape(-1, 4, 4)
        powers = np.zeros(boards.shape, dtype=np.int64)
        positive = boards > 0
        powers[positive] = np.log2(boards[positive]).astype(np.int64)
        if powers.max() >= self.config.channels:
            raise ValueError(f"Tile exceeds encoding range; increase channels "
                             f"(currently {self.config.channels})")
        indices = torch.as_tensor(powers, device=self.device)
        return F.one_hot(indices, self.config.channels).permute(0, 3, 1, 2).float().contiguous()

    def expand(self, board):
        """Afterstates and training rewards for all four moves. Illegal moves are masked later."""
        afterstates = np.zeros((4, 4, 4), dtype=np.int64)
        rewards = np.zeros(4, dtype=np.float32)
        for action in range(4):
            after, delta, merges = move_board(board, action)
            afterstates[action] = after
            rewards[action] = compute_reward(board, after, {"score_delta": delta, "merges": merges},
                                             self.config)
        return afterstates, rewards

    def action_values(self, model, afterstates, rewards, masks):
        """(B,4,4,4), (B,4), bool (B,4) -> r + gamma * V(afterstate), shape (B,4), illegal = -inf."""
        batch = len(afterstates)
        values = model(self.encode_batch(afterstates.reshape(batch * 4, 4, 4))).view(batch, 4)
        rewards = torch.as_tensor(rewards, dtype=torch.float32, device=self.device)
        masks = torch.as_tensor(masks, dtype=torch.bool, device=self.device)
        return (rewards + self.config.gamma * values).masked_fill(~masks, -torch.inf)

    @torch.no_grad()
    def act(self, state, action_mask, training=False):
        mask = self.check_mask(action_mask)
        if training and self.rng.random() < self.epsilon():
            return ActionResult(int(self.rng.choice(np.flatnonzero(mask))))
        afterstates, rewards = self.expand(state)
        self.model.eval()
        scores = self.action_values(self.model, afterstates[None], rewards[None], mask[None])[0]
        return ActionResult(int(scores.argmax().item()))

    def observe(self, transition):
        afterstate, _, _ = move_board(transition.state, transition.action)
        next_afterstates, next_rewards = self.expand(transition.next_state)
        self.replay.push(AfterstateSample(
            afterstate, next_afterstates, next_rewards,
            np.asarray(transition.next_action_mask, dtype=bool).copy(),
            bool(transition.terminated)))
        self.env_steps += 1

    @torch.no_grad()
    def compute_td_target(self, next_afterstates, next_rewards, next_masks, terminated):
        masks = torch.as_tensor(next_masks, dtype=torch.bool, device=self.device)
        if torch.any((~terminated) & (~masks.any(dim=1))):
            raise ValueError("Nonterminal samples must have a legal next action")
        best = self.action_values(self.target_model, next_afterstates, next_rewards,
                                  next_masks).max(dim=1).values
        # Terminal rows are all -inf; replace them with 0 instead of multiplying.
        return torch.where(terminated, torch.zeros_like(best), best)

    def compute_loss(self, predictions, targets):
        return F.smooth_l1_loss(predictions, targets)

    def learn(self):
        c = self.config
        if (self.env_steps < c.learning_starts or len(self.replay) < c.batch_size
                or self.env_steps % c.train_every != 0):
            return {}
        batch = self.replay.sample(c.batch_size)
        afterstates = np.stack([b.afterstate for b in batch])
        terminated = torch.tensor([b.terminated for b in batch], dtype=torch.bool,
                                  device=self.device)
        targets = self.compute_td_target(np.stack([b.next_afterstates for b in batch]),
                                         np.stack([b.next_rewards for b in batch]),
                                         np.stack([b.next_mask for b in batch]), terminated)
        self.model.train()
        predictions = self.model(self.encode_batch(afterstates)).squeeze(1)
        loss = self.compute_loss(predictions, targets)
        if not torch.isfinite(loss):
            raise FloatingPointError("TD loss is not finite; check rewards and target computation")
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), c.grad_clip)
        self.optimizer.step()
        self.updates += 1
        if self.updates % c.target_update_every == 0:
            self.target_model.load_state_dict(self.model.state_dict())
        return {"loss": float(loss.item()), "epsilon": self.epsilon(), "updates": self.updates,
                "mean_value": float(predictions.mean().item())}
