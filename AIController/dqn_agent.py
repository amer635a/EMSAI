import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque

from AIController.action_space import NUM_ACTIONS

STATE_SIZE = 7


class DuelingDQN(nn.Module):
    def __init__(self, state_size=STATE_SIZE, num_actions=NUM_ACTIONS):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(state_size, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
        )
        self.value_stream = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )
        self.advantage_stream = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, num_actions),
        )

    def forward(self, x):
        shared = self.shared(x)
        value = self.value_stream(shared)          # (batch, 1)
        advantage = self.advantage_stream(shared)  # (batch, 65)
        q = value + advantage - advantage.mean(dim=1, keepdim=True)
        return q


class ReplayMemory:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states),
            np.array(actions),
            np.array(rewards, dtype=np.float32),
            np.array(next_states),
            np.array(dones, dtype=np.float32),
        )

    def __len__(self):
        return len(self.buffer)


class DQNAgent:
    def __init__(
        self,
        lr=1e-3,
        gamma=0.95,
        batch_size=256,
        buffer_size=300_000,
        learn_after=2000,
        learn_every=4,
        target_update_every=500,
        grad_clip=10.0,
        epsilon_start=1.0,
        epsilon_end=0.01,
        epsilon_decay=0.99997,
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.online_net = DuelingDQN().to(self.device)
        self.target_net = DuelingDQN().to(self.device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.online_net.parameters(), lr=lr)
        self.loss_fn = nn.SmoothL1Loss()

        self.memory = ReplayMemory(buffer_size)
        self.gamma = gamma
        self.batch_size = batch_size
        self.learn_after = learn_after
        self.learn_every = learn_every
        self.target_update_every = target_update_every
        self.grad_clip = grad_clip

        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay

        self.total_steps = 0

    def select_action(self, state, explore=True):
        """Epsilon-greedy action selection."""
        if explore and random.random() < self.epsilon:
            return random.randrange(NUM_ACTIONS)

        with torch.no_grad():
            state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.online_net(state_t)
            return q_values.argmax(dim=1).item()

    def step(self, state, action, reward, next_state, done):
        """Store transition, learn if ready, update counters."""
        self.memory.push(state, action, reward, next_state, done)
        self.total_steps += 1

        loss = None
        if (
            len(self.memory) >= self.learn_after
            and self.total_steps % self.learn_every == 0
        ):
            loss = self._learn()

        if self.total_steps % self.target_update_every == 0:
            self.target_net.load_state_dict(self.online_net.state_dict())

        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

        return loss

    def _learn(self):
        states, actions, rewards, next_states, dones = self.memory.sample(
            self.batch_size
        )

        states_t = torch.FloatTensor(states).to(self.device)
        actions_t = torch.LongTensor(actions).to(self.device)
        rewards_t = torch.FloatTensor(rewards).to(self.device)
        next_states_t = torch.FloatTensor(next_states).to(self.device)
        dones_t = torch.FloatTensor(dones).to(self.device)

        # Current Q values
        q_values = self.online_net(states_t)
        q_selected = q_values.gather(1, actions_t.unsqueeze(1)).squeeze(1)

        # Double DQN: online selects, target evaluates
        with torch.no_grad():
            next_actions = self.online_net(next_states_t).argmax(dim=1)
            next_q = self.target_net(next_states_t)
            next_q_selected = next_q.gather(1, next_actions.unsqueeze(1)).squeeze(1)
            target = rewards_t + self.gamma * next_q_selected * (1 - dones_t)

        loss = self.loss_fn(q_selected, target)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online_net.parameters(), self.grad_clip)
        self.optimizer.step()

        return loss.item()

    def save(self, path):
        torch.save(self.online_net.state_dict(), path)

    def load(self, path):
        state_dict = torch.load(path, map_location=self.device, weights_only=True)
        self.online_net.load_state_dict(state_dict)
        self.target_net.load_state_dict(state_dict)
        self.online_net.eval()
