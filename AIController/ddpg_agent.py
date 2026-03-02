import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque

STATE_SIZE = 8
ACTION_SIZE = 1  # battery_fraction in [-1, 1]


class Actor(nn.Module):
    """Maps state -> 1 continuous action (tanh output in [-1, 1])."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(STATE_SIZE, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, ACTION_SIZE),
            nn.Tanh(),
        )

    def forward(self, state):
        return self.net(state)


class Critic(nn.Module):
    """Maps (state, action) -> single Q-value."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(STATE_SIZE + ACTION_SIZE, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
        )

    def forward(self, state, action):
        x = torch.cat([state, action], dim=1)
        return self.net(x)


class ReplayMemory:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states, dtype=np.float32),
            np.array(actions, dtype=np.float32),
            np.array(rewards, dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(dones, dtype=np.float32),
        )

    def __len__(self):
        return len(self.buffer)


def scale_action(raw_action):
    """Convert tanh [-1,1] to battery command [-20, +20] kW.
    Positive = charge, Negative = discharge.
    """
    return float(raw_action[0]) * 20.0


class DDPGAgent:
    def __init__(
        self,
        actor_lr=3e-4,
        critic_lr=1e-3,
        gamma=0.999,
        tau=0.005,
        batch_size=256,
        buffer_size=300_000,
        learn_after=1000,
        noise_start=0.3,
        noise_end=0.05,
        noise_decay=0.99997,
        actor_update_freq=1,
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Online networks
        self.actor = Actor().to(self.device)
        self.critic = Critic().to(self.device)

        # Target networks (soft updated)
        self.actor_target = Actor().to(self.device)
        self.critic_target = Critic().to(self.device)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.critic_target.load_state_dict(self.critic.state_dict())

        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=critic_lr)

        self.memory = ReplayMemory(buffer_size)
        self.gamma = gamma
        self.tau = tau
        self.batch_size = batch_size
        self.learn_after = learn_after

        self.noise_scale = noise_start
        self.noise_end = noise_end
        self.noise_decay = noise_decay

        self.actor_update_freq = actor_update_freq
        self.learn_steps = 0

        self.total_steps = 0

    def select_action(self, state, explore=True):
        """Select action. Returns raw [-1,1] action array."""
        with torch.no_grad():
            state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            action = self.actor(state_t).cpu().numpy()[0]

        if explore:
            noise = np.random.normal(0, self.noise_scale, size=ACTION_SIZE)
            action = np.clip(action + noise, -1.0, 1.0)

        return action

    def step(self, state, action, reward, next_state, done, critic_only=False):
        """Store transition, learn if ready."""
        self.memory.push(state, action, reward, next_state, done)
        self.total_steps += 1

        actor_loss = None
        critic_loss = None

        if len(self.memory) >= self.learn_after:
            critic_loss, actor_loss = self._learn(critic_only=critic_only)

        self.noise_scale = max(self.noise_end, self.noise_scale * self.noise_decay)
        return critic_loss, actor_loss

    def _learn(self, critic_only=False):
        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)

        states_t = torch.FloatTensor(states).to(self.device)
        actions_t = torch.FloatTensor(actions).to(self.device)
        rewards_t = torch.FloatTensor(rewards).unsqueeze(1).to(self.device)
        next_states_t = torch.FloatTensor(next_states).to(self.device)
        dones_t = torch.FloatTensor(dones).unsqueeze(1).to(self.device)

        if actions_t.dim() == 1:
            actions_t = actions_t.unsqueeze(1)

        # --- Critic loss ---
        with torch.no_grad():
            next_actions = self.actor_target(next_states_t)
            target_q = self.critic_target(next_states_t, next_actions)
            y = rewards_t + self.gamma * target_q * (1 - dones_t)

        current_q = self.critic(states_t, actions_t)
        critic_loss = nn.functional.mse_loss(current_q, y)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), 10.0)
        self.critic_optimizer.step()

        self.learn_steps += 1
        actor_loss_val = 0.0

        # Delayed actor update: only every actor_update_freq steps
        update_actor = (not critic_only and
                        self.learn_steps % self.actor_update_freq == 0)

        if update_actor:
            predicted_actions = self.actor(states_t)
            actor_loss = -self.critic(states_t, predicted_actions).mean()

            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), 10.0)
            self.actor_optimizer.step()
            actor_loss_val = actor_loss.item()

            # Only soft-update targets when actor is updated
            self._soft_update(self.actor, self.actor_target)

        self._soft_update(self.critic, self.critic_target)

        return critic_loss.item(), actor_loss_val

    def _soft_update(self, source, target):
        for sp, tp in zip(source.parameters(), target.parameters()):
            tp.data.copy_(self.tau * sp.data + (1.0 - self.tau) * tp.data)

    def save(self, path):
        torch.save({
            'actor': self.actor.state_dict(),
            'critic': self.critic.state_dict(),
        }, path)

    def load(self, path):
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        self.actor.load_state_dict(checkpoint['actor'])
        self.critic.load_state_dict(checkpoint['critic'])
        self.actor_target.load_state_dict(checkpoint['actor'])
        self.critic_target.load_state_dict(checkpoint['critic'])
        self.actor.eval()
