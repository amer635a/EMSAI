import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque

STATE_SIZE = 13
ACTION_SIZE = 1  # battery_fraction in [-1, 1]


class Actor(nn.Module):
    """Maps state -> 1 continuous action (tanh output in [-1, 1])."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(STATE_SIZE, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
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
            nn.Linear(STATE_SIZE + ACTION_SIZE, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
        )

    def forward(self, state, action):
        x = torch.cat([state, action], dim=1)
        return self.net(x)


class TwinCritic(nn.Module):
    """TD3-style twin critics — take the minimum to prevent overestimation."""
    def __init__(self):
        super().__init__()
        self.q1 = nn.Sequential(
            nn.Linear(STATE_SIZE + ACTION_SIZE, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
        )
        self.q2 = nn.Sequential(
            nn.Linear(STATE_SIZE + ACTION_SIZE, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
        )

    def forward(self, state, action):
        x = torch.cat([state, action], dim=1)
        return self.q1(x), self.q2(x)

    def q1_only(self, state, action):
        x = torch.cat([state, action], dim=1)
        return self.q1(x)


class ReplayMemory:
    """Pre-allocated numpy replay buffer — much faster sampling than deque."""
    def __init__(self, capacity):
        self.capacity = capacity
        self.states = np.zeros((capacity, STATE_SIZE), dtype=np.float32)
        self.actions = np.zeros((capacity, ACTION_SIZE), dtype=np.float32)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_states = np.zeros((capacity, STATE_SIZE), dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.pos = 0
        self.size = 0

    def push(self, state, action, reward, next_state, done):
        idx = self.pos % self.capacity
        self.states[idx] = state
        self.actions[idx] = action
        self.rewards[idx] = reward
        self.next_states[idx] = next_state
        self.dones[idx] = done
        self.pos += 1
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        indices = np.random.randint(0, self.size, size=batch_size)
        return (
            self.states[indices],
            self.actions[indices],
            self.rewards[indices],
            self.next_states[indices],
            self.dones[indices],
        )

    def __len__(self):
        return self.size


def scale_action(raw_action, max_charge_kw=25.0, max_discharge_kw=25.0):
    """Convert tanh [-1,1] to battery command kW.
    Positive = charge (scaled by max_charge), Negative = discharge (scaled by max_discharge).
    """
    a = float(raw_action[0])
    if a >= 0:
        return a * max_charge_kw
    else:
        return a * max_discharge_kw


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

        # Pre-allocated tensor for select_action (avoids per-step allocation)
        self._state_buffer = torch.zeros(1, STATE_SIZE, device=self.device)

        # BC regularization: frozen copy of BC actor
        self.bc_actor = None
        self.bc_lambda = 0.0

    def set_bc_regularization(self, bc_lambda=1.0):
        """Freeze current actor as BC reference for regularized RL updates."""
        self.bc_actor = Actor().to(self.device)
        self.bc_actor.load_state_dict(self.actor.state_dict())
        self.bc_actor.eval()
        for p in self.bc_actor.parameters():
            p.requires_grad = False
        self.bc_lambda = bc_lambda

    def select_action(self, state, explore=True):
        """Select action. Returns raw [-1,1] action array."""
        with torch.no_grad():
            self._state_buffer[0] = torch.as_tensor(state, device=self.device)
            action = self.actor(self._state_buffer).cpu().numpy()[0]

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
            q_loss = -self.critic(states_t, predicted_actions).mean()

            # BC regularization: penalize deviation from frozen BC actor
            if self.bc_actor is not None and self.bc_lambda > 0:
                with torch.no_grad():
                    bc_actions = self.bc_actor(states_t)
                bc_loss = nn.functional.mse_loss(predicted_actions, bc_actions)
                actor_loss = q_loss + self.bc_lambda * bc_loss
            else:
                actor_loss = q_loss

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
        if 'critic' in checkpoint:
            try:
                self.critic.load_state_dict(checkpoint['critic'])
                self.critic_target.load_state_dict(checkpoint['critic'])
            except RuntimeError:
                pass  # Critic architecture mismatch (e.g. TD3 TwinCritic saved, DDPG Critic expected)
        self.actor_target.load_state_dict(checkpoint['actor'])
        self.actor.eval()


class TD3Agent:
    """Twin Delayed DDPG (TD3) — fixes DDPG overestimation + instability.

    Key improvements over DDPG:
      1. Twin critics: take min(Q1, Q2) to prevent overestimation
      2. Target policy smoothing: add noise to target actions
      3. Delayed actor updates: update actor less frequently than critics
    """
    def __init__(
        self,
        actor_lr=3e-4,
        critic_lr=1e-3,
        gamma=0.99,
        tau=0.005,
        batch_size=256,
        buffer_size=500_000,
        learn_after=1000,
        noise_start=0.1,
        noise_end=0.02,
        noise_decay=0.99998,
        actor_update_freq=2,
        target_noise=0.2,
        target_noise_clip=0.5,
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.actor = Actor().to(self.device)
        self.actor_target = Actor().to(self.device)
        self.actor_target.load_state_dict(self.actor.state_dict())

        self.critic = TwinCritic().to(self.device)
        self.critic_target = TwinCritic().to(self.device)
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
        self.target_noise = target_noise
        self.target_noise_clip = target_noise_clip
        self.learn_steps = 0
        self.total_steps = 0

        self._state_buffer = torch.zeros(1, STATE_SIZE, device=self.device)

        # BC regularization
        self.bc_actor = None
        self.bc_lambda = 0.0

    def set_bc_regularization(self, bc_lambda=1.0):
        self.bc_actor = Actor().to(self.device)
        self.bc_actor.load_state_dict(self.actor.state_dict())
        self.bc_actor.eval()
        for p in self.bc_actor.parameters():
            p.requires_grad = False
        self.bc_lambda = bc_lambda

    def select_action(self, state, explore=True):
        with torch.no_grad():
            self._state_buffer[0] = torch.as_tensor(state, device=self.device)
            action = self.actor(self._state_buffer).cpu().numpy()[0]
        if explore:
            noise = np.random.normal(0, self.noise_scale, size=ACTION_SIZE)
            action = np.clip(action + noise, -1.0, 1.0)
        return action

    def step(self, state, action, reward, next_state, done, critic_only=False):
        self.memory.push(state, action, reward, next_state, done)
        self.total_steps += 1

        critic_loss = None
        actor_loss = None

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

        # --- Twin Critic loss with target policy smoothing ---
        with torch.no_grad():
            # TD3: add clipped noise to target actions
            next_actions = self.actor_target(next_states_t)
            noise = torch.randn_like(next_actions) * self.target_noise
            noise = noise.clamp(-self.target_noise_clip, self.target_noise_clip)
            next_actions = (next_actions + noise).clamp(-1.0, 1.0)

            # Take minimum of twin critics
            target_q1, target_q2 = self.critic_target(next_states_t, next_actions)
            target_q = torch.min(target_q1, target_q2)
            y = rewards_t + self.gamma * target_q * (1 - dones_t)

        current_q1, current_q2 = self.critic(states_t, actions_t)
        critic_loss = nn.functional.mse_loss(current_q1, y) + nn.functional.mse_loss(current_q2, y)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), 10.0)
        self.critic_optimizer.step()

        self.learn_steps += 1
        actor_loss_val = 0.0

        # Delayed actor update
        update_actor = (not critic_only and
                        self.learn_steps % self.actor_update_freq == 0)

        if update_actor:
            predicted_actions = self.actor(states_t)
            q_loss = -self.critic.q1_only(states_t, predicted_actions).mean()

            if self.bc_actor is not None and self.bc_lambda > 0:
                with torch.no_grad():
                    bc_actions = self.bc_actor(states_t)
                bc_loss = nn.functional.mse_loss(predicted_actions, bc_actions)
                actor_loss = q_loss + self.bc_lambda * bc_loss
            else:
                actor_loss = q_loss

            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), 10.0)
            self.actor_optimizer.step()
            actor_loss_val = actor_loss.item()

            # Soft-update all targets
            self._soft_update(self.actor, self.actor_target)
            self._soft_update(self.critic, self.critic_target)
        else:
            # Still update critic target even when actor isn't updated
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
        self.actor_target.load_state_dict(checkpoint['actor'])
        # Load critic if compatible (TD3 twin vs DDPG single)
        if 'critic' in checkpoint:
            try:
                self.critic.load_state_dict(checkpoint['critic'])
                self.critic_target.load_state_dict(checkpoint['critic'])
            except RuntimeError:
                pass  # Critic architecture mismatch (loading DDPG into TD3)
        self.actor.eval()
