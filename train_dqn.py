"""
Offline DQN training for EMSAI controller.
Generates synthetic 24-hour sun/load profiles and trains the agent.

Usage: python train_dqn.py
"""

import math
import random
import numpy as np

from PvDevice.pv_device import PVDevice
from StorageDevice.storage_device import StorageDevice
from MeterDevice.meter_device import MeterDevice
from System.system import System

from AIController.dqn_agent import DQNAgent
from AIController.action_space import decode_action
from AIController.state import build_state, DT_SECONDS
from AIController.reward import compute_reward

# ── Config ──────────────────────────────────────────────
NUM_EPISODES = 5000
STEPS_PER_EPISODE = 96  # 24h at 15-min intervals
EVAL_EVERY = 50
EVAL_EPISODES = 20
SAVE_PATH = "model/ems_dqn.pth"
BEST_PATH = "model/ems_dqn_best.pth"


def make_system(soc_init):
    pv = PVDevice(pv_max_kw=200)
    storage = StorageDevice(
        capacity_kwh=100, soc_init=soc_init, soc_min=20, soc_max=90,
        max_charge_kw=20, max_discharge_kw=20
    )
    meter = MeterDevice()
    return System(pv, storage, meter)


def sun_profile(step, sun_peak):
    """Bell-curve sun: zero before 6am / after 6pm, peak at noon."""
    hour = step * 0.25
    if hour < 6 or hour > 18:
        return 0.0
    return sun_peak * math.sin(math.pi * (hour - 6) / 12)


def load_profile(step, load_base):
    """Residential load: base + morning bump + evening bump + noise."""
    hour = step * 0.25
    morning = 0.3 * load_base * math.exp(-((hour - 7.5) / 1.5) ** 2)
    evening = 0.5 * load_base * math.exp(-((hour - 19.0) / 2.0) ** 2)
    noise = random.uniform(-0.1, 0.1) * load_base
    return max(1.0, load_base + morning + evening + noise)


def run_episode(agent, export_limit, sun_peak, load_base, soc_init, train=True):
    """Run one 24h episode. Returns (total_reward, violation_count)."""
    system = make_system(soc_init)
    total_reward = 0.0
    violations = 0

    for step in range(STEPS_PER_EPISODE):
        sun = sun_profile(step, sun_peak)
        load = load_profile(step, load_base)

        state = build_state(sun, load, system.storage.soc, export_limit, system.storage)
        action = agent.select_action(state, explore=train)
        pv_limit, batt_cmd = decode_action(action)

        # Apply actions
        system.pv.update_sun(sun)
        system.pv.set_limit(pv_limit)
        system.storage.set_power(batt_cmd)
        system.set_load(load)
        grid = system.step(dt_seconds=DT_SECONDS)

        # Compute reward inputs
        pv_output = system.pv.pv_output_kw
        soc_norm = (system.storage.soc - 20.0) / 70.0
        charge_kw = max(0, system.storage.ac_storage_kw)

        reward = compute_reward(grid, export_limit, sun, pv_output, soc_norm, charge_kw)

        done = step == STEPS_PER_EPISODE - 1
        next_state = build_state(
            sun, load, system.storage.soc, export_limit, system.storage
        )

        if train:
            agent.step(state, action, reward, next_state, done)

        total_reward += reward
        if grid > export_limit + 0.1:
            violations += 1

    return total_reward, violations


def evaluate(agent):
    """Run evaluation episodes, return avg reward/step and violation rate."""
    total_r = 0.0
    total_v = 0
    for _ in range(EVAL_EPISODES):
        export_limit = random.uniform(0, 50)
        sun_peak = random.uniform(20, 180)
        load_base = random.uniform(5, 40)
        soc_init = random.uniform(20, 90)
        r, v = run_episode(agent, export_limit, sun_peak, load_base, soc_init, train=False)
        total_r += r
        total_v += v

    avg_reward_per_step = total_r / (EVAL_EPISODES * STEPS_PER_EPISODE)
    violation_rate = total_v / (EVAL_EPISODES * STEPS_PER_EPISODE) * 100
    return avg_reward_per_step, violation_rate


def main():
    agent = DQNAgent()
    best_eval_reward = -float("inf")

    print(f"Training DQN: {NUM_EPISODES} episodes, {STEPS_PER_EPISODE} steps each")
    print(f"Device: {agent.device}")
    print(f"Network params: {sum(p.numel() for p in agent.online_net.parameters()):,}")
    print("-" * 70)

    for ep in range(1, NUM_EPISODES + 1):
        export_limit = random.uniform(0, 50)
        sun_peak = random.uniform(20, 180)
        load_base = random.uniform(5, 40)
        soc_init = random.uniform(20, 90)

        ep_reward, ep_violations = run_episode(
            agent, export_limit, sun_peak, load_base, soc_init, train=True
        )

        if ep % 10 == 0:
            print(
                f"Ep {ep:4d} | reward {ep_reward:7.1f} | "
                f"violations {ep_violations:2d}/96 | "
                f"eps {agent.epsilon:.4f} | steps {agent.total_steps:,}"
            )

        if ep % EVAL_EVERY == 0:
            avg_r, viol_rate = evaluate(agent)
            improved = ""
            if avg_r > best_eval_reward:
                best_eval_reward = avg_r
                agent.save(BEST_PATH)
                improved = " ★ BEST"
            print(
                f"  EVAL  | avg reward/step {avg_r:.3f} | "
                f"violation rate {viol_rate:.1f}%{improved}"
            )

        agent.save(SAVE_PATH)

    print("-" * 70)
    print(f"Training complete. Best eval reward/step: {best_eval_reward:.3f}")
    print(f"Best model: {BEST_PATH}")


if __name__ == "__main__":
    main()
