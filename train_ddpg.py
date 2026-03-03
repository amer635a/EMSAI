"""
DDPG training for EMSAI — demo-augmented replay buffer.

The replay buffer is pre-filled with algorithm (rule-based) demonstrations.
This gives the agent good examples to learn from while critic and actor
learn together from scratch (avoiding BC/RL misalignment).

Usage: python train_ddpg.py
"""

import math
import os
import random
import numpy as np

from PvDevice.pv_device import PVDevice
from StorageDevice.storage_device import StorageDevice
from MeterDevice.meter_device import MeterDevice
from System.system import System

from AIController.ddpg_agent import DDPGAgent, scale_action
from AIController.state import build_state, DT_SECONDS
from AIController.reward import compute_reward, EXPORT_PRICE, IMPORT_PRICE
from AIController.rule_based_controller import rule_based_step

# ── Config ──────────────────────────────────────────────
NUM_EPISODES = 5000
STEPS_PER_EPISODE = 96  # 24h at 15-min intervals
EVAL_EVERY = 50
EVAL_EPISODES = 20
SAVE_PATH = "model/ems_ddpg.pth"
BEST_PATH = "model/ems_ddpg_best.pth"

# Demo config
DEMO_EPISODES = 500


def pv_limit_for_compliance(batt_cmd, storage, load, exp_limit):
    dt_hours = DT_SECONDS / 3600.0
    if batt_cmd > 0:
        remaining_kwh = (storage.soc_max - storage.soc) / 100.0 * storage.capacity_kwh
        max_power = remaining_kwh / dt_hours if dt_hours > 0 else 0
        eff_charge = min(batt_cmd, storage.max_charge_kw, max_power)
    else:
        eff_charge = 0.0
    return exp_limit + load + eff_charge


def make_system(soc_init):
    pv = PVDevice(pv_max_kw=200)
    storage = StorageDevice(
        capacity_kwh=102.4, soc_init=soc_init, soc_min=20, soc_max=90,
        max_charge_kw=20, max_discharge_kw=20
    )
    meter = MeterDevice()
    return System(pv, storage, meter)


def sun_profile(step, sun_peak):
    hour = step * 0.25
    if hour < 6 or hour > 18:
        return 0.0
    return sun_peak * math.sin(math.pi * (hour - 6) / 12)


def load_profile(step, load_base):
    hour = step * 0.25
    morning = 0.3 * load_base * math.exp(-((hour - 7.5) / 1.5) ** 2)
    evening = 0.5 * load_base * math.exp(-((hour - 19.0) / 2.0) ** 2)
    noise = random.uniform(-0.1, 0.1) * load_base
    return max(1.0, load_base + morning + evening + noise)


def generate_demo_transitions(num_episodes):
    """Run rule-based algorithm on random scenarios, collect transitions."""
    transitions = []
    total_reward = 0.0

    for ep in range(num_episodes):
        sun_peak = random.uniform(20, 180)
        load_base = random.uniform(5, 50)
        soc_init = random.uniform(30, 70)
        export_limit = random.uniform(10, 70)
        system = make_system(soc_init)

        for step in range(STEPS_PER_EPISODE):
            hour = step * 0.25
            sun = sun_profile(step, sun_peak)
            load = load_profile(step, load_base)

            state = build_state(sun, load, system.storage.soc, system.storage, hour, export_limit)

            system.pv.update_sun(sun)
            batt_cmd, pv_lim = rule_based_step(
                sun, load, system.storage.soc, system.storage, export_limit, DT_SECONDS
            )

            raw_action = np.array([np.clip(batt_cmd / 20.0, -1.0, 1.0)], dtype=np.float32)

            system.pv.set_limit(min(200, pv_lim))
            system.storage.set_power(batt_cmd)
            system.set_load(load)
            grid = system.step(dt_seconds=DT_SECONDS)

            pv_output = system.pv.pv_output_kw
            actual_battery = pv_output - load - grid
            reward = compute_reward(grid, actual_battery, pv_output, load, export_limit)
            total_reward += reward

            done = step == STEPS_PER_EPISODE - 1
            next_hour = min((step + 1) * 0.25, 24.0)
            next_state = build_state(
                sun, load, system.storage.soc, system.storage, next_hour, export_limit
            )

            transitions.append((state, raw_action, reward, next_state, done))

    avg_reward = total_reward / num_episodes
    return transitions, avg_reward


def run_episode(agent, sun_peak, load_base, soc_init, export_limit, train=True):
    system = make_system(soc_init)
    total_reward = 0.0
    total_export_kwh = 0.0
    total_import_kwh = 0.0
    violations = 0

    for step in range(STEPS_PER_EPISODE):
        hour = step * 0.25
        sun = sun_profile(step, sun_peak)
        load = load_profile(step, load_base)

        state = build_state(sun, load, system.storage.soc, system.storage, hour, export_limit)
        raw_action = agent.select_action(state, explore=train)
        batt_cmd = scale_action(raw_action)

        system.pv.update_sun(sun)
        pv_lim = pv_limit_for_compliance(batt_cmd, system.storage, load, export_limit)
        system.pv.set_limit(min(200, pv_lim))
        system.storage.set_power(batt_cmd)
        system.set_load(load)
        grid = system.step(dt_seconds=DT_SECONDS)

        pv_output = system.pv.pv_output_kw
        actual_battery = pv_output - load - grid
        reward = compute_reward(grid, actual_battery, pv_output, load, export_limit)

        wasted = abs(batt_cmd - actual_battery)
        if wasted > 1.0:
            reward -= 1.0 * (wasted / 20.0)

        if grid > 0:
            total_export_kwh += grid * 0.25
        else:
            total_import_kwh += abs(grid) * 0.25
        if grid > export_limit:
            violations += 1

        done = step == STEPS_PER_EPISODE - 1
        next_hour = min((step + 1) * 0.25, 24.0)
        next_state = build_state(
            sun, load, system.storage.soc, system.storage, next_hour, export_limit
        )

        if train:
            agent.step(state, raw_action, reward, next_state, done)

        total_reward += reward

    return total_reward, total_export_kwh, total_import_kwh, violations


def evaluate(agent):
    total_r = 0.0
    total_exp = 0.0
    total_imp = 0.0
    total_viol = 0
    for _ in range(EVAL_EPISODES):
        sun_peak = random.uniform(20, 180)
        load_base = random.uniform(5, 50)
        soc_init = random.uniform(30, 70)
        export_limit = random.uniform(10, 70)
        r, exp, imp, viol = run_episode(
            agent, sun_peak, load_base, soc_init, export_limit, train=False
        )
        total_r += r
        total_exp += exp
        total_imp += imp
        total_viol += viol

    return (total_r / EVAL_EPISODES, total_exp / EVAL_EPISODES,
            total_imp / EVAL_EPISODES, total_viol / EVAL_EPISODES)


def main():
    os.makedirs("model", exist_ok=True)
    agent = DDPGAgent()

    actor_params = sum(p.numel() for p in agent.actor.parameters())
    critic_params = sum(p.numel() for p in agent.critic.parameters())

    print("=" * 70)
    print("DDPG Training — Demo-Augmented Replay Buffer")
    print("=" * 70)
    print(f"Device: {agent.device}")
    print(f"Actor: {actor_params:,} params | Critic: {critic_params:,} params")
    print(f"Export: {EXPORT_PRICE} shekel/kWh | Import: {IMPORT_PRICE} shekel/kWh")
    print(f"Gamma: {agent.gamma} | Batch: {agent.batch_size}")
    print(f"Actor update freq: every {agent.actor_update_freq} critic steps")

    # ── Pre-fill replay buffer with algorithm demonstrations ──
    print(f"\n{'─'*70}")
    print(f"Generating {DEMO_EPISODES} episodes of algorithm demonstrations...")
    demo_transitions, demo_avg_reward = generate_demo_transitions(DEMO_EPISODES)
    print(f"  Collected {len(demo_transitions):,} transitions")
    print(f"  Algorithm avg reward: {demo_avg_reward:.1f}/day")

    print(f"Loading demos into replay buffer...")
    for s, a, r, ns, d in demo_transitions:
        agent.memory.push(s, a, r, ns, d)
    print(f"  Buffer size: {len(agent.memory):,}")

    # ── DDPG Training ──
    print(f"\n{'─'*70}")
    print(f"Training DDPG ({NUM_EPISODES} episodes)...")
    print(f"  Export limit: randomized 10-70 kW per episode")
    print("-" * 70)

    best_eval_profit = -float("inf")

    for ep in range(1, NUM_EPISODES + 1):
        sun_peak = random.uniform(20, 180)
        load_base = random.uniform(5, 50)
        soc_init = random.uniform(30, 70)
        export_limit = random.uniform(10, 70)

        ep_profit, ep_export, ep_import, ep_viol = run_episode(
            agent, sun_peak, load_base, soc_init, export_limit, train=True
        )

        if ep % 10 == 0:
            print(
                f"Ep {ep:4d} | reward {ep_profit:7.1f} | "
                f"exp {ep_export:5.0f}kWh imp {ep_import:5.0f}kWh | "
                f"viol {ep_viol:2d} | noise {agent.noise_scale:.4f}"
            )

        if ep % EVAL_EVERY == 0:
            avg_profit, avg_exp, avg_imp, avg_viol = evaluate(agent)
            improved = ""
            if avg_profit > best_eval_profit:
                best_eval_profit = avg_profit
                agent.save(BEST_PATH)
                improved = " * BEST"
            print(
                f"  EVAL  | reward {avg_profit:.1f}/day | "
                f"export {avg_exp:.0f}kWh import {avg_imp:.0f}kWh | "
                f"viol {avg_viol:.1f}/day{improved}"
            )

        agent.save(SAVE_PATH)

    print("-" * 70)
    print(f"Done. Best eval reward: {best_eval_profit:.1f}/day")
    print(f"Best model: {BEST_PATH}")


if __name__ == "__main__":
    main()
