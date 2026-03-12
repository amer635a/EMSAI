"""
DDPG training v2 — BC + Critic Warmup + Gentle RL.

Phase 1: Behavioral Cloning — train actor to mimic algorithm
Phase 2: Critic Warmup — pre-train critic using BC actor rollouts
          (so critic gives accurate gradients before touching actor)
Phase 3: Gentle RL — very slow actor updates with calibrated critic

Usage: python train_ddpg_v2.py
"""

import math
import os
import random
import numpy as np
import torch
import torch.nn as nn

from PvDevice.pv_device import PVDevice
from StorageDevice.storage_device import StorageDevice
from MeterDevice.meter_device import MeterDevice
from System.system import System

from AIController.ddpg_agent import DDPGAgent, scale_action
from AIController.state import build_state, DT_SECONDS
from AIController.reward import EXPORT_PRICE, IMPORT_PRICE, CYCLING_COST
from AIController.rule_based_controller import rule_based_step

# ── Config ──────────────────────────────────────────────
STEPS_PER_EPISODE = 96
SAVE_PATH = "model/ems_ddpg.pth"
BEST_PATH = "model/ems_ddpg_best.pth"
DT_HOURS = 0.25

# Phase 1: Behavioral Cloning
BC_EPISODES = 5000
BC_EPOCHS = 80
BC_BATCH_SIZE = 1024
BC_LR = 1e-3

# Phase 2: Critic Warmup
WARMUP_EPISODES = 3000

# Phase 3: RL fine-tuning
RL_EPISODES = 10000
RL_EVAL_EVERY = 50
RL_EVAL_EPISODES = 100


def real_profit_reward(grid_kw, actual_battery_kw):
    """Exact same calculation as dashboard — real shekel per step."""
    if grid_kw >= 0:
        money = grid_kw * EXPORT_PRICE * DT_HOURS
    else:
        money = grid_kw * IMPORT_PRICE * DT_HOURS
    batt_cost = abs(actual_battery_kw) * CYCLING_COST * DT_HOURS
    return money - batt_cost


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
        max_charge_kw=25, max_discharge_kw=25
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


def generate_bc_data(num_episodes):
    """Generate (state, action) pairs from rule-based algorithm."""
    states = []
    actions = []

    for ep in range(num_episodes):
        sun_peak = random.uniform(20, 180)
        load_base = random.uniform(5, 50)
        soc_init = random.uniform(25, 75)
        export_limit = random.uniform(30, 150)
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
            raw_action = np.clip(batt_cmd / 25.0, -1.0, 1.0)

            states.append(state)
            actions.append(raw_action)

            system.pv.set_limit(min(200, pv_lim))
            system.storage.set_power(batt_cmd)
            system.set_load(load)
            system.step(dt_seconds=DT_SECONDS)

    return np.array(states, dtype=np.float32), np.array(actions, dtype=np.float32)


def behavioral_cloning(agent, states, actions):
    """Phase 1: Supervised learning on algorithm demonstrations."""
    device = agent.device
    dataset_size = len(states)

    states_t = torch.FloatTensor(states).to(device)
    actions_t = torch.FloatTensor(actions).unsqueeze(1).to(device)

    bc_optimizer = torch.optim.Adam(agent.actor.parameters(), lr=BC_LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(bc_optimizer, T_max=BC_EPOCHS)

    agent.actor.train()
    best_loss = float('inf')

    for epoch in range(BC_EPOCHS):
        indices = torch.randperm(dataset_size, device=device)
        total_loss = 0.0
        num_batches = 0

        for i in range(0, dataset_size, BC_BATCH_SIZE):
            batch_idx = indices[i:i + BC_BATCH_SIZE]
            predicted = agent.actor(states_t[batch_idx])
            loss = nn.functional.mse_loss(predicted, actions_t[batch_idx])

            bc_optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(agent.actor.parameters(), 1.0)
            bc_optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        avg_loss = total_loss / num_batches
        scheduler.step()

        if avg_loss < best_loss:
            best_loss = avg_loss
            agent.save(BEST_PATH)

        if (epoch + 1) % 10 == 0:
            print(f"  BC Epoch {epoch+1:3d}/{BC_EPOCHS} | loss {avg_loss:.6f}")

    agent.actor_target.load_state_dict(agent.actor.state_dict())
    agent.actor.eval()
    return best_loss


def run_episode_bc(agent, sun_peak, load_base, soc_init, export_limit):
    """Run BC actor (no explore), collect transitions for critic warmup."""
    system = make_system(soc_init)
    transitions = []

    for step in range(STEPS_PER_EPISODE):
        hour = step * 0.25
        sun = sun_profile(step, sun_peak)
        load = load_profile(step, load_base)

        state = build_state(sun, load, system.storage.soc, system.storage, hour, export_limit)
        raw_action = agent.select_action(state, explore=False)
        batt_cmd = scale_action(raw_action)

        system.pv.update_sun(sun)
        pv_lim = pv_limit_for_compliance(batt_cmd, system.storage, load, export_limit)
        system.pv.set_limit(min(200, pv_lim))
        system.storage.set_power(batt_cmd)
        system.set_load(load)
        grid = system.step(dt_seconds=DT_SECONDS)

        pv_output = system.pv.pv_output_kw
        actual_battery = pv_output - load - grid
        reward = real_profit_reward(grid, actual_battery)

        done = step == STEPS_PER_EPISODE - 1
        next_hour = min((step + 1) * 0.25, 24.0)
        next_state = build_state(
            sun, load, system.storage.soc, system.storage, next_hour, export_limit
        )
        transitions.append((state, raw_action, reward, next_state, done))

    return transitions


def critic_warmup(agent, num_episodes):
    """Phase 2: Pre-train critic using BC actor rollouts (no actor updates)."""
    print(f"  Collecting {num_episodes} episodes with BC actor...")
    all_transitions = []
    for ep in range(num_episodes):
        sun_peak = random.uniform(20, 180)
        load_base = random.uniform(5, 50)
        soc_init = random.uniform(25, 75)
        export_limit = random.uniform(30, 150)
        transitions = run_episode_bc(agent, sun_peak, load_base, soc_init, export_limit)
        all_transitions.extend(transitions)

    print(f"  Collected {len(all_transitions):,} transitions")
    print(f"  Loading into replay buffer...")
    for s, a, r, ns, d in all_transitions:
        agent.memory.push(s, a, r, ns, d)

    # Train critic only (no actor updates)
    print(f"  Training critic for {len(all_transitions)} steps...")
    num_critic_steps = len(all_transitions)
    for i in range(num_critic_steps):
        if len(agent.memory) >= agent.batch_size:
            agent._learn(critic_only=True)
        if (i + 1) % 50000 == 0:
            print(f"    Critic step {i+1:,}/{num_critic_steps:,}")

    print(f"  Critic warmup done. Buffer: {len(agent.memory):,}")


def run_episode(agent, sun_peak, load_base, soc_init, export_limit, train=True):
    """Run one episode with real profit reward."""
    system = make_system(soc_init)
    total_profit = 0.0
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
        reward = real_profit_reward(grid, actual_battery)

        if grid > 0:
            total_export_kwh += grid * DT_HOURS
        else:
            total_import_kwh += abs(grid) * DT_HOURS
        if grid > export_limit:
            violations += 1

        done = step == STEPS_PER_EPISODE - 1
        next_hour = min((step + 1) * 0.25, 24.0)
        next_state = build_state(
            sun, load, system.storage.soc, system.storage, next_hour, export_limit
        )

        if train:
            agent.step(state, raw_action, reward, next_state, done)

        total_profit += reward

    return total_profit, total_export_kwh, total_import_kwh, violations


def run_algo_episode(sun_peak, load_base, soc_init, export_limit):
    """Run algorithm — returns net profit in shekel."""
    system = make_system(soc_init)
    total_profit = 0.0

    for step in range(STEPS_PER_EPISODE):
        sun = sun_profile(step, sun_peak)
        load = load_profile(step, load_base)

        system.pv.update_sun(sun)
        batt_cmd, pv_lim = rule_based_step(
            sun, load, system.storage.soc, system.storage, export_limit, DT_SECONDS
        )
        system.pv.set_limit(min(200, pv_lim))
        system.storage.set_power(batt_cmd)
        system.set_load(load)
        grid = system.step(dt_seconds=DT_SECONDS)

        pv_output = system.pv.pv_output_kw
        actual_battery = pv_output - load - grid
        total_profit += real_profit_reward(grid, actual_battery)

    return total_profit


def evaluate(agent):
    """Evaluate AI vs algorithm on same random scenarios."""
    total_ai = 0.0
    total_algo = 0.0
    total_viol = 0
    ai_wins = 0

    for _ in range(RL_EVAL_EPISODES):
        sun_peak = random.uniform(20, 180)
        load_base = random.uniform(5, 50)
        soc_init = random.uniform(25, 75)
        export_limit = random.uniform(30, 150)

        ai_profit, _, _, viol = run_episode(
            agent, sun_peak, load_base, soc_init, export_limit, train=False
        )
        algo_profit = run_algo_episode(sun_peak, load_base, soc_init, export_limit)

        total_ai += ai_profit
        total_algo += algo_profit
        total_viol += viol
        if ai_profit > algo_profit:
            ai_wins += 1

    n = RL_EVAL_EPISODES
    return total_ai / n, total_algo / n, total_viol / n, ai_wins / n * 100


def main():
    os.makedirs("model", exist_ok=True)

    agent = DDPGAgent(
        actor_lr=1e-5,
        critic_lr=3e-4,
        gamma=0.99,
        tau=0.001,
        noise_start=0.02,
        noise_end=0.005,
        noise_decay=0.999995,
        actor_update_freq=5,
        batch_size=512,
        buffer_size=500_000,
        learn_after=5000,
    )

    actor_params = sum(p.numel() for p in agent.actor.parameters())
    critic_params = sum(p.numel() for p in agent.critic.parameters())

    print("=" * 70)
    print("DDPG v2 — BC + Critic Warmup + Gentle RL")
    print("=" * 70)
    print(f"Device: {agent.device}")
    print(f"Actor: {actor_params:,} params | Critic: {critic_params:,} params")
    print(f"Reward: REAL profit (export_rev - import_cost - batt_degradation)")

    # ── Phase 1: Behavioral Cloning ──
    print(f"\n{'─'*70}")
    print(f"Phase 1: Behavioral Cloning ({BC_EPISODES} eps, {BC_EPOCHS} epochs)")
    print(f"{'─'*70}")

    bc_states, bc_actions = generate_bc_data(BC_EPISODES)
    print(f"  {len(bc_states):,} state-action pairs")

    best_bc_loss = behavioral_cloning(agent, bc_states, bc_actions)
    print(f"  Best BC loss: {best_bc_loss:.6f}")
    agent.load(BEST_PATH)

    ai_avg, algo_avg, avg_viol, win_pct = evaluate(agent)
    margin = ai_avg - algo_avg
    print(f"  BC EVAL | AI: {ai_avg:.1f}₪ Algo: {algo_avg:.1f}₪ | "
          f"margin: {margin:+.1f}₪ | win: {win_pct:.0f}%")

    # ── Phase 2: Critic Warmup ──
    print(f"\n{'─'*70}")
    print(f"Phase 2: Critic Warmup ({WARMUP_EPISODES} episodes)")
    print(f"{'─'*70}")

    critic_warmup(agent, WARMUP_EPISODES)

    # ── Phase 3: Gentle RL ──
    print(f"\n{'─'*70}")
    print(f"Phase 3: Gentle RL ({RL_EPISODES} episodes)")
    print(f"  noise: 0.02→0.005 | actor_lr: 1e-5 | actor_update: every 5")
    print(f"{'─'*70}")

    best_margin = margin
    no_improve_count = 0

    for ep in range(1, RL_EPISODES + 1):
        sun_peak = random.uniform(20, 180)
        load_base = random.uniform(5, 50)
        soc_init = random.uniform(25, 75)
        export_limit = random.uniform(30, 150)

        ep_profit, ep_export, ep_import, ep_viol = run_episode(
            agent, sun_peak, load_base, soc_init, export_limit, train=True
        )

        if ep % 10 == 0:
            print(
                f"Ep {ep:5d} | profit {ep_profit:7.2f}₪ | "
                f"exp {ep_export:5.0f}kWh imp {ep_import:5.0f}kWh | "
                f"viol {ep_viol:2d} | noise {agent.noise_scale:.4f}"
            )

        if ep % RL_EVAL_EVERY == 0:
            ai_avg, algo_avg, avg_viol, win_pct = evaluate(agent)
            margin = ai_avg - algo_avg
            improved = ""
            if margin > best_margin:
                best_margin = margin
                agent.save(BEST_PATH)
                improved = " * BEST"
                no_improve_count = 0
            else:
                no_improve_count += 1
            print(
                f"  EVAL  | AI: {ai_avg:.1f}₪ Algo: {algo_avg:.1f}₪ | "
                f"margin: {margin:+.1f}₪ | win: {win_pct:.0f}%{improved}"
            )

            if no_improve_count >= 40:
                print(f"\nEarly stopping after {no_improve_count * RL_EVAL_EVERY} episodes")
                break

        agent.save(SAVE_PATH)

    print("-" * 70)
    print(f"Done. Best margin vs algorithm: {best_margin:+.1f} shekel/day")
    print(f"Best model: {BEST_PATH}")


if __name__ == "__main__":
    main()
