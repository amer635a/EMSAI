"""
DDPG training for EMSAI — Behavioral Cloning + RL fine-tuning.

Phase 1: Behavioral Cloning — train actor to mimic algorithm actions
Phase 2: DDPG fine-tuning — improve beyond algorithm using REAL profit as reward

The RL reward matches the dashboard comparison metric exactly:
  reward = export_revenue - import_cost - battery_degradation (per step)

Usage: python train_ddpg.py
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
STEPS_PER_EPISODE = 96  # 24h at 15-min intervals
SAVE_PATH = "model/ems_ddpg.pth"
BEST_PATH = "model/ems_ddpg_best.pth"
DT_HOURS = 0.25

# Phase 1: Behavioral Cloning
BC_EPISODES = 2000
BC_EPOCHS = 80
BC_BATCH_SIZE = 2048
BC_LR = 1e-3

# Phase 2: DDPG fine-tuning
RL_EPISODES = 10000
RL_EVAL_EVERY = 100
RL_EVAL_EPISODES = 30
RL_DEMO_EPISODES = 1000
RL_SAVE_EVERY = 50  # save checkpoint every N episodes (not every episode)


def real_profit_reward(grid_kw, actual_battery_kw):
    """Exact same calculation as dashboard comparison — real money per step.

    Returns shekel earned (or lost) this 15-min step:
      export_revenue - import_cost - battery_degradation
    """
    if grid_kw >= 0:
        money = grid_kw * EXPORT_PRICE * DT_HOURS
    else:
        money = grid_kw * IMPORT_PRICE * DT_HOURS  # negative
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
    """Phase 1: Train actor via supervised learning on algorithm demonstrations."""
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
            batch_states = states_t[batch_idx]
            batch_actions = actions_t[batch_idx]

            predicted = agent.actor(batch_states)
            loss = nn.functional.mse_loss(predicted, batch_actions)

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
            print(f"  BC Epoch {epoch+1:3d}/{BC_EPOCHS} | loss {avg_loss:.6f} | lr {scheduler.get_last_lr()[0]:.6f}")

    # Sync target networks after BC
    agent.actor_target.load_state_dict(agent.actor.state_dict())
    agent.actor.eval()
    return best_loss


def generate_demo_transitions(num_episodes):
    """Run rule-based algorithm, collect transitions with REAL profit reward."""
    transitions = []
    total_profit = 0.0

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

            raw_action = np.array([np.clip(batt_cmd / 25.0, -1.0, 1.0)], dtype=np.float32)

            system.pv.set_limit(min(200, pv_lim))
            system.storage.set_power(batt_cmd)
            system.set_load(load)
            grid = system.step(dt_seconds=DT_SECONDS)

            pv_output = system.pv.pv_output_kw
            actual_battery = pv_output - load - grid
            reward = real_profit_reward(grid, actual_battery)
            total_profit += reward

            done = step == STEPS_PER_EPISODE - 1
            next_hour = min((step + 1) * 0.25, 24.0)
            next_state = build_state(
                sun, load, system.storage.soc, system.storage, next_hour, export_limit
            )

            transitions.append((state, raw_action, reward, next_state, done))

    avg_profit = total_profit / num_episodes
    return transitions, avg_profit


def run_episode(agent, sun_peak, load_base, soc_init, export_limit, train=True):
    """Run one episode. Reward = REAL shekel profit (matches dashboard)."""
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

        # REAL profit reward — same as dashboard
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
    """Run algorithm on same scenario — returns net profit in shekel."""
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
    """Evaluate AI and compare against algorithm on same scenarios."""
    total_ai = 0.0
    total_algo = 0.0
    total_exp = 0.0
    total_imp = 0.0
    total_viol = 0
    ai_wins = 0

    for _ in range(RL_EVAL_EPISODES):
        sun_peak = random.uniform(20, 180)
        load_base = random.uniform(5, 50)
        soc_init = random.uniform(25, 75)
        export_limit = random.uniform(30, 150)

        ai_profit, exp, imp, viol = run_episode(
            agent, sun_peak, load_base, soc_init, export_limit, train=False
        )
        algo_profit = run_algo_episode(sun_peak, load_base, soc_init, export_limit)

        total_ai += ai_profit
        total_algo += algo_profit
        total_exp += exp
        total_imp += imp
        total_viol += viol
        if ai_profit > algo_profit:
            ai_wins += 1

    n = RL_EVAL_EPISODES
    return (total_ai / n, total_algo / n, total_exp / n,
            total_imp / n, total_viol / n, ai_wins / n * 100)


def main():
    os.makedirs("model", exist_ok=True)

    agent = DDPGAgent(
        actor_lr=1e-5,
        critic_lr=1e-4,
        gamma=0.99,
        noise_start=0.03,
        noise_end=0.005,
        noise_decay=0.99999,
        actor_update_freq=5,
        batch_size=512,
        buffer_size=500_000,
    )

    actor_params = sum(p.numel() for p in agent.actor.parameters())
    critic_params = sum(p.numel() for p in agent.critic.parameters())

    print("=" * 70)
    print("DDPG Training — BC + RL (Real Profit Reward)")
    print("=" * 70)
    print(f"Device: {agent.device}")
    print(f"Actor: {actor_params:,} params | Critic: {critic_params:,} params")
    print(f"Export: {EXPORT_PRICE} shekel/kWh | Import: {IMPORT_PRICE} shekel/kWh")
    print(f"Cycling: {CYCLING_COST:.4f} shekel/kWh")

    # ── Phase 1: Behavioral Cloning ──
    print(f"\n{'─'*70}")
    print(f"Phase 1: Behavioral Cloning ({BC_EPISODES} episodes, {BC_EPOCHS} epochs)")
    print(f"{'─'*70}")

    print("Generating algorithm demonstrations...")
    bc_states, bc_actions = generate_bc_data(BC_EPISODES)
    print(f"  Collected {len(bc_states):,} state-action pairs")

    print("Training actor via supervised learning...")
    best_bc_loss = behavioral_cloning(agent, bc_states, bc_actions)
    print(f"  Best BC loss: {best_bc_loss:.6f}")

    # Reload best BC model
    agent.load(BEST_PATH)

    # Evaluate BC model vs algorithm
    ai_avg, algo_avg, avg_exp, avg_imp, avg_viol, win_pct = evaluate(agent)
    margin = ai_avg - algo_avg
    print(f"  BC EVAL | AI: {ai_avg:.1f} | Algo: {algo_avg:.1f} | "
          f"margin: {margin:+.1f} shekel/day | win: {win_pct:.0f}%")

    # ── Phase 2: DDPG Fine-tuning ──
    print(f"\n{'─'*70}")
    print(f"Phase 2: DDPG Fine-tuning ({RL_EPISODES} episodes)")
    print(f"  Reward = REAL shekel profit (same as dashboard)")
    print(f"{'─'*70}")

    # Pre-fill replay buffer with demos
    print(f"Generating {RL_DEMO_EPISODES} demo transitions...")
    demo_transitions, demo_avg = generate_demo_transitions(RL_DEMO_EPISODES)
    print(f"  Collected {len(demo_transitions):,} transitions (algo avg: {demo_avg:.1f} shekel/day)")
    for s, a, r, ns, d in demo_transitions:
        agent.memory.push(s, a, r, ns, d)
    print(f"  Buffer size: {len(agent.memory):,}")

    print("-" * 70)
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
            ai_avg, algo_avg, avg_exp, avg_imp, avg_viol, win_pct = evaluate(agent)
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
                f"margin: {margin:+.1f}₪/day | win: {win_pct:.0f}%{improved}"
            )

            if no_improve_count >= 20:
                print(f"\nEarly stopping: no improvement for {no_improve_count * RL_EVAL_EVERY} episodes")
                break

        if ep % RL_SAVE_EVERY == 0:
            agent.save(SAVE_PATH)

    agent.save(SAVE_PATH)
    print("-" * 70)
    print(f"Done. Best margin vs algorithm: {best_margin:+.1f} shekel/day")
    print(f"Best model: {BEST_PATH}")


if __name__ == "__main__":
    main()
