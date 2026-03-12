"""
DDPG v4 — Best practices combined for maximum AI advantage.

Improvements over v1-v3:
  1. Smart controller BC (not greedy) — starts from a better policy
  2. TD3 agent (twin critics, target smoothing) — fixes overestimation
  3. Critic warmup phase — calibrates critic before touching actor
  4. Marginal reward (from reward.py) — removes PV/load variance
  5. Hard export compliance — clamp battery to prevent violations
  6. BC regularization during RL — prevents forgetting

Usage: python train_ddpg_v4.py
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

from AIController.ddpg_agent import TD3Agent, scale_action
from AIController.state import build_state, DT_SECONDS
from AIController.reward import (
    compute_reward, EXPORT_PRICE, IMPORT_PRICE, CYCLING_COST
)
from AIController.smart_controller import smart_step
from AIController.rule_based_controller import rule_based_step

# ── Config ──────────────────────────────────────────────
STEPS_PER_EPISODE = 96
SAVE_PATH = "model/ems_ddpg.pth"
BEST_PATH = "model/ems_ddpg_best.pth"
DT_HOURS = 0.25

# Phase 1: Behavioral Cloning (on smart controller)
BC_EPISODES = 3000
BC_EPOCHS = 100
BC_BATCH_SIZE = 2048
BC_LR = 1e-3

# Phase 2: Critic warmup
WARMUP_EPISODES = 2000
WARMUP_STEPS = 100_000

# Phase 3: TD3 fine-tuning
RL_EPISODES = 10000
RL_EVAL_EVERY = 100
RL_EVAL_EPISODES = 50
RL_SAVE_EVERY = 100

# BC regularization weight (decays during RL)
BC_LAMBDA_START = 2.0
BC_LAMBDA_END = 0.1
BC_LAMBDA_DECAY = 0.9995  # per episode


def real_profit_reward(grid_kw, actual_battery_kw):
    """Dashboard-matching real profit per step (for evaluation only)."""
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


def enforce_export_compliance(batt_cmd, pv_kw, load_kw, storage, export_limit):
    """Hard-clamp battery command to prevent export violations.

    If PV surplus exceeds export limit, force minimum charge to stay compliant.
    This guarantees zero violations without relying on the AI learning it.
    """
    surplus = pv_kw - load_kw
    if surplus > export_limit:
        # Must charge at least this much to stay under limit
        min_charge = surplus - export_limit
        # Cap at what battery can actually absorb
        dt_hours = DT_SECONDS / 3600.0
        remaining_kwh = max(0, (storage.soc_max - storage.soc) / 100.0 * storage.capacity_kwh)
        max_charge = min(storage.max_charge_kw, remaining_kwh / dt_hours if dt_hours > 0 else 0)
        min_charge = min(min_charge, max_charge)
        # Force at least min_charge
        batt_cmd = max(batt_cmd, min_charge)
    return batt_cmd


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


# ── Phase 1: Behavioral Cloning on Smart Controller ──────

def generate_bc_data(num_episodes):
    """Generate (state, action) pairs from SMART controller (not greedy)."""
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
            # Use SMART controller instead of greedy
            batt_cmd, pv_lim = smart_step(
                sun, load, system.storage.soc, system.storage, export_limit,
                DT_SECONDS, hour
            )

            raw_action = np.clip(batt_cmd / 25.0, -1.0, 1.0)

            states.append(state)
            actions.append(raw_action)

            system.pv.set_limit(min(200, pv_lim))
            system.storage.set_power(batt_cmd)
            system.set_load(load)
            system.step(dt_seconds=DT_SECONDS)

        if (ep + 1) % 500 == 0:
            print(f"    BC data: {ep+1}/{num_episodes} episodes")

    return np.array(states, dtype=np.float32), np.array(actions, dtype=np.float32)


def behavioral_cloning(agent, states, actions):
    """Train actor to mimic smart controller via supervised learning."""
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

    agent.actor_target.load_state_dict(agent.actor.state_dict())
    agent.actor.eval()
    return best_loss


# ── Phase 2: Critic Warmup ──────────────────────────────

def generate_warmup_transitions(agent, num_episodes):
    """Run BC actor to collect transitions with MARGINAL reward for critic training."""
    total_profit = 0.0
    count = 0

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

            # Use BC actor with small noise for variety
            raw_action = agent.select_action(state, explore=True)
            batt_cmd = scale_action(raw_action)

            # Hard export compliance
            batt_cmd = enforce_export_compliance(batt_cmd, sun, load, system.storage, export_limit)
            # Re-encode the clamped action
            raw_action = np.array([np.clip(batt_cmd / 25.0, -1.0, 1.0)], dtype=np.float32)

            system.pv.update_sun(sun)
            pv_lim = pv_limit_for_compliance(batt_cmd, system.storage, load, export_limit)
            system.pv.set_limit(min(200, pv_lim))
            system.storage.set_power(batt_cmd)
            system.set_load(load)
            grid = system.step(dt_seconds=DT_SECONDS)

            pv_output = system.pv.pv_output_kw
            actual_battery = pv_output - load - grid

            # Marginal reward — better signal for critic
            reward = compute_reward(grid, actual_battery, pv_output, load, export_limit)
            total_profit += real_profit_reward(grid, actual_battery)

            done = step == STEPS_PER_EPISODE - 1
            next_hour = min((step + 1) * 0.25, 24.0)
            next_state = build_state(
                sun, load, system.storage.soc, system.storage, next_hour, export_limit
            )

            agent.memory.push(state, raw_action, reward, next_state, done)
            count += 1

        if (ep + 1) % 500 == 0:
            print(f"    Warmup: {ep+1}/{num_episodes} episodes ({count:,} transitions)")

    avg_profit = total_profit / num_episodes
    return count, avg_profit


def warmup_critic(agent, num_steps):
    """Train critic-only on collected transitions (actor frozen)."""
    print(f"  Training critic for {num_steps:,} steps...")
    for i in range(num_steps):
        agent._learn(critic_only=True)
        if (i + 1) % 20_000 == 0:
            print(f"    Critic step {i+1:,}/{num_steps:,}")


# ── Phase 3: TD3 Fine-tuning ────────────────────────────

def run_episode(agent, sun_peak, load_base, soc_init, export_limit, train=True):
    """Run one episode with marginal reward and hard export compliance."""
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

        # Hard export compliance
        batt_cmd = enforce_export_compliance(batt_cmd, sun, load, system.storage, export_limit)
        raw_action = np.array([np.clip(batt_cmd / 25.0, -1.0, 1.0)], dtype=np.float32)

        system.pv.update_sun(sun)
        pv_lim = pv_limit_for_compliance(batt_cmd, system.storage, load, export_limit)
        system.pv.set_limit(min(200, pv_lim))
        system.storage.set_power(batt_cmd)
        system.set_load(load)
        grid = system.step(dt_seconds=DT_SECONDS)

        pv_output = system.pv.pv_output_kw
        actual_battery = pv_output - load - grid

        # Marginal reward for training
        reward = compute_reward(grid, actual_battery, pv_output, load, export_limit)

        # Track real profit for evaluation
        total_profit += real_profit_reward(grid, actual_battery)

        if grid > 0:
            total_export_kwh += grid * DT_HOURS
        else:
            total_import_kwh += abs(grid) * DT_HOURS
        if grid > export_limit + 0.1:
            violations += 1

        done = step == STEPS_PER_EPISODE - 1
        next_hour = min((step + 1) * 0.25, 24.0)
        next_state = build_state(
            sun, load, system.storage.soc, system.storage, next_hour, export_limit
        )

        if train:
            agent.step(state, raw_action, reward, next_state, done)

    return total_profit, total_export_kwh, total_import_kwh, violations


def run_algo_episode(sun_peak, load_base, soc_init, export_limit):
    """Run greedy algorithm on same scenario."""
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
    """Evaluate AI vs greedy algorithm on random scenarios."""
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

    agent = TD3Agent(
        actor_lr=3e-6,       # Very conservative — protect BC policy
        critic_lr=3e-4,
        gamma=0.99,
        tau=0.005,
        noise_start=0.05,
        noise_end=0.01,
        noise_decay=0.99998,
        actor_update_freq=2,  # TD3 default: update actor every 2 critic steps
        target_noise=0.2,
        target_noise_clip=0.5,
        batch_size=512,
        buffer_size=500_000,
        learn_after=2000,
    )

    actor_params = sum(p.numel() for p in agent.actor.parameters())
    critic_params = sum(p.numel() for p in agent.critic.parameters())

    print("=" * 70)
    print("TD3 v4 — Smart BC + Critic Warmup + Marginal Reward + Compliance")
    print("=" * 70)
    print(f"Device: {agent.device}")
    print(f"Actor: {actor_params:,} params | Twin Critic: {critic_params:,} params")
    print(f"Export: {EXPORT_PRICE} ₪/kWh | Import: {IMPORT_PRICE} ₪/kWh | Cycling: {CYCLING_COST:.4f} ₪/kWh")

    # ── Phase 1: Behavioral Cloning on Smart Controller ──
    print(f"\n{'─'*70}")
    print(f"Phase 1: Behavioral Cloning on SMART controller ({BC_EPISODES} eps, {BC_EPOCHS} epochs)")
    print(f"{'─'*70}")

    print("Generating smart controller demonstrations...")
    bc_states, bc_actions = generate_bc_data(BC_EPISODES)
    print(f"  Collected {len(bc_states):,} state-action pairs")

    print("Training actor via supervised learning...")
    best_bc_loss = behavioral_cloning(agent, bc_states, bc_actions)
    print(f"  Best BC loss: {best_bc_loss:.6f}")

    agent.load(BEST_PATH)

    ai_avg, algo_avg, avg_exp, avg_imp, avg_viol, win_pct = evaluate(agent)
    margin = ai_avg - algo_avg
    print(f"  BC EVAL | AI: {ai_avg:.1f}₪ Algo: {algo_avg:.1f}₪ | "
          f"margin: {margin:+.1f}₪/day | win: {win_pct:.0f}% | viol: {avg_viol:.1f}")

    # ── Phase 2: Critic Warmup ──
    print(f"\n{'─'*70}")
    print(f"Phase 2: Critic Warmup ({WARMUP_EPISODES} episodes, {WARMUP_STEPS:,} critic steps)")
    print(f"{'─'*70}")

    # Set BC regularization BEFORE RL starts
    agent.set_bc_regularization(bc_lambda=BC_LAMBDA_START)
    print(f"  BC regularization: lambda={BC_LAMBDA_START}")

    # Temporarily increase noise for warmup exploration
    saved_noise = agent.noise_scale
    agent.noise_scale = 0.15

    print("  Collecting transitions with BC actor...")
    warmup_count, warmup_avg = generate_warmup_transitions(agent, WARMUP_EPISODES)
    print(f"  {warmup_count:,} transitions (avg profit: {warmup_avg:.1f}₪/day)")
    print(f"  Buffer size: {len(agent.memory):,}")

    agent.noise_scale = saved_noise

    warmup_critic(agent, WARMUP_STEPS)

    # Evaluate after warmup (actor unchanged, just checking baseline)
    ai_avg, algo_avg, avg_exp, avg_imp, avg_viol, win_pct = evaluate(agent)
    margin = ai_avg - algo_avg
    print(f"  Post-warmup EVAL | AI: {ai_avg:.1f}₪ Algo: {algo_avg:.1f}₪ | "
          f"margin: {margin:+.1f}₪/day | win: {win_pct:.0f}%")

    # ── Phase 3: TD3 Fine-tuning ──
    print(f"\n{'─'*70}")
    print(f"Phase 3: TD3 Fine-tuning ({RL_EPISODES} episodes)")
    print(f"  Reward = Marginal (5-component) | Export compliance = HARD")
    print(f"  BC lambda: {BC_LAMBDA_START} → {BC_LAMBDA_END} (decay {BC_LAMBDA_DECAY})")
    print(f"{'─'*70}")

    best_margin = margin
    no_improve_count = 0
    bc_lambda = BC_LAMBDA_START

    for ep in range(1, RL_EPISODES + 1):
        sun_peak = random.uniform(20, 180)
        load_base = random.uniform(5, 50)
        soc_init = random.uniform(25, 75)
        export_limit = random.uniform(30, 150)

        ep_profit, ep_export, ep_import, ep_viol = run_episode(
            agent, sun_peak, load_base, soc_init, export_limit, train=True
        )

        # Decay BC regularization
        bc_lambda = max(BC_LAMBDA_END, bc_lambda * BC_LAMBDA_DECAY)
        agent.bc_lambda = bc_lambda

        if ep % 10 == 0:
            print(
                f"Ep {ep:5d} | profit {ep_profit:7.2f}₪ | "
                f"exp {ep_export:5.0f}kWh imp {ep_import:5.0f}kWh | "
                f"viol {ep_viol:2d} | noise {agent.noise_scale:.4f} | "
                f"bc_λ {bc_lambda:.3f}"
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
                f"margin: {margin:+.1f}₪/day | win: {win_pct:.0f}% | "
                f"viol: {avg_viol:.1f}{improved}"
            )

            if no_improve_count >= 20:
                print(f"\nEarly stopping: no improvement for {no_improve_count * RL_EVAL_EVERY} episodes")
                break

        if ep % RL_SAVE_EVERY == 0:
            agent.save(SAVE_PATH)

    agent.save(SAVE_PATH)
    print("-" * 70)
    print(f"Done. Best margin vs greedy algorithm: {best_margin:+.1f} ₪/day")
    print(f"Best model: {BEST_PATH}")


if __name__ == "__main__":
    main()
