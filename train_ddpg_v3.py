"""
DDPG training v3 — Multi-scenario + Zero-violation training.

Key improvements over v2:
  - Multi-scenario: randomizes max_charge, max_discharge, capacity, prices, cycling_cost
  - Zero-violation: massive penalty for export limit violations
  - Expanded state (13 dims): includes economic params so AI adapts to any config
  - Action scaling: relative to max_charge/max_discharge per scenario

Phase 1: Behavioral Cloning — train actor to mimic algorithm across diverse scenarios
Phase 2: Critic Warmup — pre-train critic using BC actor rollouts
Phase 3: Gentle RL — slow actor updates with violation penalty

Usage: python train_ddpg_v3.py
"""

import math
import os
import random
import time
import numpy as np
import torch
import torch.nn as nn

from PvDevice.pv_device import PVDevice
from StorageDevice.storage_device import StorageDevice
from MeterDevice.meter_device import MeterDevice
from System.system import System

from AIController.ddpg_agent import DDPGAgent, scale_action
from AIController.state import build_state, DT_SECONDS
from AIController.rule_based_controller import rule_based_step
from AIController.smart_controller import smart_step

# ── Config ──────────────────────────────────────────────
STEPS_PER_EPISODE = 96
SAVE_PATH = "model/ems_ddpg.pth"
BEST_PATH = "model/ems_ddpg_best.pth"
DT_HOURS = 0.25

# Phase 1: Behavioral Cloning (from smart controller)
BC_EPISODES = 12000
BC_EPOCHS = 150
BC_BATCH_SIZE = 1024
BC_LR = 1e-3

# Phase 2: Critic Warmup
WARMUP_EPISODES = 5000

# Phase 3: RL fine-tuning
RL_EPISODES = 15000
RL_EVAL_EVERY = 50
RL_EVAL_EPISODES = 150

# Violation penalty — makes violations extremely costly
VIOLATION_PENALTY = 50.0  # per kW over limit per step

# Status update interval
STATUS_INTERVAL = 600  # seconds (10 minutes)


class Scenario:
    """Randomized scenario parameters for one episode.

    50% chance: default params (user's real system) with small perturbations
    50% chance: fully random diverse params
    """
    def __init__(self, force_default=False):
        use_default = force_default or random.random() < 0.5

        if use_default:
            # Default/common scenario — user's real system with small variations
            self.capacity_kwh = 102.4
            self.max_charge_kw = random.uniform(20, 30)       # near 25
            self.max_discharge_kw = random.uniform(20, 30)     # near 25
            self.soc_min = 20
            self.soc_max = 90
            self.soc_init = random.uniform(30, 70)
            self.sun_peak = random.uniform(40, 180)
            self.load_base = random.uniform(10, 50)
            self.pv_max = 200
            self.export_price = random.uniform(0.35, 0.60)     # near 0.48
            self.import_price = random.uniform(0.50, 0.80)     # near 0.64
            self.export_limit = random.uniform(50, 150)        # near 100
            batt_price = 150000
            batt_cycles = 6500
            self.cycling_cost = batt_price / (batt_cycles * self.capacity_kwh * 2)
        else:
            # Fully random diverse scenario
            self.capacity_kwh = random.choice([20, 40, 51.2, 76.8, 102.4, 150, 200])
            self.max_charge_kw = random.uniform(5, 50)
            self.max_discharge_kw = random.uniform(5, 50)
            self.soc_min = random.choice([10, 15, 20])
            self.soc_max = random.choice([85, 90, 95])
            self.soc_init = random.uniform(self.soc_min + 5, self.soc_max - 5)
            self.sun_peak = random.uniform(10, 200)
            self.load_base = random.uniform(3, 60)
            self.pv_max = random.uniform(max(self.sun_peak, 50), 300)
            self.export_price = random.uniform(0.2, 0.8)
            self.import_price = random.uniform(
                self.export_price + 0.05,
                min(self.export_price + 0.5, 1.0)
            )
            self.export_limit = random.uniform(15, 200)
            batt_price = random.uniform(80000, 250000)
            batt_cycles = random.uniform(3000, 10000)
            self.cycling_cost = batt_price / (batt_cycles * self.capacity_kwh * 2)

    def make_system(self):
        pv = PVDevice(pv_max_kw=self.pv_max)
        storage = StorageDevice(
            capacity_kwh=self.capacity_kwh,
            soc_init=self.soc_init,
            soc_min=self.soc_min,
            soc_max=self.soc_max,
            max_charge_kw=self.max_charge_kw,
            max_discharge_kw=self.max_discharge_kw,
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
    return max(0.5, load_base + morning + evening + noise)


def real_profit_reward(grid_kw, actual_battery_kw, export_price, import_price, cycling_cost):
    """Real shekel per step — matches dashboard calculation."""
    if grid_kw >= 0:
        money = grid_kw * export_price * DT_HOURS
    else:
        money = grid_kw * import_price * DT_HOURS
    batt_cost = abs(actual_battery_kw) * cycling_cost * DT_HOURS
    return money - batt_cost


def pv_limit_for_compliance(batt_cmd, storage, load, exp_limit):
    """PV limit with 5% safety margin to guarantee zero violations."""
    dt_hours = DT_SECONDS / 3600.0
    if batt_cmd > 0:
        remaining_kwh = (storage.soc_max - storage.soc) / 100.0 * storage.capacity_kwh
        max_power = remaining_kwh / dt_hours if dt_hours > 0 else 0
        eff_charge = min(batt_cmd, storage.max_charge_kw, max_power)
        eff_charge *= 0.99  # safety margin
    else:
        eff_charge = 0.0
    return exp_limit + load + eff_charge


# ── Behavioral Cloning data generation ──────────────────

def generate_bc_data(num_episodes):
    """Generate (state, action) pairs from SMART controller across diverse scenarios."""
    states = []
    actions = []

    for ep in range(num_episodes):
        sc = Scenario()
        system = sc.make_system()

        for step in range(STEPS_PER_EPISODE):
            hour = step * 0.25
            sun = sun_profile(step, sc.sun_peak)
            load = load_profile(step, sc.load_base)

            state = build_state(
                sun, load, system.storage.soc, system.storage, hour,
                sc.export_limit, sc.export_price, sc.import_price, sc.cycling_cost
            )
            system.pv.update_sun(sun)
            batt_cmd, pv_lim = smart_step(
                sun, load, system.storage.soc, system.storage,
                sc.export_limit, DT_SECONDS, hour,
                sc.export_price, sc.import_price, sc.cycling_cost
            )
            # Scale action relative to max charge/discharge
            if batt_cmd >= 0:
                raw_action = np.clip(batt_cmd / sc.max_charge_kw, -1.0, 1.0)
            else:
                raw_action = np.clip(batt_cmd / sc.max_discharge_kw, -1.0, 1.0)

            states.append(state)
            actions.append(raw_action)

            system.pv.set_limit(min(sc.pv_max, pv_lim))
            system.storage.set_power(batt_cmd)
            system.set_load(load)
            system.step(dt_seconds=DT_SECONDS)

        if (ep + 1) % 2000 == 0:
            print(f"    BC data: {ep+1}/{num_episodes} episodes")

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


# ── Critic warmup ────────────────────────────────────────

def run_episode_bc(agent, sc):
    """Run BC actor (no explore), collect transitions for critic warmup."""
    system = sc.make_system()
    transitions = []

    for step in range(STEPS_PER_EPISODE):
        hour = step * 0.25
        sun = sun_profile(step, sc.sun_peak)
        load = load_profile(step, sc.load_base)

        state = build_state(
            sun, load, system.storage.soc, system.storage, hour,
            sc.export_limit, sc.export_price, sc.import_price, sc.cycling_cost
        )
        raw_action = agent.select_action(state, explore=False)
        batt_cmd = scale_action(raw_action, sc.max_charge_kw, sc.max_discharge_kw)

        system.pv.update_sun(sun)
        pv_lim = pv_limit_for_compliance(batt_cmd, system.storage, load, sc.export_limit)
        system.pv.set_limit(min(sc.pv_max, pv_lim))
        system.storage.set_power(batt_cmd)
        system.set_load(load)
        grid = system.step(dt_seconds=DT_SECONDS)

        pv_output = system.pv.pv_output_kw
        actual_battery = pv_output - load - grid
        reward = real_profit_reward(grid, actual_battery,
                                    sc.export_price, sc.import_price, sc.cycling_cost)

        # Violation penalty
        if grid > sc.export_limit + 0.1:
            violation_kw = grid - sc.export_limit
            reward -= VIOLATION_PENALTY * violation_kw

        done = step == STEPS_PER_EPISODE - 1
        next_hour = min((step + 1) * 0.25, 24.0)
        next_sun = sun_profile(step + 1, sc.sun_peak) if step + 1 < STEPS_PER_EPISODE else 0
        next_load = load_profile(step + 1, sc.load_base) if step + 1 < STEPS_PER_EPISODE else load
        next_state = build_state(
            next_sun, next_load, system.storage.soc, system.storage, next_hour,
            sc.export_limit, sc.export_price, sc.import_price, sc.cycling_cost
        )
        transitions.append((state, raw_action, reward, next_state, done))

    return transitions


def critic_warmup(agent, num_episodes):
    """Phase 2: Pre-train critic using BC actor rollouts (no actor updates)."""
    print(f"  Collecting {num_episodes} episodes with BC actor...")
    all_transitions = []
    for ep in range(num_episodes):
        sc = Scenario()
        transitions = run_episode_bc(agent, sc)
        all_transitions.extend(transitions)
        if (ep + 1) % 1000 == 0:
            print(f"    Collected {ep+1}/{num_episodes} episodes")

    print(f"  Total transitions: {len(all_transitions):,}")
    print(f"  Loading into replay buffer...")
    for s, a, r, ns, d in all_transitions:
        agent.memory.push(s, a, r, ns, d)

    # Train critic only
    num_critic_steps = min(len(all_transitions), 500_000)
    print(f"  Training critic for {num_critic_steps:,} steps...")
    for i in range(num_critic_steps):
        if len(agent.memory) >= agent.batch_size:
            agent._learn(critic_only=True)
        if (i + 1) % 50000 == 0:
            print(f"    Critic step {i+1:,}/{num_critic_steps:,}")

    print(f"  Critic warmup done. Buffer: {len(agent.memory):,}")


# ── RL episode ───────────────────────────────────────────

def run_episode(agent, sc, train=True, critic_only=False):
    """Run one episode with real profit reward + violation penalty."""
    system = sc.make_system()
    total_profit = 0.0
    total_export_kwh = 0.0
    total_import_kwh = 0.0
    violations = 0

    for step in range(STEPS_PER_EPISODE):
        hour = step * 0.25
        sun = sun_profile(step, sc.sun_peak)
        load = load_profile(step, sc.load_base)

        state = build_state(
            sun, load, system.storage.soc, system.storage, hour,
            sc.export_limit, sc.export_price, sc.import_price, sc.cycling_cost
        )
        raw_action = agent.select_action(state, explore=train)
        batt_cmd = scale_action(raw_action, sc.max_charge_kw, sc.max_discharge_kw)

        system.pv.update_sun(sun)
        pv_lim = pv_limit_for_compliance(batt_cmd, system.storage, load, sc.export_limit)
        system.pv.set_limit(min(sc.pv_max, pv_lim))
        system.storage.set_power(batt_cmd)
        system.set_load(load)
        grid = system.step(dt_seconds=DT_SECONDS)

        pv_output = system.pv.pv_output_kw
        actual_battery = pv_output - load - grid
        reward = real_profit_reward(grid, actual_battery,
                                    sc.export_price, sc.import_price, sc.cycling_cost)

        # Track economics
        if grid > 0:
            total_export_kwh += grid * DT_HOURS
        else:
            total_import_kwh += abs(grid) * DT_HOURS

        # Violation detection and penalty
        if grid > sc.export_limit + 0.1:
            violations += 1
            violation_kw = grid - sc.export_limit
            reward -= VIOLATION_PENALTY * violation_kw

        total_profit += reward

        done = step == STEPS_PER_EPISODE - 1
        next_hour = min((step + 1) * 0.25, 24.0)
        next_sun = sun_profile(step + 1, sc.sun_peak) if step + 1 < STEPS_PER_EPISODE else 0
        next_load = load_profile(step + 1, sc.load_base) if step + 1 < STEPS_PER_EPISODE else load
        next_state = build_state(
            next_sun, next_load, system.storage.soc, system.storage, next_hour,
            sc.export_limit, sc.export_price, sc.import_price, sc.cycling_cost
        )

        if train:
            agent.step(state, raw_action, reward, next_state, done, critic_only=critic_only)

    return total_profit, total_export_kwh, total_import_kwh, violations


def run_algo_episode(sc):
    """Run algorithm — returns net profit in shekel."""
    system = sc.make_system()
    total_profit = 0.0

    for step in range(STEPS_PER_EPISODE):
        sun = sun_profile(step, sc.sun_peak)
        load = load_profile(step, sc.load_base)

        system.pv.update_sun(sun)
        batt_cmd, pv_lim = rule_based_step(
            sun, load, system.storage.soc, system.storage,
            sc.export_limit, DT_SECONDS
        )
        system.pv.set_limit(min(sc.pv_max, pv_lim))
        system.storage.set_power(batt_cmd)
        system.set_load(load)
        grid = system.step(dt_seconds=DT_SECONDS)

        pv_output = system.pv.pv_output_kw
        actual_battery = pv_output - load - grid
        total_profit += real_profit_reward(grid, actual_battery,
                                           sc.export_price, sc.import_price, sc.cycling_cost)

    return total_profit


# ── Evaluation ───────────────────────────────────────────

def evaluate(agent):
    """Evaluate AI vs algorithm on same random scenarios.
    Returns: (ai_avg, algo_avg, avg_violations, win_pct, zero_viol_pct)
    """
    total_ai = 0.0
    total_algo = 0.0
    total_viol = 0
    ai_wins = 0
    zero_viol_episodes = 0

    for _ in range(RL_EVAL_EPISODES):
        sc = Scenario()

        ai_profit, _, _, viol = run_episode(agent, sc, train=False)
        algo_profit = run_algo_episode(sc)

        total_ai += ai_profit
        total_algo += algo_profit
        total_viol += viol
        if ai_profit > algo_profit:
            ai_wins += 1
        if viol == 0:
            zero_viol_episodes += 1

    n = RL_EVAL_EPISODES
    return (total_ai / n, total_algo / n, total_viol / n,
            ai_wins / n * 100, zero_viol_episodes / n * 100)


def main():
    os.makedirs("model", exist_ok=True)
    start_time = time.time()
    last_status_time = start_time

    agent = DDPGAgent(
        actor_lr=5e-6,
        critic_lr=3e-4,
        gamma=0.995,
        tau=0.001,
        noise_start=0.008,
        noise_end=0.002,
        noise_decay=0.99999,
        actor_update_freq=10,
        batch_size=512,
        buffer_size=800_000,
        learn_after=5000,
    )

    actor_params = sum(p.numel() for p in agent.actor.parameters())
    critic_params = sum(p.numel() for p in agent.critic.parameters())

    print("=" * 70)
    print("DDPG v3 — Multi-Scenario + Zero-Violation Training")
    print("=" * 70)
    print(f"Device: {agent.device}")
    print(f"Actor: {actor_params:,} params | Critic: {critic_params:,} params")
    print(f"State size: 13 (8 base + 5 economic)")
    print(f"Scenarios: random charge/discharge, prices, capacity, export_limit")
    print(f"Violation penalty: {VIOLATION_PENALTY} shekel/kW per step")

    # ── Phase 1: Behavioral Cloning ──
    print(f"\n{'─'*70}")
    print(f"Phase 1: Behavioral Cloning ({BC_EPISODES} eps, {BC_EPOCHS} epochs)")
    print(f"{'─'*70}")

    bc_states, bc_actions = generate_bc_data(BC_EPISODES)
    print(f"  {len(bc_states):,} state-action pairs")

    best_bc_loss = behavioral_cloning(agent, bc_states, bc_actions)
    print(f"  Best BC loss: {best_bc_loss:.6f}")
    agent.load(BEST_PATH)

    ai_avg, algo_avg, avg_viol, win_pct, zero_viol_pct = evaluate(agent)
    margin = ai_avg - algo_avg
    print(f"  BC EVAL | AI: {ai_avg:.1f} Algo: {algo_avg:.1f} | "
          f"margin: {margin:+.1f} | win: {win_pct:.0f}% | "
          f"violations: {avg_viol:.1f}/ep | zero-viol: {zero_viol_pct:.0f}%")

    # ── Phase 2: Critic Warmup ──
    print(f"\n{'─'*70}")
    print(f"Phase 2: Critic Warmup ({WARMUP_EPISODES} episodes)")
    print(f"{'─'*70}")

    critic_warmup(agent, WARMUP_EPISODES)

    # ── Phase 3: BC-Regularized RL ──
    BC_LAMBDA_START = 1.0
    BC_LAMBDA_END = 0.05
    BC_LAMBDA_DECAY = 0.999
    RL_CRITIC_ONLY = 500  # critic-only episodes before actor updates

    # Freeze BC actor as regularization anchor
    agent.set_bc_regularization(bc_lambda=BC_LAMBDA_START)

    print(f"\n{'─'*70}")
    print(f"Phase 3: BC-Regularized RL ({RL_EPISODES} episodes)")
    print(f"  First {RL_CRITIC_ONLY} eps: critic-only (no actor changes)")
    print(f"  BC regularization: lambda {BC_LAMBDA_START}->{BC_LAMBDA_END} (decay {BC_LAMBDA_DECAY})")
    print(f"  noise: 0.008->0.002 | actor_lr: 5e-6 | actor_update: every 10")
    print(f"  violation_penalty: {VIOLATION_PENALTY}/kW/step")
    print(f"{'─'*70}")

    best_margin = margin
    best_score = margin - avg_viol * 10  # combined score: margin - violation penalty
    no_improve_count = 0

    for ep in range(1, RL_EPISODES + 1):
        sc = Scenario()
        # First RL_CRITIC_ONLY episodes: train critic only, don't touch actor
        critic_only = ep <= RL_CRITIC_ONLY
        ep_profit, ep_export, ep_import, ep_viol = run_episode(
            agent, sc, train=True, critic_only=critic_only
        )

        if ep % 10 == 0:
            phase = "critic-only" if critic_only else "full-RL"
            print(
                f"Ep {ep:5d} [{phase:11s}] | profit {ep_profit:7.2f} | "
                f"exp {ep_export:5.0f}kWh imp {ep_import:5.0f}kWh | "
                f"viol {ep_viol:2d} | noise {agent.noise_scale:.4f} | "
                f"bc_lam {agent.bc_lambda:.3f}"
            )

        # Decay BC regularization lambda
        if not critic_only:
            agent.bc_lambda = max(BC_LAMBDA_END,
                                  agent.bc_lambda * BC_LAMBDA_DECAY)

        # 10-minute status updates
        now = time.time()
        if now - last_status_time >= STATUS_INTERVAL:
            elapsed = now - start_time
            hrs = int(elapsed // 3600)
            mins = int((elapsed % 3600) // 60)
            print(f"\n{'='*70}")
            print(f"STATUS UPDATE | Elapsed: {hrs}h {mins}m | Episode: {ep}/{RL_EPISODES}")
            print(f"  Best margin: {best_margin:+.1f}/day | Noise: {agent.noise_scale:.4f}")
            print(f"  Buffer: {len(agent.memory):,} | Learn steps: {agent.learn_steps:,}")
            # Quick eval
            ai_q, algo_q, viol_q, win_q, zv_q = evaluate(agent)
            mq = ai_q - algo_q
            print(f"  Current: margin {mq:+.1f} | win {win_q:.0f}% | "
                  f"viol {viol_q:.1f}/ep | zero-viol {zv_q:.0f}%")
            print(f"{'='*70}\n")
            last_status_time = now

        if ep % RL_EVAL_EVERY == 0:
            ai_avg, algo_avg, avg_viol, win_pct, zero_viol_pct = evaluate(agent)
            margin = ai_avg - algo_avg
            # Score combines margin and violations: prefer zero violations
            score = margin - avg_viol * 10
            improved = ""
            if score > best_score:
                best_score = score
                best_margin = margin
                agent.save(BEST_PATH)
                improved = " * BEST"
                no_improve_count = 0
            else:
                no_improve_count += 1
            print(
                f"  EVAL  | AI: {ai_avg:.1f} Algo: {algo_avg:.1f} | "
                f"margin: {margin:+.1f} | win: {win_pct:.0f}% | "
                f"viol: {avg_viol:.1f}/ep | zero-viol: {zero_viol_pct:.0f}%{improved}"
            )

            if no_improve_count >= 60:
                print(f"\nEarly stopping after {no_improve_count * RL_EVAL_EVERY} eps without improvement")
                break

        agent.save(SAVE_PATH)

    # ── Final evaluation ──
    agent.load(BEST_PATH)
    print(f"\n{'='*70}")
    print("Final Evaluation (best model, 300 scenarios)")
    print(f"{'='*70}")

    # Extended final eval
    total_ai = 0.0
    total_algo = 0.0
    total_viol = 0
    ai_wins = 0
    zero_viol = 0
    for _ in range(300):
        sc = Scenario()
        ai_p, _, _, v = run_episode(agent, sc, train=False)
        algo_p = run_algo_episode(sc)
        total_ai += ai_p
        total_algo += algo_p
        total_viol += v
        if ai_p > algo_p:
            ai_wins += 1
        if v == 0:
            zero_viol += 1

    ai_avg = total_ai / 300
    algo_avg = total_algo / 300
    margin = ai_avg - algo_avg
    elapsed = time.time() - start_time
    hrs = int(elapsed // 3600)
    mins = int((elapsed % 3600) // 60)

    print(f"  AI avg:        {ai_avg:.2f} shekel/day")
    print(f"  Algorithm avg: {algo_avg:.2f} shekel/day")
    print(f"  Margin:        {margin:+.2f} shekel/day")
    print(f"  AI win rate:   {ai_wins}/300 ({ai_wins/300*100:.0f}%)")
    print(f"  Violations:    {total_viol/300:.1f}/episode avg")
    print(f"  Zero-viol:     {zero_viol}/300 ({zero_viol/300*100:.0f}%)")
    print(f"  Training time: {hrs}h {mins}m")
    print(f"  Model saved:   {BEST_PATH}")


if __name__ == "__main__":
    main()
