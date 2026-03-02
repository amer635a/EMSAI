# EMSAI DQN Controller Design

## Goal

Train a DQN neural network to control **PV curtailment** and **battery charge/discharge** to keep grid export below a configurable **export limit**.

Example: if sun = 50 kW and export_limit = 10 kW, the NN must curtail PV and/or charge the battery so that `grid = PV_output - Load - Battery <= 10 kW`.

---

## System Physics

| Parameter | Value |
|---|---|
| PV max | 200 kW |
| Battery capacity | 100 kWh |
| SOC range | 20% - 90% (70 kWh usable) |
| Max charge / discharge | 20 kW |
| Timestep | 900s (15 min) |
| Power balance | `grid = PV_output - Load - Battery` |
| Grid sign | + export (to grid), - import (from grid) |
| Battery sign | + charge (absorb), - discharge (supply) |
| PV output | `min(sun_kw, pv_set_kw, pv_max_kw)` |

**Key detail:** Actual battery power is computed from SOC change, not the commanded value. When SOC hits limits (20% or 90%), `ac_storage_kw` is set to 0 by the StorageDevice.

---

## State Space (7 inputs)

| # | Input | Raw Range | Normalization | Normalized Range | Why |
|---|---|---|---|---|---|
| 0 | sun_kw | 0 - 200 kW | / 200 | [0, 1] | Available solar irradiance |
| 1 | load_kw | 0 - 100 kW | / 200 | [0, 0.5] | House consumption |
| 2 | soc | 20 - 90% | (soc - 20) / 70 | [0, 1] | Battery level (0 = empty, 1 = full) |
| 3 | export_limit | 0 - 50 kW | / 200 | [0, 0.25] | The constraint the NN must respect |
| 4 | surplus (sun - load) | -100 to +200 kW | / 200 | [-0.5, 1.0] | Net excess before any control action |
| 5 | eff_charge_headroom | 0 - 20 kW | / 20 | [0, 1] | How much battery can actually accept now |
| 6 | eff_discharge_headroom | 0 - 20 kW | / 20 | [0, 1] | How much battery can actually deliver now |

### Effective headroom calculation

```python
dt_hours = DT_SECONDS / 3600.0  # 0.25 hours

# Charge headroom: kW battery can absorb this timestep
energy_to_full = ((soc_max - soc) / 100.0) * capacity_kwh
eff_charge_headroom = max(0, min(max_charge_kw, energy_to_full / dt_hours))

# Discharge headroom: kW battery can deliver this timestep
energy_to_empty = ((soc - soc_min) / 100.0) * capacity_kwh
eff_discharge_headroom = max(0, min(max_discharge_kw, energy_to_empty / dt_hours))
```

### Why these inputs

- **sun, load**: Raw environmental conditions
- **soc**: Determines what battery actions are physically possible
- **export_limit**: The constraint - without it the NN can't generalize across different limits
- **surplus**: Pre-computed `sun - load`. Positive = potential export violation. Saves the NN from learning subtraction
- **headroom (2)**: SOC-aware charge/discharge limits. Tells the NN what the battery can actually do right now

---

## Action Space (65 discrete actions = 5 PV x 13 Battery)

### PV limit levels (5)

| Level | PV Limit (kW) | Meaning |
|---|---|---|
| 0 | 200 | No curtailment (full solar) |
| 1 | 150 | 25% curtailed |
| 2 | 100 | 50% curtailed |
| 3 | 50 | 75% curtailed |
| 4 | 0 | Full curtailment (PV off) |

### Battery command levels (13)

| Level | Command (kW) | Meaning |
|---|---|---|
| 0 | +20 | Max charge |
| 1 | +16 | |
| 2 | +12 | |
| 3 | +8 | |
| 4 | +4 | |
| 5 | +2 | Min meaningful charge |
| 6 | 0 | Idle |
| 7 | -2 | Min meaningful discharge |
| 8 | -4 | |
| 9 | -8 | |
| 10 | -12 | |
| 11 | -16 | |
| 12 | -20 | Max discharge |

Battery levels are denser near zero because small adjustments near zero-export are the most common and valuable operating point.

### Action decoding

```
action_index = pv_idx * 13 + batt_idx

Example:
  action  0 = PV=200, Batt=+20  (no curtail, max charge)
  action  6 = PV=200, Batt=0    (no curtail, idle)
  action 12 = PV=200, Batt=-20  (no curtail, max discharge)
  action 13 = PV=150, Batt=+20  (25% curtail, max charge)
  action 64 = PV=0,   Batt=-20  (full curtail, max discharge)
```

---

## Network Architecture (Dueling Double DQN)

```
State (7)
    |
Linear(7, 256) -> ReLU
    |
Linear(256, 256) -> ReLU
    |
    +---------------------------+
    |                           |
Value Stream             Advantage Stream
Linear(256, 128)->ReLU   Linear(256, 128)->ReLU
Linear(128, 1) -> V(s)  Linear(128, 65) -> A(s,a)
    |                           |
    +---------------------------+
    |
Q(s,a) = V(s) + A(s,a) - mean(A)
```

- **~141K parameters**
- **Dueling**: Separates "how good is this state" from "which action is better". Helps in states where all actions are bad (e.g., full battery + high surplus)
- **Double DQN**: Online net selects best action, target net evaluates it. Reduces overestimation bias
- **Huber loss** (SmoothL1) instead of MSE for stability

---

## Reward Function

```
reward = R_export + R_closeness + R_curtailment + R_charge + R_soc
```

### Reward Components

| Component | Condition | Formula | Range | Priority |
|---|---|---|---|---|
| **R_export** | grid <= export_limit | **+1.0** | +1.0 | PRIMARY |
| **R_export** | grid > export_limit | **-0.5 x (grid - limit)** | -0.5 to -inf | PRIMARY |
| **R_closeness** | grid in [0, limit] and sun > 0 | **+0.3 x (grid / limit)** | 0 to +0.3 | Secondary |
| **R_curtailment** | PV curtailed while SOC < max | **-0.05 x curtailed x soc_headroom** (capped -0.3) | -0.3 to 0 | Secondary |
| **R_charge** | Battery charging during surplus | **+0.1 x (charge_kw / 20)** | 0 to +0.1 | Tertiary |
| **R_soc** | SOC deviation from midpoint (55%) | **-0.05 x abs(soc_norm - 0.5)** | -0.025 to 0 | Tertiary |

### Why rewards don't conflict

Export violation penalty (-0.5 per kW over) always outweighs the anti-curtailment penalty (max -0.3). The NN will **never** prefer violating the export limit over curtailing PV.

---

## Reward Scenario Table

| # | Scenario | Sun | Load | Limit | Grid | Curtailed | SOC | Total Reward | Explanation |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **Perfect: export at limit** | 50 | 30 | 10 | 10 | 0 | 55% | **+1.3** | Exporting exactly at limit, no waste |
| 2 | **Good: export under limit** | 50 | 30 | 10 | 5 | 0 | 55% | **+1.15** | Compliant but under-utilizing allowed export |
| 3 | **Battery absorbs surplus** | 50 | 30 | 10 | 0 | 0 | 55% | **+1.1** | Compliant, battery charging, not using export allowance |
| 4 | **Violation: 5 kW over** | 80 | 30 | 10 | 15 | 0 | 90% | **-2.5** | Battery full, still penalized for violation |
| 5 | **Severe violation: 30 kW over** | 80 | 30 | 10 | 40 | 0 | 90% | **-15.0** | Heavy proportional penalty |
| 6 | **Curtailed but battery had room** | 50 | 30 | 10 | 10 | 10 | 50% | **+1.05** | Compliant but wasted 10 kW solar unnecessarily |
| 7 | **Curtailed, battery full (OK)** | 50 | 30 | 10 | 10 | 10 | 90% | **+1.28** | Curtailment was necessary, no waste penalty |
| 8 | **Nighttime, battery discharge** | 0 | 30 | 10 | -10 | 0 | 55% | **+1.0** | No export, no sun. Compliant. |
| 9 | **Nighttime, idle** | 0 | 30 | 10 | -30 | 0 | 55% | **+1.0** | Importing from grid. No export issue. |
| 10 | **Massive surplus, must curtail** | 150 | 20 | 10 | 10 | 100 | 50% | **+1.1** | 130 kW surplus. Only 20 kW battery + 10 kW export = 30 kW used. Must curtail 100 kW. |

---

## Training Strategy

### Hyperparameters

| Parameter | Value |
|---|---|
| Episodes | 5,000 |
| Steps per episode | 96 (= 24 hours at 15-min intervals) |
| Total steps | ~480,000 |
| Epsilon start | 1.0 |
| Epsilon end | 0.01 |
| Epsilon decay | 0.99997 per step |
| Learning rate | 1e-3 (Adam) |
| Gamma (discount) | 0.95 |
| Batch size | 256 |
| Replay buffer size | 300,000 |
| Learn after | 2,000 steps (~21 episodes) |
| Target net update | Hard copy every 500 steps |
| Gradient clipping | max_norm = 10 |

### Epsilon schedule

```
Step   50,000 (episode ~520):  epsilon ~ 0.22  (still exploring)
Step  100,000 (episode ~1040): epsilon ~ 0.05  (mostly exploiting)
Step  200,000 (episode ~2080): epsilon ~ 0.002 (near-greedy)
```

### Episode randomization

Each episode simulates one 24-hour day with random conditions:

| Parameter | Range | Distribution |
|---|---|---|
| Export limit | 0 - 50 kW | Uniform |
| Sun peak | 20 - 180 kW | Uniform |
| Load base | 5 - 40 kW | Uniform |
| Initial SOC | 20 - 90% | Uniform |

Sun follows a bell curve (peak at noon), load follows a residential pattern (morning/evening peaks) with noise.

### Evaluation

Every 50 episodes, run 20 evaluation episodes (no epsilon, no learning):
- Track average reward per step
- Track export violation rate (% of steps where grid > limit)
- Save best model when avg reward improves

---

## File Structure

```
EMSAI/
  AIController/
    README.md           <-- This file
    dqn_agent.py        <-- DQN network, ReplayMemory, Agent class
    reward.py           <-- compute_reward() function
    action_space.py     <-- PV_LEVELS, BATT_LEVELS, decode_action()
    state.py            <-- build_state() with normalization
  model/
    ems_dqn_best.pth    <-- Best evaluation checkpoint
    ems_dqn.pth         <-- Latest checkpoint
  train_dqn.py          <-- Offline training script
  dashboard.py          <-- Flask dashboard (extend with AI toggle + export_limit)
```

---

## Dashboard Integration (after training)

1. Add **export_limit** slider to dashboard controls
2. Add **AI toggle** button (manual vs AI control)
3. When AI is on, `/api/step` calls `agent.select_action(state)` instead of using manual sliders
4. Add **PV Limit** display to charts (shows AI curtailment decisions)
5. The AI controls both `pv.set_limit()` and `storage.set_power()` — currently the dashboard only controls battery
