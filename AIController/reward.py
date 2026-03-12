"""Economic reward for battery-only EMS control.

ALL MARGINAL: every reward component measures the battery's contribution
compared to "do nothing" (battery=0). This removes PV/load variance
so the agent focuses on what it can actually control.

Five components:
  1. Economic: money(actual_grid) - money(baseline_grid)
  2. Export bonus: marginal reward for reducing violation (0.5/kW)
  3. Export penalty: penalty for AVOIDABLE violations only (5.0/kW)
  4. Cycling cost: degradation per kWh throughput
  5. Self-consumption: bonus for charging battery from PV surplus
     (bridges temporal gap — storing now avoids expensive imports later)
     Calibrated to make charging during surplus reward-neutral:
     lost_export(0.48) + cycling(0.10) = 0.58 per kWh → SC=0.53
     so future discharge reward (+3.2/step) is pure profit for agent.

Export price: 0.48 shekel/kWh
Import price: 0.64 shekel/kWh
Battery: 102.4 kWh, 150,000 shekel, 6500 cycles → 0.1127 shekel/kWh throughput
Export bonus:  0.5 shekel per kW of violation reduced (marginal)
Export penalty: 5.0 shekel per kW of AVOIDABLE violation
Self-consumption: EXPORT_PRICE + CYCLING_COST (break-even shaping)
"""

EXPORT_PRICE = 0.48   # shekel/kWh
IMPORT_PRICE = 0.64   # shekel/kWh
BATTERY_CAPACITY_KWH = 102.4     # kWh total capacity
BATTERY_PRICE = 150000           # shekel total battery cost
BATTERY_LIFECYCLE_CYCLES = 6500  # rated full charge-discharge cycles
CYCLING_COST = BATTERY_PRICE / (BATTERY_LIFECYCLE_CYCLES * BATTERY_CAPACITY_KWH * 2)  # ≈ 0.1127 shekel/kWh
EXPORT_BONUS = 0.5    # marginal reward per kW of violation reduced
EXPORT_PENALTY = 5.0  # penalty per kW of avoidable violation
SELF_CONSUMPTION = EXPORT_PRICE + CYCLING_COST  # break-even shaping
MAX_CHARGE_KW = 25.0  # battery max charge capacity
DT_HOURS = 0.25       # 15-minute timestep


def _money(grid_kw):
    """Revenue (+) or cost (-) for a given grid power."""
    if grid_kw >= 0:
        return grid_kw * EXPORT_PRICE * DT_HOURS
    else:
        return grid_kw * IMPORT_PRICE * DT_HOURS


def compute_reward(grid_kw, battery_kw, pv_kw, load_kw, export_limit=100.0):
    """Compute battery's marginal value: economic + export compliance + cycling.

    All components are marginal (vs battery=0 baseline), so the agent
    is never punished for situations it can't physically change.

    Args:
        grid_kw: actual grid power (+ export / - import)
        battery_kw: actual battery power (+ charge / - discharge)
        pv_kw: actual PV output (kW)
        load_kw: house load (kW)
        export_limit: max allowed grid export (kW), default 50

    Returns:
        reward = marginal_profit + marginal_export + cycling_cost
    """
    # What grid would be without battery
    baseline_grid = pv_kw - load_kw

    # 1) Battery's marginal economic value
    marginal = _money(grid_kw) - _money(baseline_grid)

    # 2) Battery cycling cost (degradation)
    cycling = -abs(battery_kw) * CYCLING_COST * DT_HOURS

    # 3) Marginal export compliance: reward for reducing violation
    baseline_violation = max(0.0, baseline_grid - export_limit)
    actual_violation = max(0.0, grid_kw - export_limit)
    export_reward = EXPORT_BONUS * (baseline_violation - actual_violation)

    # 4) Penalty for AVOIDABLE violations only
    #    The battery can reduce grid by up to MAX_CHARGE_KW.
    #    min_possible_violation = what remains even if battery charges at max.
    #    Only penalize the portion the agent could have prevented.
    min_possible_violation = max(0.0, baseline_grid - export_limit - MAX_CHARGE_KW)
    avoidable_violation = max(0.0, actual_violation - min_possible_violation)
    export_penalty = -EXPORT_PENALTY * avoidable_violation

    # 5) Self-consumption: bonus for charging during PV surplus
    #    Learned from rule-based algorithm: storing surplus PV is profitable
    #    because avoided import (0.64) > lost export (0.48) - cycling (0.10).
    #    This shaping reward bridges the temporal credit gap so the AI
    #    doesn't avoid charging just because the immediate reward is negative.
    sc_bonus = 0.0
    if battery_kw > 0 and baseline_grid > 0:
        # Charging from PV surplus — only count kW actually absorbed from surplus
        stored_from_surplus = min(battery_kw, baseline_grid)
        sc_bonus = stored_from_surplus * SELF_CONSUMPTION * DT_HOURS

    return marginal + cycling + export_reward + export_penalty + sc_bonus
