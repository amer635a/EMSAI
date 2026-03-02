"""
Rule-based EMS controller — translated from commercial SolarEdge-style algorithm.

Two strategies:
  1. Charge: absorb PV surplus into battery to stay under export limit
  2. Dispatch: discharge battery to cover load deficit (self-consumption)

Inputs:  pv_kw, load_kw, soc, storage device, export_limit
Outputs: battery_setpoint (kW), pv_limit (kW)
"""


def rule_based_step(pv_kw, load_kw, soc, storage, export_limit, dt_seconds=900):
    """Compute battery setpoint and PV limit using rule-based EMS.

    Returns:
        (battery_setpoint_kw, pv_limit_kw)

        battery_setpoint > 0 = charge, < 0 = discharge
    """
    dt_hours = dt_seconds / 3600.0

    # ── Battery limits (SOC-aware) ──
    if soc >= storage.soc_max:
        max_charge = 0.0
    else:
        remaining_kwh = (storage.soc_max - soc) / 100.0 * storage.capacity_kwh
        max_charge = min(storage.max_charge_kw, remaining_kwh / dt_hours if dt_hours > 0 else 0)

    if soc <= storage.soc_min:
        max_discharge = 0.0
    else:
        available_kwh = (soc - storage.soc_min) / 100.0 * storage.capacity_kwh
        max_discharge = min(storage.max_discharge_kw, available_kwh / dt_hours if dt_hours > 0 else 0)

    # ── Net surplus / deficit ──
    surplus = pv_kw - load_kw  # positive = excess PV, negative = deficit

    battery_setpoint = 0.0

    if surplus > 0:
        # ── CHARGE strategy ──
        # Priority: charge battery first, export the remainder.
        # Storing 1 kWh now saves 0.64 (avoided import) vs 0.48 (lost export)
        # minus 0.05 cycling = net +0.11 shekel/kWh profit.
        if max_charge > 0:
            # Battery not full — absorb as much surplus as possible
            battery_setpoint = min(surplus, max_charge)
        else:
            # Battery full — everything goes to grid (curtailed by PV limit)
            battery_setpoint = 0.0
    else:
        # ── DISPATCH strategy ──
        # Load exceeds PV. Discharge battery to reduce grid import.
        deficit = abs(surplus)
        battery_setpoint = -min(deficit, max_discharge)

    # ── PV limit for export compliance ──
    # grid = PV_output - load - battery, so PV_limit = export_limit + load + eff_charge
    eff_charge = max(0, battery_setpoint)  # only charging absorbs PV
    pv_limit = export_limit + load_kw + eff_charge

    return battery_setpoint, pv_limit
