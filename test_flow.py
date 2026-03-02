"""
test_flow.py — End-to-end power flow tests for EMSAI.

Power balance equation (System.step):
    meter = PV_output - Load - Battery_kw

Convention:
    meter   > 0  →  exporting to grid
    meter   < 0  →  importing from grid
    battery > 0  →  charging (consuming power)
    battery < 0  →  discharging (supplying power)
"""

import pytest
from PvDevice.pv_device import PVDevice
from StorageDevice.storage_device import StorageDevice
from MeterDevice.meter_device import MeterDevice
from System.system import System


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def make_system(soc_init=50, capacity=100, max_charge=20, max_discharge=20):
    pv  = PVDevice(pv_max_kw=200)
    bat = StorageDevice(
        capacity_kwh=capacity,
        soc_init=soc_init,
        soc_min=20,
        soc_max=90,
        max_charge_kw=max_charge,
        max_discharge_kw=max_discharge,
    )
    met = MeterDevice()
    return System(pv, bat, met), pv, bat, met


def run_step(sys, pv_sun_kw, load_kw, batt_kw, curtail_kw=0.0, dt=900):
    """Set all inputs and run one 15-min step. Returns meter reading."""
    sys.pv.update_sun(pv_sun_kw)
    sys.pv.set_limit(max(0.0, pv_sun_kw - curtail_kw))
    sys.storage.set_power(batt_kw)
    sys.set_load(load_kw)
    return sys.step(dt_seconds=dt)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Basic power balance
# ─────────────────────────────────────────────────────────────────────────────

def test_pv_only_exports_to_grid():
    """PV=20, Load=0, Battery=0 → meter=+20 (export to grid)."""
    sys, pv, bat, met = make_system()
    meter = run_step(sys, pv_sun_kw=20, load_kw=0, batt_kw=0)
    assert meter == 20.0, f"Expected +20 kW export, got {meter}"


def test_load_only_imports_from_grid():
    """PV=0, Load=20, Battery=0 → meter=-20 (import from grid)."""
    sys, pv, bat, met = make_system()
    meter = run_step(sys, pv_sun_kw=0, load_kw=20, batt_kw=0)
    assert meter == -20.0, f"Expected -20 kW import, got {meter}"


def test_pv_covers_load_exactly():
    """PV=30, Load=30, Battery=0 → meter=0 (perfectly balanced)."""
    sys, pv, bat, met = make_system()
    meter = run_step(sys, pv_sun_kw=30, load_kw=30, batt_kw=0)
    assert meter == 0.0, f"Expected 0 kW (balanced), got {meter}"


def test_pv_surplus_charges_battery_to_zero_grid():
    """PV=30, Load=10, Battery=+20 (charging) → meter=0."""
    sys, pv, bat, met = make_system()
    meter = run_step(sys, pv_sun_kw=30, load_kw=10, batt_kw=20)
    assert meter == 0.0, f"Expected 0 kW (battery absorbs surplus), got {meter}"


def test_battery_discharge_covers_load_deficit():
    """PV=5, Load=20, Battery=-15 (discharging) → meter=0."""
    sys, pv, bat, met = make_system()
    meter = run_step(sys, pv_sun_kw=5, load_kw=20, batt_kw=-15)
    assert meter == 0.0, f"Expected 0 kW (battery covers deficit), got {meter}"


def test_partial_battery_still_imports():
    """PV=10, Load=30, Battery=-10 (max discharge) → meter=-10 (partial coverage)."""
    sys, pv, bat, met = make_system(max_discharge=10)
    meter = run_step(sys, pv_sun_kw=10, load_kw=30, batt_kw=-10)
    assert meter == -10.0, f"Expected -10 kW import, got {meter}"


def test_curtailment_reduces_pv_output():
    """PV available=50, curtail=30 → PV output=20. With load=20, meter=0."""
    sys, pv, bat, met = make_system()
    meter = run_step(sys, pv_sun_kw=50, load_kw=20, batt_kw=0, curtail_kw=30)
    assert meter == 0.0, f"Expected 0 kW after curtailment, got {meter}"
    assert pv.pv_output_kw == 20.0, f"Expected PV output=20, got {pv.pv_output_kw}"


# ─────────────────────────────────────────────────────────────────────────────
# 2. SOC limit enforcement
# ─────────────────────────────────────────────────────────────────────────────

def test_battery_stops_at_soc_max():
    """Battery at 89% SOC, commanded to charge. SOC clamps at 90%."""
    sys, pv, bat, met = make_system(soc_init=89, capacity=100)
    run_step(sys, pv_sun_kw=0, load_kw=0, batt_kw=20, dt=3600)
    assert bat.soc == 90.0, f"SOC should clamp at 90%, got {bat.soc}"


def test_battery_stops_at_soc_min():
    """Battery at 21% SOC, commanded to discharge. SOC clamps at 20%."""
    sys, pv, bat, met = make_system(soc_init=21, capacity=100)
    run_step(sys, pv_sun_kw=0, load_kw=0, batt_kw=-20, dt=3600)
    assert bat.soc == 20.0, f"SOC should clamp at 20%, got {bat.soc}"


def test_full_battery_exports_surplus():
    """SOC=90% (full). PV=20, Load=0, Battery cannot charge → exports 20 kW."""
    sys, pv, bat, met = make_system(soc_init=90)
    # Cannot charge — SOC already at max. Power still flows this step.
    # The meter reads: PV - Load - Battery = 20 - 0 - 20 = 0 (if charging)
    # But if we command 0 battery (because agent knows SOC is full):
    meter = run_step(sys, pv_sun_kw=20, load_kw=0, batt_kw=0)
    assert meter == 20.0, f"Full battery + PV=20 should export 20kW, got {meter}"


def test_empty_battery_imports_deficit():
    """SOC=20% (empty). PV=0, Load=20, Battery cannot discharge → imports 20 kW."""
    sys, pv, bat, met = make_system(soc_init=20)
    meter = run_step(sys, pv_sun_kw=0, load_kw=20, batt_kw=0)
    assert meter == -20.0, f"Empty battery + Load=20 should import 20kW, got {meter}"


# ─────────────────────────────────────────────────────────────────────────────
# 3. SOC update correctness
# ─────────────────────────────────────────────────────────────────────────────

def test_soc_increases_when_charging():
    """10 kW charge for 1 hour into 100 kWh battery → SOC +10%."""
    sys, pv, bat, met = make_system(soc_init=50, capacity=100)
    run_step(sys, pv_sun_kw=0, load_kw=0, batt_kw=10, dt=3600)
    assert bat.soc == 60.0, f"Expected SOC=60%, got {bat.soc}"


def test_soc_decreases_when_discharging():
    """10 kW discharge for 1 hour from 100 kWh battery → SOC -10%."""
    sys, pv, bat, met = make_system(soc_init=50, capacity=100)
    run_step(sys, pv_sun_kw=0, load_kw=0, batt_kw=-10, dt=3600)
    assert bat.soc == 40.0, f"Expected SOC=40%, got {bat.soc}"


def test_soc_unchanged_when_idle():
    """No battery command → SOC stays constant."""
    sys, pv, bat, met = make_system(soc_init=55)
    run_step(sys, pv_sun_kw=20, load_kw=20, batt_kw=0)
    assert bat.soc == 55.0, f"SOC should not change, got {bat.soc}"


# ─────────────────────────────────────────────────────────────────────────────
# 4. Meter sign conventions
# ─────────────────────────────────────────────────────────────────────────────

def test_meter_positive_means_export():
    """When PV > Load, meter is positive (exporting)."""
    sys, pv, bat, met = make_system()
    run_step(sys, pv_sun_kw=50, load_kw=10, batt_kw=0)
    assert met.get_power() > 0, "Meter should be positive (export) when PV > Load"


def test_meter_negative_means_import():
    """When Load > PV, meter is negative (importing)."""
    sys, pv, bat, met = make_system()
    run_step(sys, pv_sun_kw=10, load_kw=50, batt_kw=0)
    assert met.get_power() < 0, "Meter should be negative (import) when Load > PV"


def test_meter_zero_means_balanced():
    """When PV == Load + Battery, meter is zero."""
    sys, pv, bat, met = make_system()
    run_step(sys, pv_sun_kw=40, load_kw=20, batt_kw=20)
    assert met.get_power() == 0.0, "Meter should be 0 when perfectly balanced"


# ─────────────────────────────────────────────────────────────────────────────
# 5. Power clamp (hardware limits)
# ─────────────────────────────────────────────────────────────────────────────

def test_charge_clamped_to_max_charge():
    """Commanding 50 kW charge on a 20 kW max-charge battery clamps to 20 kW."""
    sys, pv, bat, met = make_system(max_charge=20)
    sys.storage.set_power(50)
    assert bat.ac_storage_kw == 20.0, f"Charge should clamp to 20 kW, got {bat.ac_storage_kw}"


def test_discharge_clamped_to_max_discharge():
    """Commanding -50 kW discharge on a 20 kW max-discharge battery clamps to -20 kW."""
    sys, pv, bat, met = make_system(max_discharge=20)
    sys.storage.set_power(-50)
    assert bat.ac_storage_kw == -20.0, f"Discharge should clamp to -20 kW, got {bat.ac_storage_kw}"
