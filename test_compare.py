"""Quick comparison test: AI vs Algorithm on identical data."""
import math
import random
import json

from PvDevice.pv_device import PVDevice
from StorageDevice.storage_device import StorageDevice
from MeterDevice.meter_device import MeterDevice
from System.system import System

from AIController.ddpg_agent import DDPGAgent, scale_action
from AIController.state import build_state
from AIController.reward import EXPORT_PRICE, IMPORT_PRICE, CYCLING_COST, compute_reward
from AIController.rule_based_controller import rule_based_step

DT_SECONDS = 900

def create_system(soc_init=50):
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

def pv_limit_for_compliance(batt_cmd, storage, load, exp_limit):
    dt_hours = DT_SECONDS / 3600.0
    if batt_cmd > 0:
        remaining_kwh = (storage.soc_max - storage.soc) / 100.0 * storage.capacity_kwh
        max_power = remaining_kwh / dt_hours if dt_hours > 0 else 0
        eff_charge = min(batt_cmd, storage.max_charge_kw, max_power)
    else:
        eff_charge = 0.0
    return exp_limit + load + eff_charge


def run_comparison(sun_peak, load_base, export_limit, soc_init=50):
    seed = random.randint(0, 2**31)
    day_data = []
    random.seed(seed)
    for step in range(96):
        sun = sun_profile(step, sun_peak)
        load = load_profile(step, load_base)
        day_data.append((sun, load))

    results = {}
    for mode in ("algorithm", "ai"):
        sys = create_system(soc_init)
        profit = 0.0
        violations = 0
        total_export = 0.0
        total_import = 0.0
        total_batt_cost = 0.0

        for step, (sun, load) in enumerate(day_data):
            hour = step * 0.25
            if mode == "ai":
                state = build_state(sun, load, sys.storage.soc, sys.storage, hour, export_limit)
                raw_action = agent.select_action(state, explore=False)
                batt_cmd = scale_action(raw_action)
                pv_lim = pv_limit_for_compliance(batt_cmd, sys.storage, load, export_limit)
            else:
                sys.pv.update_sun(sun)
                batt_cmd, pv_lim = rule_based_step(
                    sun, load, sys.storage.soc, sys.storage, export_limit, DT_SECONDS
                )

            sys.pv.update_sun(sun)
            sys.pv.set_limit(min(200, pv_lim))
            sys.storage.set_power(batt_cmd)
            sys.set_load(load)
            grid = sys.step(dt_seconds=DT_SECONDS)

            actual_battery = sys.storage.ac_storage_kw
            total_batt_cost += abs(actual_battery) * CYCLING_COST * 0.25

            if grid >= 0:
                step_money = grid * EXPORT_PRICE * 0.25
                total_export += grid * 0.25
            else:
                step_money = grid * IMPORT_PRICE * 0.25
                total_import += abs(grid) * 0.25
            profit += step_money

            if grid > export_limit + 0.1:
                violations += 1

        results[mode] = {
            "profit": round(profit, 2),
            "battery_cost": round(total_batt_cost, 2),
            "net_profit": round(profit - total_batt_cost, 2),
            "export_kwh": round(total_export, 1),
            "import_kwh": round(total_import, 1),
            "violations": violations,
            "final_soc": round(sys.storage.soc, 1),
        }
    return results


# Load AI model
import os
agent = DDPGAgent()
MODEL_BEST = "model/ems_ddpg_best.pth"
MODEL_LATEST = "model/ems_ddpg.pth"
if os.path.exists(MODEL_BEST):
    agent.load(MODEL_BEST)
    print(f"Loaded: {MODEL_BEST}")
elif os.path.exists(MODEL_LATEST):
    agent.load(MODEL_LATEST)
    print(f"Loaded: {MODEL_LATEST}")

# Run multiple scenarios
scenarios = [
    {"sun_peak": 120, "load_base": 25, "export_limit": 50, "label": "Typical (sun=120, load=25, limit=50)"},
    {"sun_peak": 180, "load_base": 15, "export_limit": 50, "label": "High PV, low load (sun=180, load=15, limit=50)"},
    {"sun_peak": 80, "load_base": 40, "export_limit": 50, "label": "Low PV, high load (sun=80, load=40, limit=50)"},
    {"sun_peak": 150, "load_base": 30, "export_limit": 30, "label": "Tight limit (sun=150, load=30, limit=30)"},
    {"sun_peak": 100, "load_base": 20, "export_limit": 70, "label": "Loose limit (sun=100, load=20, limit=70)"},
]

print("\n" + "="*80)
print("AI vs Algorithm Comparison — Same Data, Same Starting SOC (50%)")
print("="*80)

ai_wins = 0
algo_wins = 0
total_ai_net = 0.0
total_algo_net = 0.0

for sc in scenarios:
    r = run_comparison(sc["sun_peak"], sc["load_base"], sc["export_limit"])
    ai = r["ai"]
    algo = r["algorithm"]
    diff = ai["net_profit"] - algo["net_profit"]
    winner = "AI" if diff > 0 else "ALGO"
    if diff > 0:
        ai_wins += 1
    else:
        algo_wins += 1
    total_ai_net += ai["net_profit"]
    total_algo_net += algo["net_profit"]

    print(f"\n{sc['label']}")
    print(f"  Algorithm: net={algo['net_profit']:7.2f} | grid={algo['profit']:7.2f} | wear={algo['battery_cost']:5.2f} | exp={algo['export_kwh']:6.1f}kWh | imp={algo['import_kwh']:6.1f}kWh | viol={algo['violations']:2d} | SOC={algo['final_soc']}%")
    print(f"  AI (DDPG): net={ai['net_profit']:7.2f} | grid={ai['profit']:7.2f} | wear={ai['battery_cost']:5.2f} | exp={ai['export_kwh']:6.1f}kWh | imp={ai['import_kwh']:6.1f}kWh | viol={ai['violations']:2d} | SOC={ai['final_soc']}%")
    print(f"  Diff: {diff:+.2f} shekel (net) → {winner} wins")

print(f"\n{'='*80}")
print(f"NET TOTAL: AI={total_ai_net:.2f} | Algorithm={total_algo_net:.2f} | Diff={total_ai_net-total_algo_net:+.2f}")
print(f"Score: AI {ai_wins} — Algorithm {algo_wins}")
print(f"{'='*80}")
