import os
import math
import random

from flask import Flask, render_template, jsonify, request

from PvDevice.pv_device import PVDevice
from StorageDevice.storage_device import StorageDevice
from MeterDevice.meter_device import MeterDevice
from System.system import System

from AIController.ddpg_agent import DDPGAgent, scale_action
from AIController.state import build_state
from AIController.reward import (
    compute_reward,
    EXPORT_PRICE as DEFAULT_EXPORT_PRICE,
    IMPORT_PRICE as DEFAULT_IMPORT_PRICE,
    CYCLING_COST as DEFAULT_CYCLING_COST,
    BATTERY_CAPACITY_KWH as DEFAULT_BATT_CAPACITY,
    BATTERY_PRICE as DEFAULT_BATT_PRICE,
    BATTERY_LIFECYCLE_CYCLES as DEFAULT_BATT_CYCLES,
)
from AIController.rule_based_controller import rule_based_step
from ChatBot.chat import ChatEngine

app = Flask(__name__)

DT_SECONDS = 900  # 15-minute timestep
MAX_HISTORY = 500

# ── Controllers ───────────────────────────────────────
agent = DDPGAgent()
# Control mode: "manual", "ai", "algorithm"
control_mode = "manual"

MODEL_BEST = "model/ems_ddpg_best.pth"
MODEL_LATEST = "model/ems_ddpg.pth"

if os.path.exists(MODEL_BEST):
    agent.load(MODEL_BEST)
    print(f"Loaded AI model: {MODEL_BEST}")
elif os.path.exists(MODEL_LATEST):
    agent.load(MODEL_LATEST)
    print(f"Loaded AI model: {MODEL_LATEST}")
else:
    print("No trained model found. AI will use random actions until trained.")

# ── Chatbot ──────────────────────────────────────────
chat_engine = ChatEngine()


# ── System ────────────────────────────────────────────
def create_system():
    pv = PVDevice(pv_max_kw=200)
    storage = StorageDevice(
        capacity_kwh=102.4, soc_init=50, soc_min=20, soc_max=90,
        max_charge_kw=20, max_discharge_kw=20
    )
    meter = MeterDevice()
    return System(pv, storage, meter)


system = create_system()
step_count = 0
cumulative_profit = 0.0
cumulative_battery_cost = 0.0
export_limit = 50.0  # default export limit kW

# ── Configurable prices & battery lifecycle ──────────
export_price = DEFAULT_EXPORT_PRICE   # 0.48 shekel/kWh
import_price = DEFAULT_IMPORT_PRICE   # 0.64 shekel/kWh
cycling_cost = DEFAULT_CYCLING_COST   # derived from lifecycle
batt_price = DEFAULT_BATT_PRICE       # 150000 shekel
batt_capacity_kwh = DEFAULT_BATT_CAPACITY  # 102.4 kWh
batt_cycles = DEFAULT_BATT_CYCLES     # 6500 cycles
history = {
    "time": [], "grid": [], "pv": [], "battery": [], "load": [], "soc": [],
    "profit": [], "export_limit": [],
}


def append_history():
    global step_count
    step_count += 1
    st = system.status()
    history["time"].append(step_count)
    history["grid"].append(round(st["export_kw"], 2))
    history["pv"].append(round(st["pv_kw"], 2))
    history["battery"].append(round(st["battery_kw"], 2))
    history["load"].append(round(st["load_kw"], 2))
    history["soc"].append(round(st["soc"], 2))
    history["profit"].append(round(cumulative_profit, 2))
    history["export_limit"].append(round(export_limit, 2))
    for key in history:
        history[key] = history[key][-MAX_HISTORY:]


# ── PV curtailment for export compliance ─────────────
def pv_limit_for_compliance(batt_cmd, storage, load, exp_limit, dt_seconds=DT_SECONDS):
    """Calculate PV limit that keeps grid <= export_limit.

    Accounts for effective battery charge (SOC-limited).
    grid = PV - load - battery, so PV_limit = export_limit + load + eff_charge.
    """
    dt_hours = dt_seconds / 3600.0
    if batt_cmd > 0:
        remaining_kwh = (storage.soc_max - storage.soc) / 100.0 * storage.capacity_kwh
        max_power = remaining_kwh / dt_hours if dt_hours > 0 else 0
        eff_charge = min(batt_cmd, storage.max_charge_kw, max_power)
    else:
        eff_charge = 0.0
    return exp_limit + load + eff_charge


# ── Day simulation helpers ────────────────────────────
day_sim_active = False
day_sim_step = 0
day_sun_peak = 0
day_load_base = 0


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


# ── Routes ────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/step", methods=["POST"])
def api_step():
    global day_sim_step, cumulative_profit, cumulative_battery_cost
    data = request.get_json(force=True, silent=True) or {}

    if day_sim_active:
        sun = sun_profile(day_sim_step, day_sun_peak)
        load = load_profile(day_sim_step, day_load_base)
        hour = day_sim_step * 0.25
        day_sim_step += 1
    else:
        sun = float(data.get("sun", 0))
        load = float(data.get("load", 0))
        hour = (step_count % 96) * 0.25

    controller_info = None

    if control_mode == "ai":
        state = build_state(sun, load, system.storage.soc, system.storage, hour, export_limit)
        raw_action = agent.select_action(state, explore=False)
        batt_cmd = scale_action(raw_action)

        pv_lim = pv_limit_for_compliance(batt_cmd, system.storage, load, export_limit)
        system.pv.update_sun(sun)
        system.pv.set_limit(min(200, pv_lim))
        system.storage.set_power(batt_cmd)
        system.set_load(load)
        grid = system.step(dt_seconds=DT_SECONDS)

        # Actual battery from power balance
        pv_output = system.pv.pv_output_kw
        actual_battery = pv_output - load - grid
        reward = compute_reward(grid, actual_battery, pv_output, load, export_limit)

        # Economic tracking
        if grid >= 0:
            step_money = grid * export_price * 0.25
        else:
            step_money = grid * import_price * 0.25
        step_batt_cost = abs(actual_battery) * cycling_cost * 0.25
        cumulative_profit += step_money
        cumulative_battery_cost += step_batt_cost

        controller_info = {
            "batt_cmd": round(batt_cmd, 1),
            "reward": round(reward, 3),
            "step_money": round(step_money, 3),
        }

    elif control_mode == "algorithm":
        # Rule-based EMS controller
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

        if grid >= 0:
            step_money = grid * export_price * 0.25
        else:
            step_money = grid * import_price * 0.25
        step_batt_cost = abs(actual_battery) * cycling_cost * 0.25
        cumulative_profit += step_money
        cumulative_battery_cost += step_batt_cost

        controller_info = {
            "batt_cmd": round(batt_cmd, 1),
            "pv_limit": round(pv_lim, 1),
            "step_money": round(step_money, 3),
            "strategy": "charge" if batt_cmd >= 0 else "dispatch",
        }

    else:
        # Manual mode
        battery = float(data.get("battery", 0))
        pv_lim = pv_limit_for_compliance(battery, system.storage, load, export_limit)
        system.pv.update_sun(sun)
        system.pv.set_limit(min(200, pv_lim))
        system.storage.set_power(battery)
        system.set_load(load)
        grid = system.step(dt_seconds=DT_SECONDS)

        # Track money even in manual mode
        if grid >= 0:
            step_money = grid * export_price * 0.25
        else:
            step_money = grid * import_price * 0.25
        pv_output = system.pv.pv_output_kw
        actual_battery = pv_output - load - grid
        step_batt_cost = abs(actual_battery) * cycling_cost * 0.25
        cumulative_profit += step_money
        cumulative_battery_cost += step_batt_cost

    append_history()

    st = system.status()
    resp = {
        "step": step_count,
        "status": st,
        "history": history,
        "control_mode": control_mode,
        "cumulative_profit": round(cumulative_profit, 2),
        "cumulative_battery_cost": round(cumulative_battery_cost, 2),
        "net_profit": round(cumulative_profit - cumulative_battery_cost, 2),
        "sun": round(sun, 2),
        "load": round(load, 2),
        "hour": round(hour, 2),
        "export_limit": export_limit,
        "export_price": export_price,
        "import_price": import_price,
        "cycling_cost": cycling_cost,
    }
    if controller_info:
        resp["controller_info"] = controller_info
    if day_sim_active:
        resp["day_sim_step"] = day_sim_step
        resp["day_sim_done"] = day_sim_step >= 96

    return jsonify(resp)


@app.route("/api/set_mode", methods=["POST"])
def set_mode():
    global control_mode
    data = request.get_json(force=True, silent=True) or {}
    mode = data.get("mode", "manual")
    if mode in ("manual", "ai", "algorithm"):
        control_mode = mode
    return jsonify({"control_mode": control_mode})


@app.route("/api/set_export_limit", methods=["POST"])
def set_export_limit_api():
    global export_limit
    data = request.get_json(force=True, silent=True) or {}
    export_limit = float(data.get("export_limit", 50))
    return jsonify({"export_limit": export_limit})


@app.route("/api/set_prices", methods=["POST"])
def set_prices_api():
    global export_price, import_price, cycling_cost
    global batt_price, batt_capacity_kwh, batt_cycles
    data = request.get_json(force=True, silent=True) or {}
    if "export_price" in data:
        export_price = float(data["export_price"])
    if "import_price" in data:
        import_price = float(data["import_price"])
    # Battery lifecycle params — recalculate cycling cost if any provided
    if "batt_price" in data:
        batt_price = float(data["batt_price"])
    if "batt_capacity_kwh" in data:
        batt_capacity_kwh = float(data["batt_capacity_kwh"])
    if "batt_cycles" in data:
        batt_cycles = int(data["batt_cycles"])
    if any(k in data for k in ("batt_price", "batt_capacity_kwh", "batt_cycles")):
        cycling_cost = batt_price / (batt_cycles * batt_capacity_kwh * 2)
    elif "cycling_cost" in data:
        cycling_cost = float(data["cycling_cost"])
    return jsonify({
        "export_price": export_price,
        "import_price": import_price,
        "cycling_cost": round(cycling_cost, 6),
        "batt_price": batt_price,
        "batt_capacity_kwh": batt_capacity_kwh,
        "batt_cycles": batt_cycles,
    })


@app.route("/api/day_sim", methods=["POST"])
def start_day_sim():
    global day_sim_active, day_sim_step, day_sun_peak, day_load_base
    global system, step_count, history, cumulative_profit, cumulative_battery_cost
    data = request.get_json(force=True, silent=True) or {}

    system = create_system()
    step_count = 0
    cumulative_profit = 0.0
    cumulative_battery_cost = 0.0
    history = {
        "time": [], "grid": [], "pv": [], "battery": [], "load": [], "soc": [],
        "profit": [], "export_limit": [],
    }

    day_sim_active = True
    day_sim_step = 0
    day_sun_peak = float(data.get("sun_peak", 120))
    day_load_base = float(data.get("load_base", 25))

    return jsonify({"status": "ok", "sun_peak": day_sun_peak, "load_base": day_load_base})


@app.route("/api/stop_day_sim", methods=["POST"])
def stop_day_sim():
    global day_sim_active
    day_sim_active = False
    return jsonify({"status": "ok"})


@app.route("/api/compare", methods=["POST"])
def api_compare():
    """Run Algorithm and AI on the exact same data, return side-by-side results."""
    data = request.get_json(force=True, silent=True) or {}
    sun_peak = float(data.get("sun_peak", 120))
    load_base = float(data.get("load_base", 25))
    exp_limit = float(data.get("export_limit", export_limit))
    num_days = int(data.get("days", 7))
    num_days = max(1, min(num_days, 30))  # clamp 1-30 days

    # Configurable system params
    pv_max = float(data.get("pv_max", 200))
    batt_capacity = float(data.get("batt_capacity", 102.4))
    soc_init = float(data.get("soc_init", 50))
    soc_min = float(data.get("soc_min", 20))
    soc_max = float(data.get("soc_max", 90))
    max_charge = float(data.get("max_charge", 20))
    max_discharge = float(data.get("max_discharge", 20))

    def create_compare_system():
        pv = PVDevice(pv_max_kw=pv_max)
        storage = StorageDevice(
            capacity_kwh=batt_capacity, soc_init=soc_init,
            soc_min=soc_min, soc_max=soc_max,
            max_charge_kw=max_charge, max_discharge_kw=max_discharge,
        )
        meter = MeterDevice()
        return System(pv, storage, meter)

    steps_per_day = 96
    total_steps = steps_per_day * num_days

    # Pre-generate identical sun/load for all steps (fixed seed per call)
    # Each day gets slight weather variation (±20% sun, ±15% load)
    seed = random.randint(0, 2**31)
    day_data = []
    random.seed(seed)
    for day in range(num_days):
        day_sun = sun_peak * random.uniform(0.8, 1.2)
        day_load = load_base * random.uniform(0.85, 1.15)
        for step_in_day in range(steps_per_day):
            sun = sun_profile(step_in_day, day_sun)
            load = load_profile(step_in_day, day_load)
            day_data.append((sun, load))

    results = {}
    for mode in ("algorithm", "ai"):
        sys = create_compare_system()
        profit = 0.0
        total_export_kwh = 0.0
        total_import_kwh = 0.0
        total_battery_cost = 0.0
        violations = 0
        hist = {"time": [], "grid": [], "pv": [], "battery": [], "load": [],
                "soc": [], "profit": [], "export_limit": []}

        for step, (sun, load) in enumerate(day_data):
            hour = (step % steps_per_day) * 0.25  # hour within day (0-24)

            if mode == "ai":
                state = build_state(sun, load, sys.storage.soc, sys.storage, hour, exp_limit)
                raw_action = agent.select_action(state, explore=False)
                batt_cmd = scale_action(raw_action)
                pv_lim = pv_limit_for_compliance(batt_cmd, sys.storage, load, exp_limit)
            else:
                sys.pv.update_sun(sun)
                batt_cmd, pv_lim = rule_based_step(
                    sun, load, sys.storage.soc, sys.storage, exp_limit, DT_SECONDS
                )

            sys.pv.update_sun(sun)
            sys.pv.set_limit(min(pv_max, pv_lim))
            sys.storage.set_power(batt_cmd)
            sys.set_load(load)
            grid = sys.step(dt_seconds=DT_SECONDS)

            pv_output = sys.pv.pv_output_kw
            actual_battery = pv_output - load - grid

            if grid >= 0:
                step_money = grid * export_price * 0.25
                total_export_kwh += grid * 0.25
            else:
                step_money = grid * import_price * 0.25
                total_import_kwh += abs(grid) * 0.25
            total_battery_cost += abs(actual_battery) * cycling_cost * 0.25
            profit += step_money

            if grid > exp_limit + 0.1:
                violations += 1

            st = sys.status()
            hist["time"].append(step + 1)
            hist["grid"].append(round(st["export_kw"], 2))
            hist["pv"].append(round(st["pv_kw"], 2))
            hist["battery"].append(round(st["battery_kw"], 2))
            hist["load"].append(round(st["load_kw"], 2))
            hist["soc"].append(round(st["soc"], 2))
            hist["profit"].append(round(profit - total_battery_cost, 2))
            hist["export_limit"].append(round(exp_limit, 2))

        results[mode] = {
            "profit": round(profit, 2),
            "export_kwh": round(total_export_kwh, 2),
            "import_kwh": round(total_import_kwh, 2),
            "export_revenue": round(total_export_kwh * export_price, 2),
            "import_cost": round(total_import_kwh * import_price, 2),
            "battery_cost": round(total_battery_cost, 2),
            "net_profit": round(profit - total_battery_cost, 2),
            "violations": violations,
            "final_soc": round(sys.storage.soc, 1),
            "history": hist,
        }

    return jsonify({
        "days": num_days,
        "sun_peak": sun_peak,
        "load_base": load_base,
        "export_limit": exp_limit,
        "export_price": export_price,
        "import_price": import_price,
        "cycling_cost": cycling_cost,
        "system": {
            "pv_max": pv_max,
            "batt_capacity": batt_capacity,
            "soc_init": soc_init,
            "soc_min": soc_min,
            "soc_max": soc_max,
            "max_charge": max_charge,
            "max_discharge": max_discharge,
        },
        "algorithm": results["algorithm"],
        "ai": results["ai"],
    })


@app.route("/api/reset", methods=["POST"])
def api_reset():
    global system, step_count, history, day_sim_active, day_sim_step
    global cumulative_profit, cumulative_battery_cost, export_limit, control_mode
    global export_price, import_price, cycling_cost
    global batt_price, batt_capacity_kwh, batt_cycles
    system = create_system()
    step_count = 0
    cumulative_profit = 0.0
    cumulative_battery_cost = 0.0
    day_sim_active = False
    day_sim_step = 0
    export_limit = 50.0
    control_mode = "manual"
    export_price = DEFAULT_EXPORT_PRICE
    import_price = DEFAULT_IMPORT_PRICE
    batt_price = DEFAULT_BATT_PRICE
    batt_capacity_kwh = DEFAULT_BATT_CAPACITY
    batt_cycles = DEFAULT_BATT_CYCLES
    cycling_cost = DEFAULT_CYCLING_COST
    history = {
        "time": [], "grid": [], "pv": [], "battery": [], "load": [], "soc": [],
        "profit": [], "export_limit": [],
    }
    return jsonify({"status": "ok"})


@app.route("/api/chat", methods=["POST"])
def api_chat():
    """NLP chatbot endpoint. Returns response with current system data."""
    data = request.get_json(force=True, silent=True) or {}
    message = data.get("message", "").strip()

    if not message:
        return jsonify({"response": "Please type a question.", "intent": None, "confidence": 0.0})

    st = system.status()
    system_data = {
        "export_kw": st["export_kw"],
        "pv_kw": st["pv_kw"],
        "battery_kw": st["battery_kw"],
        "soc": st["soc"],
        "load_kw": st["load_kw"],
        "cumulative_profit": cumulative_profit,
        "cumulative_battery_cost": cumulative_battery_cost,
        "net_profit": cumulative_profit - cumulative_battery_cost,
        "control_mode": control_mode,
        "export_limit": export_limit,
        "export_price": export_price,
        "import_price": import_price,
        "cycling_cost": cycling_cost,
        "step_count": step_count,
    }

    result = chat_engine.get_response(message, system_data)
    return jsonify(result)


if __name__ == "__main__":
    app.run(debug=True, port=5000)
