import math
import numpy as np

DT_SECONDS = 900


def build_state(sun_kw, load_kw, soc, storage, hour, export_limit=50.0):
    """Build normalized 8-element state vector.

    Args:
        sun_kw: current solar irradiance (kW)
        load_kw: current house load (kW)
        soc: battery SOC (20-90%)
        storage: StorageDevice instance
        hour: time of day (0-24)
        export_limit: max allowed grid export (kW), default 50

    Returns:
        8-element numpy array
    """
    dt_hours = DT_SECONDS / 3600.0

    # Effective charge headroom (kW battery can absorb this timestep)
    energy_to_full = ((storage.soc_max - soc) / 100.0) * storage.capacity_kwh
    eff_charge = max(0.0, min(storage.max_charge_kw, energy_to_full / dt_hours))

    # Effective discharge headroom (kW battery can deliver this timestep)
    energy_to_empty = ((soc - storage.soc_min) / 100.0) * storage.capacity_kwh
    eff_discharge = max(0.0, min(storage.max_discharge_kw, energy_to_empty / dt_hours))

    state = np.array([
        sun_kw / 200.0,                              # [0, 1]    solar
        load_kw / 200.0,                              # [0, 0.5]  load
        (soc - 20.0) / 70.0,                          # [0, 1]    SOC
        eff_charge / 20.0,                             # [0, 1]    charge headroom
        eff_discharge / 20.0,                          # [0, 1]    discharge headroom
        math.sin(2 * math.pi * hour / 24.0),          # [-1, 1]   time sin
        math.cos(2 * math.pi * hour / 24.0),          # [-1, 1]   time cos
        export_limit / 200.0,                          # [0, 0.5]  export limit
    ], dtype=np.float32)

    return state
