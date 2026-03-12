import math
import numpy as np

DT_SECONDS = 900


def build_state(sun_kw, load_kw, soc, storage, hour, export_limit=100.0,
                export_price=0.48, import_price=0.64, cycling_cost=0.1127):
    """Build normalized 13-element state vector.

    Args:
        sun_kw: current solar irradiance (kW)
        load_kw: current house load (kW)
        soc: battery SOC (20-90%)
        storage: StorageDevice instance
        hour: time of day (0-24)
        export_limit: max allowed grid export (kW)
        export_price: shekel/kWh for grid export
        import_price: shekel/kWh for grid import
        cycling_cost: shekel/kWh battery degradation

    Returns:
        13-element numpy array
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
        eff_charge / 50.0,                             # [0, 1]    charge headroom
        eff_discharge / 50.0,                          # [0, 1]    discharge headroom
        math.sin(2 * math.pi * hour / 24.0),          # [-1, 1]   time sin
        math.cos(2 * math.pi * hour / 24.0),          # [-1, 1]   time cos
        export_limit / 200.0,                          # [0, 1]    export limit
        storage.max_charge_kw / 50.0,                  # [0, 1]    max charge rate
        storage.max_discharge_kw / 50.0,               # [0, 1]    max discharge rate
        export_price,                                  # [0, 1]    export price
        import_price,                                  # [0, 1]    import price
        cycling_cost * 5.0,                            # [0, 1]    cycling cost
    ], dtype=np.float32)

    return state
