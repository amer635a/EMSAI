# Finer PV levels — critical for battery-full scenarios where
# the agent needs precise curtailment (e.g., PV=35 when load+limit=35)
PV_LEVELS = [200, 150, 100, 80, 60, 50, 40, 30, 20, 10, 0]  # 11 levels

BATT_LEVELS = [20, 16, 12, 8, 4, 2, 0, -2, -4, -8, -12, -16, -20]  # 13 levels

NUM_PV = len(PV_LEVELS)
NUM_BATT = len(BATT_LEVELS)
NUM_ACTIONS = NUM_PV * NUM_BATT  # 143


def decode_action(action_index):
    """Convert action index (0-142) to (pv_limit_kw, battery_cmd_kw)."""
    pv_idx = action_index // NUM_BATT
    batt_idx = action_index % NUM_BATT
    return PV_LEVELS[pv_idx], BATT_LEVELS[batt_idx]
