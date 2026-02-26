import pandas as pd
import numpy as np


REQUIRED_COLUMNS = [
    "PV",
    "Load",
    "SOC",
    "max_charge",
    "max_discharge",
    "capacity",
    "sun_kw",
    "battery_power_target",
    "pv_curtailment_target"
]


def validate_ems_csv(csv_path):
    """
    Validate EMS training CSV file.
    Returns True if valid, otherwise raises error.
    """

    # 1️⃣ Load file
    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        raise ValueError(f"Cannot read CSV file: {e}")

    # 2️⃣ Check columns
    if list(df.columns) != REQUIRED_COLUMNS:
        raise ValueError(
            f"Invalid columns.\nExpected:\n{REQUIRED_COLUMNS}\n"
            f"Found:\n{list(df.columns)}"
        )

    # 3️⃣ Check numeric values
    if not np.all(df.applymap(np.isreal).values):
        raise ValueError("CSV contains non-numeric values.")

    # 4️⃣ Convert to numeric safely
    df = df.astype(float)

    # 5️⃣ Range checks
    if (df["PV"] < 0).any():
        raise ValueError("PV contains negative values.")

    if (df["Load"] < 0).any():
        raise ValueError("Load contains negative values.")

    if ((df["SOC"] < 0) | (df["SOC"] > 1)).any():
        raise ValueError("SOC must be between 0 and 1.")

    if (df["max_charge"] <= 0).any():
        raise ValueError("max_charge must be positive.")

    if (df["max_discharge"] <= 0).any():
        raise ValueError("max_discharge must be positive.")

    if (df["capacity"] <= 0).any():
        raise ValueError("capacity must be positive.")

    if (df["sun_kw"] < 0).any():
        raise ValueError("sun_kw cannot be negative.")

    if (df["pv_curtailment_target"] < 0).any():
        raise ValueError("Curtailment target cannot be negative.")

    # 6️⃣ Battery target limits check
    invalid_charge = df["battery_power_target"] > df["max_charge"]
    invalid_discharge = df["battery_power_target"] < -df["max_discharge"]

    if invalid_charge.any() or invalid_discharge.any():
        raise ValueError("Battery power target exceeds limits.")

    print("✅ CSV file is valid.")
    return True