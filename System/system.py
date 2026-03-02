 

from PvDevice.pv_device import PVDevice
from StorageDevice.storage_device import StorageDevice
from MeterDevice.meter_device import MeterDevice


class System:
    def __init__(self, pv: PVDevice, storage: StorageDevice, meter: MeterDevice):
        self.pv = pv
        self.storage = storage
        self.meter = meter
        self.load_kw = 0.0
        self.export = 0.0  # +export, -import

    def set_load(self, load_kw: float):
        """Set house load (kW)"""
        self.load_kw = max(0.0, load_kw)

    def step(self, dt_seconds: float = 1.0):
        """
        Run one system step:
        - update PV
        - update Storage SOC (may clamp at SOC limits)
        - compute export/import using ACTUAL battery power (not commanded)
        """

        pv_power = self.pv.step()                 # kW

        # Record SOC before battery step
        old_soc = self.storage.soc

        # Update battery SOC (may clamp at limits and zero out power)
        self.storage.step(dt_seconds)

        # Calculate ACTUAL battery power from real SOC change
        # This is correct even when SOC hits min/max limits
        dt_hours = dt_seconds / 3600.0
        if dt_hours > 0:
            actual_energy_kwh = ((self.storage.soc - old_soc) / 100.0) * self.storage.capacity_kwh
            actual_battery_kw = actual_energy_kwh / dt_hours
        else:
            actual_battery_kw = 0.0

        # Power balance using actual battery power
        self.export = pv_power - self.load_kw - actual_battery_kw

        # Update meter reading
        self.meter.update_power(self.export)

        return self.export

    def status(self):
        return {
            "pv_kw": self.pv.pv_output_kw,
            "battery_kw": self.storage.ac_storage_kw,
            "soc": self.storage.soc,
            "load_kw": self.load_kw,
            "export_kw": self.export
        }