 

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
        - update Storage SOC
        - compute export/import
        """

        pv_power = self.pv.step()                 # kW
        battery_power = self.storage.ac_storage_kw  # kW (+charge, -discharge)

        # Power balance
        self.export = pv_power - self.load_kw - battery_power

        # Update battery SOC
        self.storage.step(dt_seconds)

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