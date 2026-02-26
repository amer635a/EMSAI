# storage_device.py

class StorageDevice:
    def __init__(
        self,
        capacity_kwh: float,
        soc_init: float,
        soc_min: float,
        soc_max: float,
        max_charge_kw: float,
        max_discharge_kw: float
    ):
        self.capacity_kwh = capacity_kwh
        self.soc = soc_init
        self.soc_min = soc_min
        self.soc_max = soc_max
        self.max_charge_kw = max_charge_kw
        self.max_discharge_kw = max_discharge_kw

        self.ac_storage_kw = 0.0  # +charge, -discharge

    def set_power(self, ac_kw: float):
        """Set battery power (positive=charge, negative=discharge)"""
        ac_kw = max(-self.max_discharge_kw, min(ac_kw, self.max_charge_kw))
        self.ac_storage_kw = ac_kw

    def step(self, dt_seconds: float = 1.0):
        """
        Update SOC based on power and time (SECONDS).
        dt_seconds = timestep in seconds
        """
        dt_hours = dt_seconds / 3600.0

        energy_change_kwh = self.ac_storage_kw * dt_hours

        soc_change = (energy_change_kwh / self.capacity_kwh) * 100
        new_soc = self.soc + soc_change

        # Enforce SOC limits
        if new_soc > self.soc_max:
            new_soc = self.soc_max
            self.ac_storage_kw = 0.0
        elif new_soc < self.soc_min:
            new_soc = self.soc_min
            self.ac_storage_kw = 0.0

        self.soc = new_soc
        return self.soc

    def status(self):
        return {
            "soc": self.soc,
            "ac_storage_kw": self.ac_storage_kw
        }