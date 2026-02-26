class PVDevice:
    def __init__(self, pv_max_kw: float):
        self.pv_max_kw = pv_max_kw      # hardware limit
        self.sun_kw = 0.0               # available from sun
        self.pv_set_kw = pv_max_kw      # EMS command
        self.pv_output_kw = 0.0         # real output

    def update_sun(self, sun_kw: float):
        """Update available solar power"""
        self.sun_kw = max(0.0, sun_kw)

    def set_limit(self, pv_set_kw: float):
        """EMS sets how much PV is allowed to produce"""
        self.pv_set_kw = max(0.0, min(pv_set_kw, self.pv_max_kw))

    def step(self):
        """Compute real PV output"""
        self.pv_output_kw = min(self.sun_kw, self.pv_set_kw, self.pv_max_kw)
        return self.pv_output_kw

    def status(self):
        return {
            "sun_kw": self.sun_kw,
            "pv_set_kw": self.pv_set_kw,
            "pv_output_kw": self.pv_output_kw
        }