class MeterDevice:
    def __init__(self):
        self.grid_power_kw = 0.0  # +export (to grid), -import (from grid)

    def update_power(self, grid_power_kw: float):
        """Update measured grid power"""
        self.grid_power_kw = grid_power_kw

    def get_power(self):
        return self.grid_power_kw

    def status(self):
        return {
            "grid_power_kw": self.grid_power_kw
        }