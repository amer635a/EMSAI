import pytest
from StorageDevice.storage_device import StorageDevice


def test_charge_increases_soc_one_hour():
    battery = StorageDevice(
        capacity_kwh=100,
        soc_init=50,
        soc_min=20,
        soc_max=90,
        max_charge_kw=10,
        max_discharge_kw=10
    )

    battery.set_power(10)      # 10 kW charge
    soc = battery.step(3600)   # 3600 seconds = 1 hour

    assert soc == 60  # +10%


def test_discharge_decreases_soc_one_hour():
    battery = StorageDevice(
        capacity_kwh=100,
        soc_init=50,
        soc_min=20,
        soc_max=90,
        max_charge_kw=10,
        max_discharge_kw=10
    )

    battery.set_power(-10)     # 10 kW discharge
    soc = battery.step(3600)   # 1 hour

    assert soc == 40


def test_soc_not_above_max():
    battery = StorageDevice(
        capacity_kwh=100,
        soc_init=85,
        soc_min=20,
        soc_max=90,
        max_charge_kw=20,
        max_discharge_kw=20
    )

    battery.set_power(20)
    soc = battery.step(3600)

    assert soc == 90
    assert battery.ac_storage_kw == 0


def test_soc_not_below_min():
    battery = StorageDevice(
        capacity_kwh=100,
        soc_init=25,
        soc_min=20,
        soc_max=90,
        max_charge_kw=20,
        max_discharge_kw=20
    )

    battery.set_power(-20)
    soc = battery.step(3600)

    assert soc == 20
    assert battery.ac_storage_kw == 0


def test_power_limited_by_max_charge():
    battery = StorageDevice(
        capacity_kwh=100,
        soc_init=50,
        soc_min=20,
        soc_max=90,
        max_charge_kw=10,
        max_discharge_kw=20
    )

    battery.set_power(50)
    assert battery.ac_storage_kw == 10


def test_power_limited_by_max_discharge():
    battery = StorageDevice(
        capacity_kwh=100,
        soc_init=50,
        soc_min=20,
        soc_max=90,
        max_charge_kw=20,
        max_discharge_kw=10
    )

    battery.set_power(-50)
    assert battery.ac_storage_kw == -10