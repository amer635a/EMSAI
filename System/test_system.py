import pytest
from PvDevice.pv_device import PVDevice
from StorageDevice.storage_device import StorageDevice
from MeterDevice.meter_device import MeterDevice
from System.system import System


def make_system():
    pv = PVDevice(pv_max_kw=100)
    storage = StorageDevice(
        capacity_kwh=100,
        soc_init=50,
        soc_min=20,
        soc_max=90,
        max_charge_kw=20,
        max_discharge_kw=20
    )
    meter = MeterDevice()
    return System(pv, storage, meter)


def test_export_when_pv_greater_than_load():
    system = make_system()

    system.pv.update_sun(50)
    system.pv.set_limit(50)
    system.storage.set_power(0)
    system.set_load(30)

    export = system.step(3600)

    assert export == 20  # 50 - 30


def test_import_when_load_greater_than_pv():
    system = make_system()

    system.pv.update_sun(20)
    system.pv.set_limit(20)
    system.storage.set_power(0)
    system.set_load(50)

    export = system.step(3600)

    assert export == -30  # import


def test_battery_charging_reduces_export():
    system = make_system()

    system.pv.update_sun(60)
    system.pv.set_limit(60)
    system.storage.set_power(10)  # charging
    system.set_load(30)

    export = system.step(3600)

    assert export == 20  # 60 - 30 - 10


def test_battery_discharging_reduces_import():
    system = make_system()

    system.pv.update_sun(10)
    system.pv.set_limit(10)
    system.storage.set_power(-15)  # discharging
    system.set_load(40)

    export = system.step(3600)

    assert export == -15  # 10 - 40 - (-15)


def test_zero_export_when_balanced():
    system = make_system()

    system.pv.update_sun(40)
    system.pv.set_limit(40)
    system.storage.set_power(0)
    system.set_load(40)

    export = system.step(3600)

    assert export == 0


def test_soc_changes_with_system_step():
    system = make_system()

    system.pv.update_sun(100)
    system.pv.set_limit(100)
    system.storage.set_power(10)  # charge
    system.set_load(50)

    soc_before = system.storage.soc
    system.step(3600)
    soc_after = system.storage.soc

    assert soc_after > soc_before