import pytest
from PvDevice.pv_device import PVDevice


def test_output_limited_by_sun():
    pv = PVDevice(pv_max_kw=100)
    pv.update_sun(50)
    pv.set_limit(100)
    assert pv.step() == 50


def test_output_limited_by_setpoint():
    pv = PVDevice(pv_max_kw=100)
    pv.update_sun(80)
    pv.set_limit(40)
    assert pv.step() == 40


def test_output_limited_by_hardware_max():
    pv = PVDevice(pv_max_kw=100)
    pv.update_sun(150)
    pv.set_limit(150)
    assert pv.step() == 100

 

def test_set_limit_cannot_exceed_max():
    pv = PVDevice(pv_max_kw=100)
    pv.set_limit(200)
    assert pv.pv_set_kw == 100