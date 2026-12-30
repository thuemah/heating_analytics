"""Daily sums must tell Home Assistant when they restart from zero.

Without ``last_reset``, long-term statistics subtract the midnight drop of a
``total`` sensor and the day cancels out.
"""
import inspect
from datetime import datetime
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import pytest

from homeassistant.components.sensor import SensorStateClass
from custom_components.heating_analytics import sensor as sensor_module
from custom_components.heating_analytics.sensors import comparison
from custom_components.heating_analytics.sensor import (
    HeatingDailyTotalSensor,
    HeatingDeviceDailySensor,
    HeatingExpectedEnergyTodaySensor,
    HeatingPotentialSavingsSensor,
)

OSLO = ZoneInfo("Europe/Oslo")


def _sensor_classes():
    return {
        cls
        for module in (sensor_module, comparison)
        for _, cls in inspect.getmembers(module, inspect.isclass)
        if cls.__module__.startswith("custom_components.heating_analytics")
        and hasattr(cls, "_attr_state_class")
    }


def test_every_total_sensor_reports_its_reset():
    totals = {c for c in _sensor_classes() if c._attr_state_class == SensorStateClass.TOTAL}

    assert {
        HeatingExpectedEnergyTodaySensor,
        HeatingPotentialSavingsSensor,
        HeatingDeviceDailySensor,
    } <= totals
    assert all(issubclass(c, HeatingDailyTotalSensor) for c in totals)


def test_only_total_sensors_report_a_reset():
    """Home Assistant raises for ``last_reset`` on any other state class."""
    others = {c for c in _sensor_classes() if c._attr_state_class != SensorStateClass.TOTAL}

    assert others
    assert not any(issubclass(c, HeatingDailyTotalSensor) for c in others)


@pytest.mark.parametrize(
    "build",
    [
        lambda c, e: HeatingExpectedEnergyTodaySensor(c, e),
        lambda c, e: HeatingPotentialSavingsSensor(c, e),
        lambda c, e: HeatingDeviceDailySensor(c, e, "sensor.unit"),
    ],
)
def test_last_reset_is_the_start_of_the_local_day(build):
    sensor = build(MagicMock(), MagicMock(entry_id="entry"))
    midnight = datetime(2026, 12, 25, tzinfo=OSLO)

    with patch.object(sensor_module, "dt_util") as dt_util:
        dt_util.start_of_local_day.return_value = midnight
        assert sensor.last_reset == midnight
        # No argument: Home Assistant then uses the current local day.
        dt_util.start_of_local_day.assert_called_once_with()
