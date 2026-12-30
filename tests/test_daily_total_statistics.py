"""Daily sums stay correct in long-term statistics when a value falls.

Home Assistant is mocked in this suite, so ``_statistics_sum`` restates the
sum rules of ``homeassistant/components/sensor/recorder.py``.  The expected
numbers here, wrong ones included, are what Home Assistant 2026.2.3's own
recorder produced for the same values.
"""
from datetime import datetime
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import pytest

from custom_components.heating_analytics import sensor as sensor_module
from custom_components.heating_analytics.sensor import (
    HeatingDeviceDailySensor,
    HeatingExpectedEnergyTodaySensor,
    HeatingPotentialSavingsSensor,
)

OSLO = ZoneInfo("Europe/Oslo")

SENSORS = [
    pytest.param(HeatingExpectedEnergyTodaySensor, (), id="expected"),
    pytest.param(HeatingPotentialSavingsSensor, (), id="aux_savings"),
    pytest.param(HeatingDeviceDailySensor, ("sensor.unit",), id="unit_daily"),
]


def _statistics_sum(states):
    """Running sum after each (state_class, last_reset, value)."""
    total = 0.0
    zero = value = reset_at = None
    sums = []
    for state_class, last_reset, new in states:
        if zero is None:
            zero = new
        else:
            if state_class == "total_increasing":
                restarted = new < 0.9 * value
            else:
                restarted = last_reset is not None and last_reset != reset_at
            if restarted:
                total += value - zero
                zero = 0.0
        value, reset_at = new, last_reset
        sums.append(total + value - zero)
    return sums


def _per_day(cls, args, readings, state_class=None, report_reset=True):
    """Statistics per local day for ``(day, hour, value)`` readings."""
    data = {}
    sensor = cls(MagicMock(data=data), MagicMock(entry_id="entry"), *args)
    states = []
    for day, hour, value in readings:
        data["expected_today_kwh"] = value
        data["savings_actual_kwh"] = value
        data["daily_individual"] = {"sensor.unit": value}
        with patch.object(sensor_module, "dt_util") as dt_util:
            dt_util.start_of_local_day.return_value = datetime(2026, 10, day, tzinfo=OSLO)
            last_reset = sensor.last_reset if report_reset else None
        states.append((state_class or sensor._attr_state_class, last_reset, sensor.native_value))

    last_of_day = {
        day: total for (day, _, _), total in zip(readings, _statistics_sum(states))
    }
    days, previous = [], 0.0
    for total in last_of_day.values():
        days.append(round(total - previous, 3))
        previous = total
    return days


def _fall_and_rise(low):
    return [
        (24, 0, 0.0), (24, 12, 10.0), (24, 13, low), (24, 23, 12.0),
        (25, 0, 0.0), (25, 12, 10.0), (25, 13, low), (25, 23, 12.0),
    ]


@pytest.mark.parametrize("cls, args", SENSORS)
@pytest.mark.parametrize("low", [9.5, 6.0, 0.0])
def test_a_fall_and_rise_within_the_day_is_not_counted_twice(cls, args, low):
    assert _per_day(cls, args, _fall_and_rise(low)) == [12.0, 12.0]


@pytest.mark.parametrize("cls, args", SENSORS)
def test_repeated_falls_do_not_add_up(cls, args):
    readings = [(24, 0, 0.0)]
    readings += [(24, 1 + i, v) for i, v in enumerate([10.0, 6.0] * 5)]
    readings += [(24, 23, 12.0)]

    assert _per_day(cls, args, readings) == [12.0]


@pytest.mark.parametrize("cls, args", SENSORS)
def test_yesterdays_value_just_after_midnight_is_not_counted_twice(cls, args):
    """The clock passes midnight before the coordinator restarts the sum."""
    readings = [
        (24, 0, 0.0), (24, 23, 10.0),
        (25, 0, 10.0), (25, 0, 0.1), (25, 23, 20.0),
        (26, 0, 20.0), (26, 0, 0.0), (26, 23, 5.0),
    ]

    assert _per_day(cls, args, readings) == [10.0, 20.0, 5.0]


@pytest.mark.parametrize("cls, args", SENSORS)
def test_the_alternatives_get_it_wrong(cls, args):
    """Why the sensors are ``total`` with ``last_reset``, and nothing else."""
    assert _per_day(
        cls, args, _fall_and_rise(6.0), state_class="total_increasing"
    ) == [22.0, 22.0]

    restarts = [
        (24, 0, 0.0), (24, 23, 10.0), (25, 0, 0.1), (25, 23, 20.0),
        (26, 0, 0.0), (26, 23, 5.0), (27, 0, 0.2), (27, 23, 30.0),
    ]
    assert _per_day(cls, args, restarts) == [10.0, 20.0, 5.0, 30.0]
    assert _per_day(cls, args, restarts, report_reset=False) == [10.0, 10.0, -15.0, 25.0]
