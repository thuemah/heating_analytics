"""The unusual flag is steady, and an automation can use it.

The score is recomputed every minute and wanders across its threshold.  The
published flag needs the score to stay above it for a while, and then holds
until the score is clearly below.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import pytest

from custom_components.heating_analytics.const import (
    ATTR_DEVIATION_BREAKDOWN,
    DEVIATION_FLAG_CLEAR_RATIO,
    DEVIATION_FLAG_RAISE_MINUTES,
    MODE_GUEST_HEATING,
    MODE_HEATING,
    MODE_OFF,
)
from custom_components.heating_analytics.sensor import HeatingDeviationSensor
from custom_components.heating_analytics.statistics import StatisticsManager

UNIT = "sensor.unit"
START = datetime(2026, 1, 15, 8, 0, tzinfo=timezone.utc)
EXPECTED = 9.0  # a deviation of x kWh scores x / 10
THRESHOLD = 0.30  # at 20 observations
OVER = THRESHOLD * 10 + 0.1
HELD = THRESHOLD * 10 * DEVIATION_FLAG_CLEAR_RATIO + 0.1  # under it, but not clear
CLEAR = THRESHOLD * 10 * DEVIATION_FLAG_CLEAR_RATIO - 0.1


class _Unit:
    """One unit's updates through the real breakdown."""

    def __init__(self):
        self.coord = MagicMock()
        self.coord.energy_sensors = [UNIT]
        self.coord.data = {"effective_wind": 0.0}
        self.coord.aux_cooldown_active = False
        self.coord.aux_affected_entities = [UNIT]
        self.coord.hass.states.get = MagicMock(return_value=None)
        self.stats = StatisticsManager(self.coord)
        self.stats._get_processed_logs = MagicMock(return_value=[])
        self.stats._calculate_current_hour_expectations = MagicMock(return_value=(0.0, 0, 0))
        self.observations = 20
        self.now = START

    def update(self, deviation, *, minutes=1):
        """Hold ``deviation`` for ``minutes`` updates; the last row."""
        self.coord.daily_individual = {UNIT: EXPECTED + deviation}
        self.stats._calculate_historical_expectations = MagicMock(
            return_value=(EXPECTED, self.observations, 1)
        )
        for _ in range(minutes):
            with patch(
                "custom_components.heating_analytics.statistics.dt_util.now",
                return_value=self.now,
            ):
                row = self.stats.calculate_deviation_breakdown()[0]
            self.now += timedelta(minutes=1)
        return row

    def flagged(self, deviation=OVER):
        assert self.update(deviation, minutes=DEVIATION_FLAG_RAISE_MINUTES + 1)["unusual"] is True
        return self


@pytest.mark.parametrize("sign", [1, -1])
def test_raised_only_after_the_score_has_stayed_over(sign):
    unit = _Unit()
    assert unit.update(sign * OVER, minutes=DEVIATION_FLAG_RAISE_MINUTES)["unusual"] is False
    assert unit.update(sign * OVER)["unusual"] is True


def test_a_dip_restarts_the_wait():
    unit = _Unit()
    unit.update(OVER, minutes=DEVIATION_FLAG_RAISE_MINUTES)
    unit.update(HELD)
    assert unit.update(OVER, minutes=DEVIATION_FLAG_RAISE_MINUTES)["unusual"] is False
    assert unit.update(OVER)["unusual"] is True


def test_a_score_wobbling_around_the_threshold_gives_one_episode():
    """The reported case: 737 crossings in a day."""
    unit = _Unit().flagged()
    assert all(unit.update(d)["unusual"] is True for d in [HELD, OVER] * 60)


def test_cleared_when_clearly_below_and_must_earn_its_way_back():
    unit = _Unit().flagged()
    assert unit.update(CLEAR)["unusual"] is False
    assert unit.update(OVER)["unusual"] is False


def test_changing_direction_is_a_new_deviation():
    unit = _Unit().flagged()
    assert unit.update(-OVER)["unusual"] is False
    assert unit.update(-OVER, minutes=DEVIATION_FLAG_RAISE_MINUTES)["unusual"] is True


def test_too_few_observations_says_unknown():
    unit = _Unit().flagged()
    unit.observations = 4
    assert unit.update(OVER)["unusual"] is None
    unit.observations = 20
    assert unit.update(OVER)["unusual"] is False


def test_aux_cooldown_suppresses_the_flag_itself():
    """It used to silence only the log line."""
    unit = _Unit().flagged()
    unit.coord.aux_cooldown_active = True
    row = unit.update(OVER)
    assert row["unusual"] is False
    assert row["deviation_score"] == pytest.approx(OVER / 10)  # still measured

    unit.coord.aux_cooldown_active = False
    assert unit.update(OVER, minutes=DEVIATION_FLAG_RAISE_MINUTES)["unusual"] is False
    assert unit.update(OVER)["unusual"] is True


def test_cooldown_leaves_other_units_alone():
    unit = _Unit()
    unit.coord.aux_cooldown_active = True
    unit.coord.aux_affected_entities = ["sensor.other"]
    unit.flagged()


def test_the_wait_is_real_time_when_the_clocks_change():
    """02:59 summer time to 02:00 winter time is one minute, not minus 59."""
    unit = _Unit()
    oslo = ZoneInfo("Europe/Oslo")
    utc = datetime(2026, 10, 25, 0, 50, tzinfo=timezone.utc)  # 02:50 summer time
    raised = []
    for minute in range(DEVIATION_FLAG_RAISE_MINUTES + 1):
        unit.now = (utc + timedelta(minutes=minute)).astimezone(oslo)
        raised.append(unit.update(OVER)["unusual"])
    assert raised == [False] * DEVIATION_FLAG_RAISE_MINUTES + [True]


def _row(name, deviation, *, unusual=True, score=0.42, threshold=0.30):
    return {
        "entity_id": f"sensor.{name}", "name": name, "deviation": deviation,
        "confidence": "high", "unusual": unusual,
        "deviation_score": score, "deviation_threshold": threshold,
    }


def _attributes(rows, modes=None):
    coord = MagicMock()
    coord.data = {ATTR_DEVIATION_BREAKDOWN: rows}
    coord._collector.sample_count = 0
    coord.get_unit_mode = lambda eid: (modes or {}).get(eid, MODE_HEATING)
    return HeatingDeviationSensor(coord, MagicMock()).extra_state_attributes


def test_every_flagged_unit_is_listed_by_direction():
    rows = [_row(f"u{i}", 5.0 - i) for i in range(4)]  # one more than the contributor list
    rows += [_row("low", -2.0), _row("ordinary", 0.4, unusual=False)]
    rows += [_row("guest", 3.0), _row("off", -3.0)]
    attrs = _attributes(rows, {"sensor.guest": MODE_GUEST_HEATING, "sensor.off": MODE_OFF})

    assert attrs["unusual_above"] == ["u0", "u1", "u2", "u3"]
    assert attrs["unusual_below"] == ["low"]


def test_the_lists_are_empty_when_nothing_is_flagged():
    attrs = _attributes([])
    assert attrs["unusual_above"] == attrs["unusual_below"] == []


def test_score_and_threshold_are_shown_without_the_flag():
    above = _attributes([
        _row("ordinary", 2.0, unusual=False, score=0.21),
        _row("tiny", 0.1, unusual=False, score=0.0, threshold=None),
        _row("new", 0.05, unusual=None, score=None, threshold=None),
    ])["contributors"]["above_expected"]

    assert (above[0]["sensitivity_score"], above[0]["sensitivity_threshold"]) == (0.21, 0.3)
    assert above[1]["sensitivity_score"] == 0.0
    assert "sensitivity_threshold" not in above[1]
    assert "sensitivity_score" not in above[2]
    assert not any("unusual" in c or "unusual_reason" in c for c in above)


def test_the_reason_is_true_while_the_flag_is_held():
    above = _attributes([_row("a", 3.0), _row("b", 2.0, score=0.26)])["contributors"]["above_expected"]
    assert above[0]["unusual_reason"] == "Score 0.420 > 0.300"
    assert above[1]["unusual_reason"] == "Score 0.260, clears below 0.240"
