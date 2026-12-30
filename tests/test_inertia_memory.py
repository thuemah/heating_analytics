"""``calibrate_inertia``'s ``second_memory``: is there a slower thermal memory?

Synthetic houses with a known answer, on weather with a daily cycle and
swings lasting days.  The measurement must find a slow memory that is there,
and must not take habits, night setback, a slow drift in consumption or a
curved heat-pump response for one.
"""
from __future__ import annotations

import asyncio
import math
import random
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock

import pytest
from homeassistant.util import dt as dt_util

from custom_components.heating_analytics import inertia_memory
from custom_components.heating_analytics.const import MODE_COOLING, MODE_GUEST_HEATING, MODE_OFF
from custom_components.heating_analytics.helpers import (
    generate_exponential_kernel,
    weighted_inertia,
)
from custom_components.heating_analytics.statistics import StatisticsManager

BP = 17.0
START = datetime(2026, 1, 5, tzinfo=timezone.utc)


def _weather(days: int, seed: int = 3) -> list[float]:
    rng = random.Random(seed)
    slow, temps = 0.0, []
    for h in range(days * 24):
        slow = 0.985 * slow + rng.gauss(0.0, 0.75)
        temps.append(1.0 + slow + 2.5 * math.sin((h % 24 - 9) / 24 * 2 * math.pi))
    return temps


def _house(
    days=112, share=0.0, slow_tau=48, fast_tau=3, noise=0.08,
    setback=0.0, habits=0.0, drift=0.0, cop=0.0, seed=1,
):
    """``(hours, temps)`` of a house whose slow part holds ``share``."""
    rng = random.Random(seed)
    temps = _weather(days)
    fast = generate_exponential_kernel(fast_tau, 5 * fast_tau)
    slow = generate_exponential_kernel(slow_tau, 168)
    hours, daily = [], 0.0
    for h, temp in enumerate(temps):
        local = START + timedelta(hours=h)
        if h % 24 == 0:
            daily = 0.7 * daily + rng.gauss(0.0, 0.05)
        felt = (1 - share) * weighted_inertia(temps[max(0, h - len(fast) + 1):h + 1], fast)
        felt += share * weighted_inertia(temps[max(0, h - 167):h + 1], slow)
        kwh = 0.1 * max(0.0, BP - felt) / (1.0 + cop * felt)
        if local.hour < 6:
            kwh *= 1.0 - setback
        kwh += 0.5 + habits * math.sin((local.hour - 6) / 12 * math.pi)
        kwh += drift * h / len(temps) + daily + rng.gauss(0.0, noise)
        hours.append((h, local, {
            "timestamp": local.isoformat(), "temp": temp, "effective_wind": 3.0,
            "actual_kwh": max(0.01, kwh),
        }))
    return hours, temps


def _measure(**kwargs):
    hours, temps = _house(**kwargs)
    return inertia_memory.measure_second_memory(hours, temps, BP)


def test_finds_a_heavy_wall():
    """Half a day is close to the fast memory, so it takes a longer log."""
    out = _measure(share=0.35, slow_tau=16, days=224)
    assert out["verdict"] == "two_memories"
    assert out["slow_share"] == pytest.approx(0.35, abs=0.1)
    assert 12 <= out["slow_tau"] <= 24


@pytest.mark.parametrize("slow_tau", [36, 72])
def test_finds_a_slow_memory(slow_tau):
    out = _measure(share=0.35, slow_tau=slow_tau)

    assert out["verdict"] == "two_memories"
    assert out["slow_share"] == pytest.approx(0.35, abs=0.1)
    low, high = out["slow_tau_range"]
    assert low <= slow_tau <= high
    assert out["held_out"]["improvement_pct"] > 2.0


@pytest.mark.parametrize("house", [
    {},
    {"fast_tau": 6},
    {"habits": 0.25},
    {"setback": 0.3},
    {"drift": 0.8},
    {"cop": 0.03},
])
def test_does_not_invent_a_slow_memory(house):
    verdicts = [_measure(seed=seed, **house)["verdict"] for seed in range(3)]

    assert "two_memories" not in verdicts


def test_a_clean_single_memory_is_reported_as_one():
    out = _measure(noise=0.02)

    assert out["verdict"] == "one_memory"
    assert out["one_memory_tau"] == 3
    assert abs(out["slow_share"]) < 0.1


def test_says_what_it_needs_when_the_data_are_too_thin():
    out = _measure(days=35, share=0.4)

    assert out["verdict"] == "too_little_data"
    assert out["needs"] == {"hours": 400, "weeks": 8}


def test_the_ends_of_the_period_are_not_counted_as_weeks():
    """56 days leave 49 after the warm-up: they touch eight weeks when the
    log starts midweek, but hold seven."""
    hours, temps = _house(days=56 + 3, share=0.4)
    midweek = [h for h in hours if h[0] >= 3 * 24]
    midweek = [(slot - 3 * 24, local, entry) for slot, local, entry in midweek]
    rows = inertia_memory._rows(midweek, temps[3 * 24:], BP)
    assert len({row[0] for row in rows}) == 8

    out = inertia_memory.measure_second_memory(midweek, temps[3 * 24:], BP)

    assert out["verdict"] == "too_little_data"
    assert out["weeks"] == 7


def test_a_house_that_does_not_answer_to_the_cold_is_unclear():
    hours, temps = _house()
    rng = random.Random(1)
    for _, _, entry in hours:
        entry["actual_kwh"] = 1.0 + rng.random()
    out = inertia_memory.measure_second_memory(hours, temps, BP)

    assert out["verdict"] in ("unclear", "one_memory")


def test_hours_after_a_long_gap_are_left_out():
    """The slow average needs a logged week; every time constant is judged
    on the same hours."""
    hours, temps = _house()
    full = inertia_memory.measure_second_memory(hours, temps, BP)["hours"]
    gap = range(1000, 1048)
    for slot in gap:
        temps[slot] = None
    kept = [h for h in hours if h[0] not in gap]
    out = inertia_memory.measure_second_memory(kept, temps, BP)

    assert full - out["hours"] > 48 + 100


class TestHeatingEnergy:
    def _entry(self, **modes):
        return {
            "actual_kwh": 3.0,
            "unit_breakdown": {"a": 2.0, "b": 1.0},
            "unit_modes": modes,
        }

    def test_everything_heats_by_default(self):
        assert inertia_memory.heating_energy(self._entry()) == 3.0
        assert inertia_memory.heating_energy({"actual_kwh": 3.0}) == 3.0

    @pytest.mark.parametrize("mode", [MODE_OFF, MODE_GUEST_HEATING])
    def test_units_outside_the_model_are_left_out(self, mode):
        assert inertia_memory.heating_energy(self._entry(b=mode)) == 2.0

    def test_a_cooling_hour_is_no_evidence(self):
        assert inertia_memory.heating_energy(self._entry(b=MODE_COOLING)) is None

    def test_a_small_unit_left_in_cooling_mode_does_not_cost_the_hour(self):
        entry = self._entry(b=MODE_COOLING)
        entry["unit_breakdown"] = {"a": 2.8, "b": 0.2}
        assert inertia_memory.heating_energy(entry) == 3.0


def _log(coordinator, share):
    """The house as an hourly log that ends now."""
    hours, _ = _house(share=share)
    offset = dt_util.now().replace(minute=0, second=0, microsecond=0) - timedelta(
        hours=len(hours)
    )
    log = []
    for slot, _, entry in hours:
        log.append({
            **entry,
            "timestamp": (offset + timedelta(hours=slot)).isoformat(),
            "solar_impact_kwh": 0.0,
            "auxiliary_active": False,
            "learning_status": "active",
        })
    coordinator._hourly_log = log
    coordinator.balance_point = BP
    return log


def test_calibrate_inertia_reports_it_and_leaves_the_model_alone(mock_coordinator):
    log = _log(mock_coordinator, share=0.35)
    mock_coordinator._correlation_data = {"5": {"normal": 1.2}}
    before = [dict(entry) for entry in log]

    result = StatisticsManager(mock_coordinator).calibrate_inertia(days=112)

    assert result["second_memory"]["verdict"] == "two_memories"
    assert 1 <= result["recommended_tau"] <= 24
    assert log == before
    assert mock_coordinator._correlation_data == {"5": {"normal": 1.2}}


def test_a_sensor_renamed_during_the_fit_does_not_reach_the_copy(mock_coordinator):
    entry = {"unit_breakdown": {"old": 1.0}, "unit_modes": {"old": MODE_OFF}}
    mock_coordinator._hourly_log = [entry]
    snapshot = StatisticsManager(mock_coordinator).inertia_snapshot()

    for field in entry.values():
        field["new"] = field.pop("old")

    assert snapshot["hourly_log"] == [
        {"unit_breakdown": {"old": 1.0}, "unit_modes": {"old": MODE_OFF}}
    ]


def test_the_service_runs_off_the_event_loop_on_a_copy(mock_coordinator):
    import custom_components.heating_analytics as integration

    log = _log(mock_coordinator, share=0.0)
    mock_coordinator.statistics = StatisticsManager(mock_coordinator)
    jobs = []

    async def _executor(job, *args):
        jobs.append(job)
        # An hour closes while the fit runs.
        log.clear()
        return job(*args)

    hass = MagicMock()
    hass.async_add_executor_job = _executor
    call = MagicMock(data={"days": 30})
    original = integration._get_target_coordinator
    integration._get_target_coordinator = lambda *_: mock_coordinator
    try:
        result = asyncio.run(integration.handle_calibrate_inertia(hass, call))
    finally:
        integration._get_target_coordinator = original

    assert len(jobs) == 1
    assert result["total_hours_evaluated"] > 600
