"""Global learning pauses while a significant energy sensor is not reporting.

An unavailable sensor's energy is missing from the hour's total, so the
global base would learn a total that is too low and the global aux
coefficient a saving that is too large.  ``helpers.global_learning_paused``
decides it for live learning, the midnight learning (Track B / C) and
``retrain_from_history``; the units that did report learn as usual.
"""
from __future__ import annotations

import copy
from datetime import date, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from custom_components.heating_analytics import const
from custom_components.heating_analytics.const import (
    MODE_COOLING,
    MODE_DHW,
    MODE_GUEST_HEATING,
    MODE_OFF,
)
from custom_components.heating_analytics.coordinator import HeatingDataCoordinator
from custom_components.heating_analytics.helpers import (
    global_learning_paused,
    unit_learning_skip_reason,
)

BIG = "sensor.heat_pump"
SMALL = "sensor.panel"
UNITS = [BIG, SMALL]
DAY = date(2026, 1, 10)
MIDNIGHT = datetime(2026, 1, 10)


# ---------------------------------------------------------------------------
# The rule
# ---------------------------------------------------------------------------


def _entry(reporting, base, modes=None):
    return {
        "units_reporting": reporting,
        "unit_expected_base": base,
        "unit_modes": modes or {},
    }


@pytest.mark.parametrize(
    ("small", "big", "paused"),
    [
        (1.0, 9.0, True),
        (0.9, 9.1, False),
        # 0.3 / 3.0 is 0.09999999999999999 in floating point.
        (0.3, 2.7, True),
        (0.299, 2.701, False),
    ],
)
def test_pauses_from_ten_percent_of_the_expected_base(small, big, paused):
    assert global_learning_paused(_entry([BIG], {BIG: big, SMALL: small}), UNITS) is paused


def test_no_pause_when_every_unit_reports_or_nothing_is_expected():
    assert not global_learning_paused(_entry(UNITS, {BIG: 1.0, SMALL: 1.0}), UNITS)
    assert not global_learning_paused(_entry([], {}), UNITS)
    # A unit without a learned base cannot pause anything.
    assert not global_learning_paused(_entry([BIG], {BIG: 1.0}), UNITS)


@pytest.mark.parametrize("mode", [MODE_OFF, MODE_DHW, MODE_GUEST_HEATING])
def test_units_outside_global_learning_do_not_count(mode):
    base = {BIG: 1.0, SMALL: 1.0}
    assert not global_learning_paused(_entry([BIG], base, {SMALL: mode}), UNITS)
    # Not in the denominator either: SMALL is all that is left, and missing.
    assert global_learning_paused(_entry([BIG], {BIG: 99.0, SMALL: 1.0}, {BIG: mode}), UNITS)


def test_cooling_counts_and_an_unlogged_mode_is_heating():
    base = {BIG: 1.0, SMALL: 1.0}
    assert global_learning_paused(_entry([BIG], base, {SMALL: MODE_COOLING}), UNITS)
    assert global_learning_paused(_entry([BIG], base, {}), UNITS)


def test_a_sensor_removed_from_the_configuration_no_longer_pauses():
    assert not global_learning_paused(_entry([BIG], {BIG: 1.0, SMALL: 1.0}), [BIG])


@pytest.mark.parametrize("missing", ["units_reporting", "unit_expected_base"])
def test_entries_logged_before_the_fields_are_never_paused(missing):
    entry = _entry([BIG], {BIG: 1.0, SMALL: 1.0})
    del entry[missing]
    assert not global_learning_paused(entry, UNITS)


@pytest.mark.parametrize(
    ("global_base", "paused"),
    [
        (20.0, False),  # the house is larger than its learned units: 5 %
        (10.0, True),  # exactly 10 %
        (3.0, True),  # below the unit sum: 1 of 4 kWh
        (0.0, True),
        (None, True),
    ],
)
def test_the_share_is_of_the_house_not_only_of_the_learned_units(global_base, paused):
    entry = _entry([BIG], {BIG: 3.0, SMALL: 1.0})
    entry["model_base_before"] = global_base
    assert global_learning_paused(entry, UNITS) is paused


def test_a_global_base_below_the_unit_sum_changes_nothing():
    entry = _entry([BIG], {BIG: 9.1, SMALL: 0.9})
    entry["model_base_before"] = 5.0
    assert not global_learning_paused(entry, UNITS)


def test_paused_hours_are_still_learned_per_unit():
    assert unit_learning_skip_reason({"learning_status": "paused_missing_sensor"}, BIG) is None


# ---------------------------------------------------------------------------
# A real coordinator
# ---------------------------------------------------------------------------


def _coordinator(hass, *, daily=False, track_c=False, solar=False, small_base=1.0):
    entry = MagicMock()
    entry.data = {
        "balance_point": 17.0,
        "learning_rate": 0.1,
        "energy_sensors": list(UNITS),
        "solar_enabled": solar,
        "aux_affected_entities": [BIG],
        "daily_learning_mode": daily,
        "track_c_enabled": track_c,
        "mpc_managed_sensor": BIG if track_c else None,
    }
    with patch("custom_components.heating_analytics.storage.Store") as store:
        store.return_value.async_load = AsyncMock(return_value={})
        store.return_value.async_save = AsyncMock()
        coord = HeatingDataCoordinator(hass, entry)
    coord._async_save_data = AsyncMock()
    coord.storage.async_save_data = AsyncMock()
    coord.storage.append_daily_log_csv = AsyncMock()
    coord.forecast = MagicMock()
    coord.forecast.get_forecast_for_hour.return_value = None
    big_base = 10.0 - small_base
    coord._correlation_data["0"] = {"normal": 10.0}
    coord._correlation_data_per_unit.update({
        BIG: {"0": {"normal": big_base}},
        SMALL: {"0": {"normal": small_base}},
    })
    coord._aux_coefficients["0"] = {"normal": 2.0}
    coord._aux_coefficients_per_unit[BIG] = {"0": {"normal": 2.0}}
    coord._learned_u_coefficient = 10.0
    return coord


async def _hour(coord, i, delta, *, aux=False, sun=0.0):
    """One 0 °C hour; ``delta`` is the meter map (absent = not reporting)."""
    collector = coord._collector
    start = MIDNIGHT + timedelta(hours=i)
    collector.start_time = start
    collector.sample_count = 60
    collector.correction_sum = 6000.0
    collector.wind_values = [0.0] * 60
    collector.solar_sum = 60 * sun
    collector.solar_vector_s_sum = 60 * sun
    collector.aux_count = 60 if aux else 0
    collector.energy_hour = sum(delta.values())
    coord._hourly_delta_per_unit.update(delta)
    for sid in UNITS:
        coord._hourly_expected_base_per_unit[sid] = (
            coord._correlation_data_per_unit[sid]["0"]["normal"]
        )
    await coord._process_hourly_data(start + timedelta(hours=1))
    return coord._hourly_log[-1]


def _per_unit_state(coord):
    return copy.deepcopy([
        coord._correlation_data_per_unit, coord._learning_buffer_per_unit,
        coord._observation_counts, coord._aux_coefficients_per_unit,
        coord._learning_buffer_aux_per_unit, coord._solar_coefficients_per_unit,
        coord._learning_buffer_solar_per_unit,
    ])


@pytest.mark.asyncio
@pytest.mark.parametrize(("small_base", "paused"), [(1.0, True), (0.9, False)])
async def test_live_base_learning(hass, small_base, paused):
    coord = _coordinator(hass, small_base=small_base)
    entry = await _hour(coord, 0, {BIG: 8.0})
    assert entry["learning_status"] == ("paused_missing_sensor" if paused else "active")
    assert entry["model_updated"] is not paused
    assert coord._correlation_data["0"]["normal"] == (10.0 if paused else 9.8)


@pytest.mark.asyncio
@pytest.mark.parametrize(("small_base", "paused"), [(1.0, True), (0.9, False)])
async def test_live_aux_learning(hass, small_base, paused):
    coord = _coordinator(hass, small_base=small_base)
    entry = await _hour(coord, 0, {BIG: 5.0}, aux=True)
    assert (entry["learning_status"] == "paused_missing_sensor") is paused
    assert entry["aux_model_updated"] is not paused
    # Implied saving 10 - 5 = 5 kW, 10 % of the way from 2.0.
    assert coord._aux_coefficients["0"]["normal"] == (2.0 if paused else 2.3)
    assert coord._correlation_data["0"]["normal"] == 10.0


@pytest.mark.asyncio
async def test_learning_resumes_when_the_unit_reports_or_is_switched_off(hass):
    coord = _coordinator(hass)
    await _hour(coord, 0, {BIG: 8.0})
    assert coord._correlation_data["0"]["normal"] == 10.0
    await _hour(coord, 1, {BIG: 8.0, SMALL: 0.0})
    assert coord._correlation_data["0"]["normal"] == 9.8
    coord._unit_modes[SMALL] = MODE_OFF
    entry = await _hour(coord, 2, {BIG: 8.8})
    assert entry["learning_status"] == "active"
    assert coord._correlation_data["0"]["normal"] == 9.7


@pytest.mark.asyncio
@pytest.mark.parametrize("daily", [False, True])
async def test_the_pause_does_not_change_per_unit_learning(hass, monkeypatch, daily):
    """Base, aux and solar coefficients of the units: same with and without."""
    states = []
    for threshold in (const.GLOBAL_LEARNING_MISSING_SHARE, 2.0):
        monkeypatch.setattr(const, "GLOBAL_LEARNING_MISSING_SHARE", threshold)
        coord = _coordinator(hass, daily=daily, solar=True)
        before = _per_unit_state(coord)
        for i in range(6):
            await _hour(coord, i, {BIG: 8.0})
        for i in range(6, 12):
            await _hour(coord, i, {BIG: 6.0}, sun=0.5)
        for i in range(12, 18):
            await _hour(coord, i, {BIG: 5.0}, aux=True)
        states.append(_per_unit_state(coord))
        statuses = {e["learning_status"] for e in coord._hourly_log}
        assert ("paused_missing_sensor" in statuses) is (threshold < 1 and not daily)
    assert states[0] == states[1]
    # Each kind of per-unit learning ran, so the comparison means something.
    for after, start in zip((states[0][0], states[0][3], states[0][5]),
                            (before[0], before[3], before[5])):
        assert after != start


# ---------------------------------------------------------------------------
# Midnight learning
# ---------------------------------------------------------------------------


def _mpc(kwh_per_hour):
    return [
        {
            "datetime": (MIDNIGHT + timedelta(hours=h)).isoformat(),
            "kwh_th_sh": 3.0 * kwh_per_hour,
            "kwh_el_sh": kwh_per_hour,
            "mode": "sh",
        }
        for h in range(24)
    ]


async def _day(hass, silent, *, offline=SMALL, track_c=False, catch_up=0.0):
    """A full day, ``offline`` not reporting in the ``silent`` hours and
    delivering ``catch_up`` kWh extra in the last hour."""
    coord = _coordinator(hass, daily=True, track_c=track_c, small_base=4.0)
    seed = {a: copy.deepcopy(getattr(coord, a))
            for a in ("_correlation_data", "_learned_u_coefficient")}
    for h in range(24):
        delta = {BIG: 5.0, SMALL: 3.0}
        if h in silent:
            del delta[offline]
        if h == 23 and catch_up:
            delta[offline] += catch_up
        await _hour(coord, h, delta)
    coord._daily_processor.fetch_mpc_buffer_and_cop = AsyncMock(return_value=(_mpc(5.0), None))
    await coord._process_daily_data(DAY)
    return coord, seed


def _learned(coord):
    return coord._correlation_data["0"]["normal"], coord._learned_u_coefficient


async def _retrained(coord, seed):
    """The same log retrained from the model the day started with."""
    coord._correlation_data.clear()
    coord._correlation_data.update(copy.deepcopy(seed["_correlation_data"]))
    coord._learned_u_coefficient = seed["_learned_u_coefficient"]
    result = await coord.retrain_from_history()
    return result, _learned(coord)


@pytest.mark.asyncio
@pytest.mark.parametrize("track_c", [False, True])
async def test_day_with_too_few_usable_hours_teaches_nothing(hass, track_c):
    coord, seed = await _day(hass, {8, 9, 10}, track_c=track_c)
    assert _learned(coord) == (10.0, 10.0)
    result, retrained = await _retrained(coord, seed)
    assert retrained == (10.0, 10.0)
    assert result["days_processed"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("caught_up", [True, False])
async def test_track_b_day_with_two_paused_hours_is_learned_as_metered(hass, caught_up):
    """8 kWh/h when the returning meter delivers the gap, 7.75 when not."""
    coord, seed = await _day(hass, {8, 9}, catch_up=6.0 if caught_up else 0.0)
    level = 8.0 if caught_up else 7.75
    live = _learned(coord)
    assert live[0] == pytest.approx(10.0 + 0.1 * (level - 10.0))
    _, retrained = await _retrained(coord, seed)
    assert retrained == pytest.approx(live)


@pytest.mark.asyncio
async def test_track_c_skips_the_affected_hours(hass):
    whole, _ = await _day(hass, set(), track_c=True)
    coord, seed = await _day(hass, {8, 9}, track_c=True)
    # Every hour's target is 5 (MPC) + 3 kWh; 24 steps against 22.
    assert _learned(whole)[0] == pytest.approx(8.0 + 2.0 * 0.9 ** 24, abs=1e-3)
    assert _learned(coord)[0] == pytest.approx(8.0 + 2.0 * 0.9 ** 22, abs=1e-3)
    live = _learned(coord)
    _, retrained = await _retrained(coord, seed)
    assert retrained == pytest.approx(live, abs=1e-3)


@pytest.mark.asyncio
async def test_track_c_mpc_meter_is_not_missed(hass):
    """The MPC unit's energy comes from the MPC, not from its meter."""
    whole, _ = await _day(hass, set(), track_c=True)
    coord, seed = await _day(hass, set(range(24)), offline=BIG, track_c=True)
    assert _learned(coord) == _learned(whole)
    live = _learned(coord)
    _, retrained = await _retrained(coord, seed)
    assert retrained == pytest.approx(live, abs=1e-3)


@pytest.mark.asyncio
@pytest.mark.parametrize(("small_base", "learns"), [(0.5, True), (1.2, False)])
async def test_track_c_share_counts_the_mpc_unit(hass, small_base, learns):
    """The MPC unit has no learned base of its own; the panel is 5 % or 12 %
    of the 10 kWh house, not all of it."""
    coord = _coordinator(hass, daily=True, track_c=True, small_base=small_base)
    coord._correlation_data_per_unit[BIG] = {"0": {"normal": 0.0}}
    seed = {a: copy.deepcopy(getattr(coord, a))
            for a in ("_correlation_data", "_learned_u_coefficient")}
    for h in range(24):
        await _hour(coord, h, {BIG: 7.0} if h < 3 else {BIG: 7.0, SMALL: small_base})
    assert BIG not in coord._hourly_log[0]["unit_expected_base"]
    coord._daily_processor.fetch_mpc_buffer_and_cop = AsyncMock(return_value=(_mpc(7.0), None))
    await coord._process_daily_data(DAY)
    live = _learned(coord)
    assert (live != (10.0, 10.0)) is learns
    _, retrained = await _retrained(coord, seed)
    assert retrained == pytest.approx(live, abs=1e-3)


@pytest.mark.asyncio
@pytest.mark.parametrize(("small_base", "paused"), [(0.5, False), (1.2, True)])
async def test_a_unit_without_a_learned_base_counts_live_and_in_retrain(
    hass, small_base, paused,
):
    coord = _coordinator(hass, small_base=small_base)
    coord._correlation_data_per_unit[BIG] = {"0": {"normal": 0.0}}
    entry = await _hour(coord, 0, {BIG: 8.0})
    assert entry["model_base_before"] == 10.0
    assert (entry["learning_status"] == "paused_missing_sensor") is paused
    live = coord._correlation_data["0"]["normal"]
    coord._correlation_data["0"]["normal"] = 10.0
    result = await coord.retrain_from_history()
    assert result["skipped"] == int(paused)
    assert coord._correlation_data["0"]["normal"] == live


# ---------------------------------------------------------------------------
# Retrain, hourly learning
# ---------------------------------------------------------------------------


async def _mixed_hours(coord):
    for i in range(20):
        delta = {BIG: 8.0, SMALL: 1.0}
        if i % 4 == 1:
            del delta[SMALL]
        await _hour(coord, i, delta)
    for i in range(20, 30):
        delta = {BIG: 5.0, SMALL: 1.0}
        if i % 3 == 1:
            del delta[SMALL]
        await _hour(coord, i, delta, aux=True)


@pytest.mark.asyncio
async def test_track_a_retrain_learns_what_live_learned(hass):
    coord = _coordinator(hass)
    seed = copy.deepcopy((coord._correlation_data, coord._aux_coefficients))
    await _mixed_hours(coord)
    live = copy.deepcopy((coord._correlation_data, coord._aux_coefficients))
    assert live[0] != seed[0] and live[1] != seed[1]

    for current, start in zip((coord._correlation_data, coord._aux_coefficients), seed):
        current.clear()
        current.update(copy.deepcopy(start))
    result = await coord.retrain_from_history()
    # Live steps from the base rounded to 3 decimals, the retrain from 5.
    assert coord._correlation_data["0"]["normal"] == pytest.approx(
        live[0]["0"]["normal"], abs=1e-3
    )
    assert coord._aux_coefficients == live[1]
    assert result["skipped"] == 5 + 3
    # The unit that reported learned from every hour, paused ones included.
    assert result["per_unit_replay"]["units_skipped_not_reporting"] == 5 + 3
    assert result["per_unit_replay"]["hours_skipped_learning_status"] == 0


@pytest.mark.asyncio
async def test_retrain_learns_legacy_hours_as_before(hass):
    coord = _coordinator(hass)
    await _mixed_hours(coord)
    for entry in coord._hourly_log:
        del entry["units_reporting"]
    result = await coord.retrain_from_history()
    assert result["skipped"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("daily", [False, True])
async def test_dry_run_fit_leaves_paused_hours_out(hass, daily):
    coord = _coordinator(hass, daily=daily)
    await _mixed_hours(coord)
    result = await coord.retrain_from_history(dry_run=True)
    assert result["prediction_effect"]["hours"] == 30
    assert result["prediction_effect"]["fit"]["hours"] == 15
