"""Live learning learns a reported zero hour, through a real hour boundary.

``HourlyObservation.unit_breakdown`` is the meter map per-unit learning
reads: a unit at 0.0 reported and learns it, an absent unit did not report
and is skipped.  It used to drop units at 0 kWh, so live skipped every zero
hour while ``retrain_from_history`` learned it as 0.  The parity tests in
``test_per_unit_replay_parity`` hand the map straight to the learner and
could not see it, so these start from the coordinator.
"""
from __future__ import annotations

import copy

import pytest

from custom_components.heating_analytics.learning import LearningManager
from tests.test_hour_boundary_4d_routing import (
    SUNNY_END,
    _build_coordinator,
    _fill_sunny_collector,
)
from tests.test_missing_sensor_pause import BIG, SMALL, _coordinator, _hour


def _base(coord, sid):
    return coord._correlation_data_per_unit[sid]["0"]["normal"]


@pytest.mark.asyncio
async def test_a_cycling_unit_learns_its_average_and_retrain_agrees(hass):
    pattern = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0] * 12
    live = _coordinator(hass)
    for i, kwh in enumerate(pattern):
        await _hour(live, i, {BIG: 8.0, SMALL: kwh})

    assert _base(live, SMALL) == pytest.approx(0.3, abs=0.1)
    # The log keeps dropping zeros; ``units_reporting`` carries them.
    assert SMALL not in live._hourly_log[-1]["unit_breakdown"]
    assert SMALL in live._hourly_log[-1]["units_reporting"]

    replayed = _coordinator(hass)
    replayed._hourly_log = copy.deepcopy(live._hourly_log)
    await replayed.retrain_unit_from_history(SMALL)
    # Live steps from an expected base rounded to three decimals.
    assert _base(replayed, SMALL) == pytest.approx(_base(live, SMALL), abs=2e-3)


@pytest.mark.asyncio
async def test_a_sensor_that_did_not_report_is_still_skipped(hass):
    coord = _coordinator(hass)
    for i in range(20):
        await _hour(coord, i, {BIG: 8.0})
    assert _base(coord, SMALL) == 1.0


@pytest.mark.asyncio
@pytest.mark.parametrize(("delta", "lifted"), [({BIG: 0.0}, True), ({}, False)])
async def test_a_unit_the_sun_shut_down_lifts_its_solar_coefficient(hass, delta, lifted):
    coord = _coordinator(hass, solar=True)
    start = {"s": 0.1, "e": 0.0, "w": 0.0, "learned": True}
    coord._solar_coefficients_per_unit[BIG] = {
        "heating": dict(start), "cooling": dict(start),
    }
    coord._potential_battery_s = 0.6
    await _hour(coord, 12, {**delta, SMALL: 1.0}, sun=0.6)

    assert (BIG in coord._hourly_log[-1]["solar_dominant_entities"]) is lifted
    coeff = coord._solar_coefficients_per_unit[BIG]["heating"]["s"]
    assert (coeff > 0.1) is lifted


@pytest.mark.asyncio
@pytest.mark.parametrize(("delta", "learned"), [({BIG: 0.0}, True), ({}, False)])
async def test_a_unit_aux_heat_switched_off_learns_the_saving(hass, delta, learned):
    coord = _coordinator(hass)
    await _hour(coord, 0, {**delta, SMALL: 1.0}, aux=True)
    assert (coord._aux_coefficients_per_unit[BIG]["0"]["normal"] > 2.0) is learned


@pytest.mark.asyncio
@pytest.mark.parametrize("reported", [True, False])
async def test_the_4d_solar_correction_includes_a_unit_at_zero(hass, reported):
    """The correction global learning uses must cover the unit the sun stopped."""
    coord = _build_coordinator(hass, flag_4d=True)
    _fill_sunny_collector(coord)
    coord._correlation_data_per_unit = {
        "sensor.heater": {str(t): {"normal": 0.5} for t in range(5, 25)}
    }
    coord._hourly_expected_base_per_unit["sensor.heater"] = 0.5
    coefficients = {"sensor.heater": {
        "heating": {"s": 0.3, "e": 0.0, "w": 0.0, "diffuse": 0.0, "learned": True},
    }}
    coord._hourly_delta_per_unit = {"sensor.heater": 0.0} if reported else {}
    await coord._process_hourly_data(SUNNY_END)

    call = coord.learning.process_learning.call_args.kwargs
    delta = LearningManager()._compute_4d_normalization_delta(
        call["obs"], call["config"], coefficients,
    )
    if reported:
        assert delta > 0.0
    else:
        assert delta is None
