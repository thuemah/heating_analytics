"""The deviation describes the house without guests.

A unit in guest mode takes two things out of every "used minus expected"
figure: what it used, and the part of the expected energy that belongs to
it.  The second is what the unit's own model expects, weighted by how much
of the unit the house model contains (``helpers.guest_model_weight``).

Most tests below state it as an equality: the same house with and without
the guest unit has to show the same deviation.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from unittest.mock import MagicMock, patch

import pytest

from custom_components.heating_analytics import coordinator as coordinator_module
from custom_components.heating_analytics.const import (
    ATTR_DEVIATION,
    ATTR_ENERGY_TODAY,
    ATTR_EXPECTED_TODAY,
    ATTR_FORECAST_TODAY,
    ATTR_LAST_HOUR_DEVIATION,
    ATTR_LAST_HOUR_DEVIATION_PCT,
    ATTR_MIDNIGHT_FORECAST,
    MODE_COOLING,
    MODE_DHW,
    MODE_GUEST_COOLING,
    MODE_GUEST_HEATING,
    MODE_HEATING,
    MODE_OFF,
)
from custom_components.heating_analytics.helpers import guest_model_weight, hour_start_utc
from custom_components.heating_analytics.sensor import (
    HeatingDeviationSensor,
    HeatingLastHourDeviationSensor,
)
from tests.test_missing_sensor_pause import BIG, SMALL, _coordinator

MIDNIGHT = datetime(2026, 1, 10)
FUTURE = 100.0


def _past(hours, mode=None, *, temp_key="0", until=MIDNIGHT):
    """``hours`` logged hours ending at ``until``; ``mode`` is SMALL's."""
    return [
        {
            "timestamp": (until - timedelta(hours=hours - i)).isoformat(),
            "hour": (until - timedelta(hours=hours - i)).hour,
            "temp": 0.0,
            "temp_key": temp_key,
            "wind_bucket": "normal",
            "unit_modes": {} if mode is None else {SMALL: mode},
        }
        for i in range(hours)
    ]


# ---------------------------------------------------------------------------
# How much of the unit the house model contains
# ---------------------------------------------------------------------------


def _weight(log, temp_key="0", before=MIDNIGHT):
    return guest_model_weight(log, SMALL, temp_key, hour_start_utc(before))


@pytest.mark.parametrize(
    ("mode", "weight"),
    [
        (None, 1.0),  # unit_modes is sparse: not listed is heating
        (MODE_COOLING, 1.0),
        (MODE_OFF, 0.0),
        (MODE_DHW, 0.0),
    ],
)
def test_the_weight_is_the_share_of_hours_the_model_learned_the_unit(mode, weight):
    assert _weight(_past(48, mode)) == weight
    mixed = _past(24, mode, until=MIDNIGHT - timedelta(hours=72)) + _past(72, MODE_OFF)
    assert _weight(mixed) == weight / 4


@pytest.mark.parametrize("guest", [MODE_GUEST_HEATING, MODE_GUEST_COOLING])
def test_guest_hours_say_nothing(guest):
    log = _past(30, until=MIDNIGHT - timedelta(hours=100)) + _past(100, guest)
    assert _weight(log) == 1.0
    assert _weight(_past(100, guest)) == 0.0
    assert _weight([]) == 0.0


def test_only_similar_temperatures_count():
    """A unit that heats only when it is cold."""
    log = (
        _past(24, temp_key="-8", until=MIDNIGHT - timedelta(hours=72))
        + _past(72, MODE_OFF, temp_key="8")
    )
    assert _weight(log, "-10") == 1.0
    assert _weight(log, "10") == 0.0
    # Three degrees away is not similar; then every hour counts.
    assert _weight(log, "-11") == _weight(log, "11") == _weight(log, None) == 0.25


def test_too_few_hours_at_the_temperature_use_every_hour():
    cold = _past(23, temp_key="0", until=MIDNIGHT - timedelta(hours=23))
    assert _weight(cold + _past(23, MODE_OFF, temp_key="9")) == 0.5
    cold = _past(24, temp_key="0", until=MIDNIGHT - timedelta(hours=24))
    assert _weight(cold + _past(24, MODE_OFF, temp_key="9")) == 1.0


def test_only_earlier_hours_count():
    log = _past(24, MODE_OFF) + _past(24, until=MIDNIGHT + timedelta(hours=24))
    assert _weight(log) == 0.0
    assert _weight(log, before=MIDNIGHT + timedelta(hours=24)) == 0.5


def test_imported_hours_have_no_modes_and_do_not_count():
    imported = _past(48, until=MIDNIGHT - timedelta(hours=24))
    for entry in imported:
        del entry["unit_modes"]
    assert _weight(imported + _past(24, MODE_OFF)) == 0.0


# ---------------------------------------------------------------------------
# A real coordinator
# ---------------------------------------------------------------------------


class _House:
    """BIG heats every day.  The house uses what the caller says.

    ``expected`` is each unit's own model per hour and ``house`` the global
    model (also the plan).  ``aux_kwh`` is what auxiliary heat saves per
    hour: the net figures are given, gross is net plus this.
    """

    def __init__(self, hass, *, usual=MODE_OFF, mode=None, house=10.0, expected=None,
                 aux_kwh=0.0):
        self.coord = _coordinator(hass)
        self.coord.hass.states.get = MagicMock(return_value=None)
        self.coord._hourly_log = _past(48, usual)
        self.house = house
        self.expected = expected or {BIG: 10.0, SMALL: 1.0}
        self.aux_kwh = aux_kwh
        self.coord.auxiliary_heating_active = aux_kwh > 0
        self.mode(mode or usual)
        forecast = self.coord.forecast
        forecast.get_forecast_for_hour.return_value = {"_source": "primary"}
        self.plan = (house, self.expected)  # of the completed hours
        forecast._process_forecast_item.side_effect = lambda *a, ignore_aux=False, **k: (
            self.plan[0] + (aux_kwh if ignore_aux else 0.0), *[0.0] * 5,
            {eid: {"net_kwh": kwh} for eid, kwh in self.plan[1].items()},
        )
        forecast.get_plan_for_hour.side_effect = lambda *a, ignore_aux=False, **k: (
            house + (aux_kwh if ignore_aux else 0.0),
            {eid: {"net_kwh": kwh} for eid, kwh in self.expected.items()},
        )
        forecast.calculate_future_energy.return_value = (FUTURE, 0.0, {})
        forecast.calculate_uncertainty_stats.return_value = {}
        forecast.calculate_per_source_uncertainty_stats.return_value = {}
        forecast.calculate_plan_revision_impact.return_value = {}
        self.coord.data[ATTR_MIDNIGHT_FORECAST] = 200.0
        self.coord.data["current_calc_temp"] = 0.0
        self.hour = 0

    def mode(self, mode):
        self.coord._unit_modes[SMALL] = mode

    def use(self, *, minutes=60, **kwh):
        """``minutes`` of the running hour, with ``big`` and ``small`` kWh."""
        collector = self.coord._collector
        for eid, value in ((BIG, kwh.get("big", 0.0)), (SMALL, kwh.get("small", 0.0))):
            self.coord._hourly_delta_per_unit.setdefault(eid, 0.0)
            self.coord._hourly_delta_per_unit[eid] += value
            self.coord._daily_individual[eid] = self.coord._daily_individual.get(eid, 0.0) + value
            collector.energy_hour += value
            self.coord._accumulated_energy_today += value
        collector.expected_energy_hour += self.house * minutes / 60
        collector.aux_impact_hour += self.aux_kwh * minutes / 60
        for eid, value in self.expected.items():
            collector.expected_per_unit[eid] = (
                collector.expected_per_unit.get(eid, 0.0) + value * minutes / 60
            )
        return self

    async def log(self):
        """Finish the running hour and return its log entry."""
        collector = self.coord._collector
        collector.start_time = MIDNIGHT + timedelta(hours=self.hour)
        collector.sample_count = 60
        collector.correction_sum = 6000.0
        collector.wind_values = [0.0] * 60
        collector.aux_count = 60 if self.aux_kwh else 0
        await self.coord._process_hourly_data(collector.start_time + timedelta(hours=1))
        return self.coord._hourly_log[-1]

    async def close(self, **kwh):
        entry = await self.use(**kwh).log()
        self.hour += 1
        return entry

    def update(self, minute=0):
        """What the per-minute update publishes: (data, sensor attributes)."""
        now = MIDNIGHT + timedelta(hours=self.hour, minutes=minute)
        self.coord.data[ATTR_ENERGY_TODAY] = round(self.coord._accumulated_energy_today, 3)
        with patch.object(coordinator_module.dt_util, "now", return_value=now):
            self.coord._update_accumulated_impacts(now)
            self.coord._update_daily_budgets(self.house, now, minute)
            self.coord._update_deviation_stats()
            attributes = HeatingDeviationSensor(self.coord, MagicMock()).extra_state_attributes
        return self.coord.data, attributes

    def deviations(self, minute=0):
        """Every published deviation of the house."""
        data, attributes = self.update(minute)
        return {
            "state": data[ATTR_DEVIATION],
            "last_hour": data[ATTR_LAST_HOUR_DEVIATION],
            "last_hour_pct": data[ATTR_LAST_HOUR_DEVIATION_PCT],
            "adjusted": data["weather_adjusted_deviation"]["deviation_kwh"],
            "adjusted_pct": data["weather_adjusted_deviation"]["deviation_pct"],
            **{
                key: attributes[key] for key in (
                    "deviation_current_kwh", "deviation_current_pct",
                    "deviation_projected_kwh", "thermodynamic_deviation_kwh",
                )
            },
        }


# (the guest unit's usual mode, the house with it, the same house without it)
IN_THE_MODEL = (None, {"house": 10.0, "expected": {BIG: 7.0, SMALL: 3.0}},
                {"house": 7.0, "expected": {BIG: 7.0}})
NOT_IN_THE_MODEL = (MODE_OFF, {"house": 7.0, "expected": {BIG: 7.0, SMALL: 3.0}},
                    {"house": 7.0, "expected": {BIG: 7.0}})
# Each hour: what BIG used, what the guest unit used.
HOURS = [(7.0, 4.0), (9.5, 0.0), (6.0, 2.0)]


@pytest.mark.asyncio
@pytest.mark.parametrize("aux_kwh", [0.0, 2.0])
@pytest.mark.parametrize("guest", [MODE_GUEST_HEATING, MODE_GUEST_COOLING])
@pytest.mark.parametrize("case", [IN_THE_MODEL, NOT_IN_THE_MODEL])
async def test_the_deviation_is_that_of_the_house_without_the_guest(
    hass, case, guest, aux_kwh
):
    usual, with_guest, without = case
    shown = []
    for config, mode in ((with_guest, guest), (without, MODE_OFF)):
        house = _House(hass, usual=usual or MODE_HEATING, mode=mode, aux_kwh=aux_kwh, **config)
        seen = []
        for big, small in HOURS:
            guest_kwh = small if mode == guest else 0.0
            house.use(minutes=30, big=big / 2, small=guest_kwh / 2)
            seen.append(house.deviations(30))
            house.use(minutes=30, big=big / 2, small=guest_kwh / 2)
            await house.log()
            house.hour += 1
            seen.append(house.deviations())
        shown.append(seen)
    assert shown[0] == shown[1]
    assert shown[0][-1]["deviation_current_kwh"] == 1.5  # 22.5 used of 21


@pytest.mark.asyncio
async def test_a_unit_that_is_off_without_guests_comes_on_top_of_the_plan(hass):
    house = _House(hass, mode=MODE_GUEST_HEATING)
    entry = await house.close(big=10.0, small=4.0)
    assert (entry["guest_impact_kwh"], entry["guest_expected_kwh"]) == (4.0, 0.0)

    data, attributes = house.use(minutes=30, big=5.0, small=3.0).update(30)
    # 22 used, the 5 the house has left of this hour's plan, and the future.
    assert data[ATTR_FORECAST_TODAY] == data["forecast_today_gross"] == 22.0 + 5.0 + FUTURE
    assert data[ATTR_DEVIATION] == 0.0
    assert attributes["deviation_projected_kwh"] == 0.0
    # The totals stay totals.
    assert (attributes["current_usage_kwh"], attributes["model_expected_sofar_kwh"]) == (22.0, 15.0)
    assert attributes["accumulated_guest_impact_kwh"] == 7.0
    assert attributes["accumulated_guest_expected_kwh"] == 0.0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("small", "total"),
    [
        (1.0, 6.0),  # 2 of its own 3 left in the plan
        (5.0, 8.0),  # 2 more than its own; the house's 3 are untouched
    ],
)
async def test_a_unit_that_always_heats_first_uses_its_own_part_of_the_plan(hass, small, total):
    house = _House(hass, usual=MODE_HEATING, mode=MODE_GUEST_HEATING, house=6.0,
                   expected={BIG: 3.0, SMALL: 3.0})
    data, _ = house.update()
    assert data[ATTR_FORECAST_TODAY] == 6.0 + FUTURE

    data, attributes = house.use(minutes=30, big=1.5, small=small).update(30)
    assert data[ATTR_FORECAST_TODAY] == total + FUTURE
    assert data[ATTR_DEVIATION] == 0.0
    assert attributes["accumulated_guest_expected_kwh"] == 1.5
    assert attributes["deviation_current_kwh"] == 0.0

    # Once the hour is over the total is what was used and the future.
    await house.use(minutes=30, big=1.5, small=0.0).log()
    house.hour += 1
    data, _ = house.update()
    assert data[ATTR_FORECAST_TODAY] == 3.0 + small + 6.0 + FUTURE


@pytest.mark.asyncio
async def test_the_figures_reconcile(hass):
    house = _House(hass, usual=MODE_HEATING, mode=MODE_GUEST_HEATING,
                   expected={BIG: 6.5, SMALL: 3.5})
    await house.close(big=8.0, small=5.0)
    _, a = house.use(minutes=30, big=4.0, small=1.0).update(30)
    assert a["deviation_current_kwh"] == pytest.approx(
        (a["current_usage_kwh"] - a["accumulated_guest_impact_kwh"])
        - (a["model_expected_sofar_kwh"] - a["accumulated_guest_expected_kwh"]), abs=0.06)
    assert a["deviation_current_kwh"] == 2.2  # 12 used of 9.75 (2.25 rounds to even)


@pytest.mark.asyncio
async def test_the_withdrawn_part_never_exceeds_the_expected_energy(hass):
    house = _House(hass, usual=MODE_HEATING, mode=MODE_GUEST_HEATING, house=2.0,
                   expected={BIG: 1.0, SMALL: 3.0})
    entry = await house.close(big=0.0, small=3.0)
    assert entry["guest_expected_kwh"] == 2.0
    data, _ = house.update()
    assert data[ATTR_DEVIATION] == 0.0
    assert data[ATTR_FORECAST_TODAY] == 3.0 + 2.0 + FUTURE


@pytest.mark.asyncio
@pytest.mark.parametrize("guest_plan", [0.0, 4.0])
async def test_the_plan_loses_the_guests_part_of_the_plan(hass, guest_plan):
    """Milder or colder than planned: the plan held more or less of the unit
    than was expected of it in the weather that came."""
    house = _House(hass, usual=MODE_HEATING, mode=MODE_GUEST_HEATING,
                   expected={BIG: 7.0, SMALL: 3.0})
    house.plan = (8.0 + guest_plan, {BIG: 8.0, SMALL: guest_plan})
    entry = await house.close(big=7.0, small=5.0)
    assert (entry["guest_expected_kwh"], entry["guest_forecast_kwh"]) == (3.0, guest_plan)

    data, attributes = house.update()
    # BIG used 7 of the 8 kWh planned for it, and what the model expected.
    assert attributes["deviation_projected_kwh"] == -1.0
    assert data[ATTR_DEVIATION] == -0.5  # of the 200 kWh plan
    assert attributes["deviation_current_kwh"] == 0.0


@pytest.mark.asyncio
@pytest.mark.parametrize("no_plan", ["no forecast", "zero"])
async def test_an_hour_without_a_plan_uses_the_expected_energy(hass, no_plan):
    house = _House(hass, usual=MODE_HEATING, mode=MODE_GUEST_HEATING,
                   expected={BIG: 7.0, SMALL: 3.0})
    if no_plan == "zero":
        house.plan = (0.0, {BIG: 0.0, SMALL: 0.0})
    else:
        house.coord.forecast.get_forecast_for_hour.return_value = None
    entry = await house.close(big=7.0, small=5.0)
    assert entry["guest_forecast_kwh"] == 3.0
    assert house.update()[0][ATTR_DEVIATION] == 0.0


@pytest.mark.asyncio
async def test_an_hour_logged_before_the_plan_share_existed(hass):
    house = _House(hass, usual=MODE_HEATING, mode=MODE_GUEST_HEATING,
                   expected={BIG: 7.0, SMALL: 3.0})
    entry = await house.close(big=7.0, small=5.0)
    del entry["guest_forecast_kwh"]
    assert house.update()[0][ATTR_DEVIATION] == 0.0


@pytest.mark.asyncio
async def test_without_a_reference_forecast_the_live_model_is_the_plan(hass):
    house = _House(hass, usual=MODE_HEATING, mode=MODE_GUEST_HEATING)
    house.coord.forecast.get_plan_for_hour.side_effect = lambda *a, **k: (0.0, {})
    house.coord.data["current_unit_breakdown"] = {
        BIG: {"net_kwh": 7.0}, SMALL: {"net_kwh": 3.0},
    }
    data, _ = house.use(minutes=30, big=3.5, small=8.0).update(30)
    assert data[ATTR_FORECAST_TODAY] == 11.5 + 3.5 + FUTURE
    assert data[ATTR_DEVIATION] == 0.0


@pytest.mark.asyncio
async def test_the_log_keeps_metered_minus_expected(hass):
    house = _House(hass, usual=MODE_HEATING, mode=MODE_GUEST_HEATING,
                   expected={BIG: 7.0, SMALL: 3.0})
    entry = await house.close(big=7.7, small=5.0)
    assert (entry["deviation"], entry["deviation_pct"]) == (2.7, 27.0)
    assert (entry["actual_kwh"], entry["expected_kwh"]) == (12.7, 10.0)

    sensor = HeatingLastHourDeviationSensor(house.coord, MagicMock())
    attributes = sensor.extra_state_attributes
    assert sensor.native_value == 0.7
    assert attributes["percentage"] == 10.0
    assert (attributes["last_hour_actual_kwh"], attributes["last_hour_expected_kwh"]) == (12.7, 10.0)
    assert attributes["last_hour_guest_impact_kwh"] == 5.0
    assert attributes["last_hour_guest_expected_kwh"] == 3.0


@pytest.mark.asyncio
async def test_the_log_is_read_once_an_hour(hass):
    house = _House(hass, mode=MODE_GUEST_HEATING)
    with patch.object(
        coordinator_module, "guest_model_weight", wraps=guest_model_weight
    ) as weight:
        for minute in range(5):
            house.use(minutes=1, small=0.1).update(minute)
        assert weight.call_count == 1
        await house.log()
        house.hour += 1
        house.use(minutes=1, small=0.1).update()
        assert weight.call_count == 2


# ---------------------------------------------------------------------------
# No guests: nothing changes
# ---------------------------------------------------------------------------

# Recorded with this day on the version before guest units were held out.
BEFORE = {
    "data": {
        "energy_today_kwh": 9.58, "expected_today_kwh": 7.953,
        "predicted_kwh": 110.62, "predicted_gross": 111.85,
        "forecast_today_kwh": 110.58, "forecast_today_gross": 111.19,
        "deviation_percent": -0.3,
        "thermodynamic_projection_kwh": 110.39,
        "thermodynamic_deviation_kwh": 1.63, "thermodynamic_deviation_pct": 1.5,
        "confidence_interval_lower": 108.78, "confidence_interval_upper": 112.38,
        "last_hour_deviation_kwh": -0.147, "last_hour_deviation_pct": -4.4,
        "accumulated_guest_impact_kwh": 0.0,
        "weather_adjusted_deviation": {
            "deviation_kwh": 1.63, "deviation_pct": 20.5, "current_deviation_kwh": 1.63,
            "weather_impact_kwh": 0.0,
            "explanation": "Forecast Accuracy Adjustment: You are using +1.6 kWh "
                           "(+20.5%) more than the model expects 📈",
        },
    },
    "attributes": {
        "deviation_summary": "Using 1.6 kWh (+20.5%) more than typical",
        "current_usage_kwh": 9.6, "model_expected_sofar_kwh": 8.0,
        "deviation_current_kwh": 1.6, "deviation_current_pct": 20.5,
        "deviation_projected_kwh": 0.0,
        "thermodynamic_deviation_kwh": 1.63, "thermodynamic_deviation_pct": 1.5,
        "accumulated_guest_impact_kwh": 0.0,
        "unusual_above": [], "unusual_below": [],
    },
    "last_hour": {
        "percentage": -4.4, "last_hour_guest_impact_kwh": 0.0,
        "last_hour_expected_kwh": 3.337, "last_hour_actual_kwh": 3.19,
    },
    "log": {
        "deviation": -0.147, "deviation_pct": -4.4, "expected_kwh": 3.337,
        "actual_kwh": 3.19, "guest_impact_kwh": 0.0,
    },
}


@pytest.mark.asyncio
async def test_a_house_without_guests_shows_what_it_always_did(hass):
    """An aux hour, a unit that is Off but heats, and awkward decimals."""
    house = _House(hass, house=3.337, expected={BIG: 3.1, SMALL: 0.77}, aux_kwh=0.613)
    await house.close(big=3.123, small=0.317)
    house.aux_kwh = 0.0
    house.coord.auxiliary_heating_active = False
    house.mode(MODE_COOLING)
    await house.close(big=2.719, small=0.471)
    house.mode(MODE_OFF)
    data, attributes = house.use(minutes=23, big=1.931, small=1.019).update(23)
    shown = {
        "data": data,
        "attributes": attributes,
        "last_hour": HeatingLastHourDeviationSensor(house.coord, MagicMock()).extra_state_attributes,
        "log": house.coord._hourly_log[-1],
    }
    assert {
        part: {key: shown[part][key] for key in before} for part, before in BEFORE.items()
    } == BEFORE
    assert attributes["contributors"]["above_expected"] == [
        {"name": BIG, "deviation_kwh": 0.38, "confidence": "low"}
    ]
    assert data["accumulated_guest_expected_kwh"] == 0.0
    assert data["guest_projected_deviation_kwh"] == 0.0


# ---------------------------------------------------------------------------
# Contributors and summary
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_guest_unit_shows_its_use_and_is_not_named(hass):
    house = _House(hass, mode=MODE_GUEST_HEATING)
    await house.close(big=12.0, small=8.0)
    _, attributes = house.use(minutes=30, big=5.0, small=1.0).update(30)

    (guest,) = attributes["contributors"]["guest_units"]
    assert (guest["name"], guest["energy_kwh"]) == (SMALL, 9.0)
    assert guest["energy_kwh"] == attributes["accumulated_guest_impact_kwh"]
    # Its own expected use is no more than 1.5 of the 9.
    assert guest["deviation_kwh"] == 7.5
    assert attributes["deviation_summary"] == (
        f"Using 2.0 kWh (+13.3%) more than typical - mainly from {BIG}"
        " - guest heaters used 9.0 kWh, which is not counted"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("now", [MODE_HEATING, MODE_OFF])
async def test_a_unit_that_left_guest_mode_keeps_its_guest_use_apart(hass, now):
    house = _House(hass, mode=MODE_GUEST_HEATING)
    await house.close(big=10.0, small=6.0)
    await house.close(big=10.0, small=5.0)
    house.mode(now)
    house.expected = {BIG: 10.0} if now == MODE_OFF else {BIG: 10.0, SMALL: 1.0}
    await house.close(big=12.5, small=1.4)
    _, attributes = house.update()

    contributors = attributes["contributors"]
    # Its score and flag belong to the other hours.
    assert contributors["guest_units"] == [
        {"name": SMALL, "deviation_kwh": 9.0, "confidence": "low", "energy_kwh": 11.0}
    ]
    assert [x["name"] for x in contributors["above_expected"]][0] == BIG
    if now == MODE_OFF:
        assert contributors["off_units"][0]["energy_kwh"] == 1.4
        assert contributors["off_units"][0]["deviation_kwh"] == 1.4
    else:
        assert contributors["above_expected"][1]["deviation_kwh"] == 0.4
        assert "off_units" not in contributors
    assert f"mainly from {BIG}" in attributes["deviation_summary"]


@pytest.mark.asyncio
async def test_a_unit_in_guest_mode_since_noon_shows_only_its_guest_use(hass):
    house = _House(hass, usual=MODE_HEATING)
    await house.close(big=9.0, small=6.0)
    house.mode(MODE_GUEST_HEATING)
    _, attributes = house.use(minutes=30, big=4.5, small=2.0).update(30)
    (guest,) = attributes["contributors"]["guest_units"]
    assert (guest["energy_kwh"], guest["deviation_kwh"]) == (2.0, 1.5)
    assert attributes["accumulated_guest_impact_kwh"] == 2.0


@pytest.mark.asyncio
@pytest.mark.parametrize(("kwh", "listed"), [(3.0, True), (0.2, True), (0.19, False)])
async def test_an_off_unit_that_uses_energy_is_visible(hass, kwh, listed):
    house = _House(hass, expected={BIG: 10.0})
    await house.close(big=10.0, small=kwh)
    _, attributes = house.update()

    contributors = attributes["contributors"]
    assert ("off_units" in contributors) is listed
    if listed:
        (off,) = contributors["off_units"]
        assert (off["name"], off["energy_kwh"], off["deviation_kwh"]) == (SMALL, kwh, kwh)
    assert attributes["unusual_above"] == attributes["unusual_below"] == []
    assert SMALL not in [x["name"] for x in contributors.get("above_expected", [])]
    # Not held out: it counts, and it can be named.
    assert attributes["deviation_current_kwh"] == round(kwh, 1)
    assert (f"mainly from {SMALL}" in attributes["deviation_summary"]) is (kwh > 1.0)


@pytest.mark.parametrize(("mode", "section"), [
    (MODE_GUEST_HEATING, "guest_units"), (MODE_OFF, "off_units"),
])
def test_both_lists_are_ordered_by_use_and_stop_at_three(mode, section):
    """The breakdown is ordered by deviation."""
    coord = MagicMock()
    coord.get_unit_mode = lambda eid: mode
    coord._collector.sample_count = 0
    coord.data = {"deviation_breakdown": [
        {"entity_id": name, "name": name, "deviation": deviation, "confidence": "low",
         "actual": used, "guest_kwh": used, "guest_deviation": deviation}
        for name, deviation, used in [("a", 4.0, 5.0), ("b", 3.0, 9.0), ("c", 2.0, 2.5), ("d", 1.0, 7.0)]
    ]}
    listed = HeatingDeviationSensor(coord, MagicMock()).extra_state_attributes
    assert [(x["name"], x["energy_kwh"]) for x in listed["contributors"][section]] == [
        ("b", 9.0), ("d", 7.0), ("a", 5.0),
    ]
