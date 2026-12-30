"""The repair issue for an energy sensor that has gone away, and its fix flow."""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from custom_components.heating_analytics import (
    async_remove_entry,
    async_unload_entry,
    handle_replace_sensor,
    repairs,
)
from custom_components.heating_analytics.const import (
    DOMAIN,
    MODE_COOLING,
    MODE_DHW,
    MODE_HEATING,
    MODE_OFF,
)
from tests.test_units_reporting_log import _coordinator, _prime_hour

LOST, OTHER, NEW = "sensor.lost", "sensor.other", "sensor.new"
ENTRY = "entry1"
ISSUE = f"energy_sensor_lost_{ENTRY}_{LOST}"
START = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)
LONG_AGO = START - timedelta(days=30)


def _log(reports: str, *, modes: dict | None = None, start=START) -> list[dict]:
    """One entry per character: ``x`` reported, ``.`` silent, ``d`` silent in
    DHW mode, ``?`` an entry from before ``units_reporting`` existed."""
    log = []
    for i, char in enumerate(reports):
        entry = {
            "timestamp": (start + timedelta(hours=i)).isoformat(),
            "unit_breakdown": {},
            "units_reporting": [OTHER] + ([LOST] if char == "x" else []),
            "unit_modes": {LOST: MODE_DHW} if char == "d" else dict(modes or {}),
        }
        if char == "?":
            del entry["units_reporting"]
        log.append(entry)
    return log


class _Registry:
    """Stands in for both the issue registry module and the registry."""

    IssueSeverity = SimpleNamespace(WARNING="warning")

    def __init__(self):
        self.issues = {}

    def async_get(self, hass):
        return self

    def async_get_issue(self, domain, issue_id):
        return self.issues.get((domain, issue_id))

    def async_create_issue(self, hass, domain, issue_id, **kwargs):
        self.issues[(domain, issue_id)] = SimpleNamespace(ignored=False, **kwargs)

    def async_delete_issue(self, hass, domain, issue_id):
        self.issues.pop((domain, issue_id), None)

    def async_ignore_issue(self, hass, domain, issue_id, ignore):
        self.issues[(domain, issue_id)].ignored = ignore


@pytest.fixture
def ir():
    with patch.object(repairs, "ir", _Registry()) as registry:
        yield registry


@pytest.fixture
def registered():
    """Entity registry content; empty means the lost sensor is unknown."""
    entries = {}
    with patch.object(repairs, "er") as er:
        er.async_get.return_value.async_get.side_effect = entries.get
        yield entries


def _setup(log, *, states=None, mode=MODE_HEATING, configured_at=LONG_AGO):
    hass = MagicMock()
    hass.is_running = True
    states = states or {}
    hass.states.get.side_effect = states.get
    coordinator = SimpleNamespace(
        hass=hass,
        entry=SimpleNamespace(entry_id=ENTRY, title="Huset", modified_at=configured_at),
        energy_sensors=[LOST],
        _hourly_log=log,
        _hourly_delta_per_unit={},
        get_unit_mode=lambda eid: mode,
        _get_float_state=lambda eid: (
            float(states[eid].state)
            if eid in states and states[eid].state != "unavailable"
            else None
        ),
        async_replace_sensor_and_reload=AsyncMock(return_value=True),
    )
    hass.data = {DOMAIN: {ENTRY: coordinator}}
    return coordinator


def _state(value):
    return SimpleNamespace(state=value, name="Varmepumpe")


def _raised(ir, coordinator):
    repairs.async_check_lost_sensors(coordinator.hass, coordinator)
    issue = ir.issues.get((DOMAIN, ISSUE))
    return issue.translation_key if issue else None


# --- raise -------------------------------------------------------------

@pytest.mark.parametrize("silent, expected", [(1, None), (2, "energy_sensor_missing")])
def test_unknown_entity_is_raised_after_two_hours(ir, registered, silent, expected):
    assert _raised(ir, _setup(_log("xxx" + "." * silent))) == expected


@pytest.mark.parametrize("silent, expected", [(23, None), (24, "energy_sensor_unavailable")])
def test_unavailable_entity_is_raised_after_a_full_day(ir, registered, silent, expected):
    coordinator = _setup(_log("xxx" + "." * silent), states={LOST: _state("unavailable")})
    assert _raised(ir, coordinator) == expected


def test_registered_entity_without_a_state_is_unavailable_not_missing(ir, registered):
    """A disabled entity is still known to Home Assistant."""
    registered[LOST] = SimpleNamespace(name=None, original_name="Varmepumpe")
    assert _raised(ir, _setup(_log("x" + "." * 23))) is None
    assert _raised(ir, _setup(_log("x" + "." * 24))) == "energy_sensor_unavailable"


def test_sensor_away_every_night_is_never_raised(ir, registered):
    log = _log(("x" + "." * 23) * 5)
    for end in range(1, len(log) + 1):
        assert _raised(
            ir, _setup(log[:end], states={LOST: _state("unavailable")})
        ) is None


def test_issue_content(ir, registered):
    coordinator = _setup(_log("xxx" + "." * 24), states={LOST: _state("unavailable")})
    _raised(ir, coordinator)
    issue = ir.issues[(DOMAIN, ISSUE)]
    assert issue.is_fixable is True
    assert issue.severity == "warning"
    assert issue.data == {"entry_id": ENTRY, "entity_id": LOST}
    assert issue.translation_placeholders == {
        "name": "Huset",
        "sensor": f"Varmepumpe ({LOST})",
        # The end of the last hour that reported.
        "since": "2026-12-01 03:00",
    }


def test_dhw_hours_neither_count_nor_end_the_streak(ir, registered):
    """A DHW unit is never in ``units_reporting``, even with a working meter."""
    states = {LOST: _state("unavailable")}
    assert _raised(ir, _setup(_log("x" + "d" * 40), states=states)) is None
    assert _raised(ir, _setup(_log("x" + "." * 12 + "d" * 5 + "." * 11), states=states)) is None
    assert _raised(
        ir, _setup(_log("x" + "." * 12 + "d" * 5 + "." * 12), states=states)
    ) == "energy_sensor_unavailable"


def test_other_logged_modes_count(ir, registered):
    log = _log("x..", modes={LOST: MODE_COOLING})
    assert _raised(ir, _setup(log)) == "energy_sensor_missing"


def test_entries_without_reporting_end_the_walk(ir, registered):
    assert _raised(ir, _setup(_log("?" * 50 + "."))) is None
    assert _raised(ir, _setup(_log("?" * 50 + ".."))) == "energy_sensor_missing"


def test_hours_before_the_last_configuration_change_do_not_count(ir, registered):
    """The log cannot tell a silent sensor from one not configured yet."""
    log = _log("." * 48)
    states = {LOST: _state("unavailable")}
    configured_at = START + timedelta(hours=24, minutes=1)
    assert _raised(ir, _setup(log, states=states, configured_at=configured_at)) is None
    # It never worked, and is reported all the same once a day has passed.
    configured_at = START + timedelta(hours=23, minutes=1)
    assert _raised(
        ir, _setup(log, states=states, configured_at=configured_at)
    ) == "energy_sensor_unavailable"
    assert ir.issues[(DOMAIN, ISSUE)].translation_placeholders["since"] == "2026-12-02 00:00"


def test_silent_but_readable_sensor_is_not_raised(ir, registered):
    assert _raised(ir, _setup(_log("x" + "." * 30), states={LOST: _state("12.5")})) is None


# --- hold and clear ----------------------------------------------------

def _with_issue(ir, coordinator):
    ir.async_create_issue(None, DOMAIN, ISSUE, translation_key="existing")
    return coordinator


def test_in_between_states_leave_the_issue_alone(ir, registered):
    # Reconfigured a moment ago: too few hours counted to raise it today.
    coordinator = _with_issue(ir, _setup(_log("x" + "." * 30), configured_at=START + timedelta(days=9)))
    assert _raised(ir, coordinator) == "existing"
    # Readable again, but not reported in the closed hour.
    coordinator = _setup(_log("x.."), states={LOST: _state("12.5")})
    assert _raised(ir, coordinator) == "existing"


def test_report_in_the_closed_hour_clears(ir, registered):
    coordinator = _with_issue(ir, _setup(_log("..x"), states={LOST: _state("12.5")}))
    coordinator._hourly_delta_per_unit[LOST] = 0.0
    assert _raised(ir, coordinator) is None


def test_readable_dhw_unit_clears(ir, registered):
    coordinator = _with_issue(
        ir, _setup(_log("x..d"), states={LOST: _state("12.5")}, mode=MODE_DHW)
    )
    assert _raised(ir, coordinator) is None


def test_off_clears_and_never_raises(ir, registered):
    assert _raised(ir, _with_issue(ir, _setup(_log("x" + "." * 50), mode=MODE_OFF))) is None


def test_nothing_happens_before_home_assistant_runs(ir, registered):
    coordinator = _setup(_log("x" + "." * 50))
    coordinator.hass.is_running = False
    assert _raised(ir, coordinator) is None
    assert _raised(ir, _with_issue(ir, coordinator)) == "existing"


def test_a_failure_stays_inside_and_with_its_sensor(ir, registered):
    coordinator = _setup(_log("x.."))
    coordinator.energy_sensors = ["sensor.broken", LOST]
    coordinator.get_unit_mode = lambda eid: 1 / 0 if eid == "sensor.broken" else MODE_HEATING
    assert _raised(ir, coordinator) == "energy_sensor_missing"


async def test_only_a_removed_sensor_or_entry_deletes_issues(ir, hass):
    """Unloading must not: a deleted issue has forgotten that it was ignored."""
    other_entry = (DOMAIN, f"energy_sensor_lost_entry2_{LOST}")
    outage = (DOMAIN, f"dni_dhi_outage_4d_active_{ENTRY}")
    foreign = ("other_domain", ISSUE)
    ours = {(DOMAIN, f"energy_sensor_lost_{ENTRY}_{eid}") for eid in (LOST, OTHER)}
    for domain, issue_id in ours | {other_entry, outage, foreign}:
        ir.async_create_issue(None, domain, issue_id)

    entry = SimpleNamespace(entry_id=ENTRY)
    hass.data = {DOMAIN: {ENTRY: SimpleNamespace(
        _async_save_data=AsyncMock(), _archive=SimpleNamespace(lock=asyncio.Lock()),
    )}}
    hass.config_entries.async_unload_platforms = AsyncMock(return_value=True)
    assert await async_unload_entry(hass, entry)
    assert ours <= set(ir.issues)

    # As at setup, after the sensor was removed in the reconfigure flow.
    repairs.async_delete_sensor_issues(hass, ENTRY, keep=[OTHER])
    assert ours & set(ir.issues) == {(DOMAIN, f"energy_sensor_lost_{ENTRY}_{OTHER}")}

    await async_remove_entry(hass, entry)
    assert set(ir.issues) == {other_entry, outage, foreign}


# --- fix flow ----------------------------------------------------------

async def _flow(ir, coordinator, *, issue=True):
    if issue:
        ir.async_create_issue(
            None, DOMAIN, ISSUE,
            translation_key="energy_sensor_missing",
            translation_placeholders={"sensor": LOST},
            data={"entry_id": ENTRY, "entity_id": LOST},
        )
    flow = await repairs.async_create_fix_flow(
        coordinator.hass, ISSUE, {"entry_id": ENTRY, "entity_id": LOST}
    )
    flow.hass = coordinator.hass
    flow.issue_id = ISSUE
    return flow


async def test_flow_opens_with_a_menu_that_explains(ir):
    flow = await _flow(ir, _setup([]))
    await flow.async_step_init()
    menu = flow.async_show_menu.call_args.kwargs
    assert menu["menu_options"] == ["replace", "ignore"]
    assert menu["description_placeholders"] == {"sensor": LOST}


async def test_ignore_keeps_the_issue(ir):
    """An abort: on any other result Home Assistant deletes the issue."""
    flow = await _flow(ir, _setup([]))
    assert await flow.async_step_ignore() == {"type": "abort", "reason": "issue_ignored"}
    assert ir.issues[(DOMAIN, ISSUE)].ignored is True


async def test_ignore_after_the_sensor_came_back(ir):
    flow = await _flow(ir, _setup([]), issue=False)
    assert (await flow.async_step_ignore())["reason"] == "already_resolved"


async def test_replace_shows_a_form_with_placeholders(ir):
    flow = await _flow(ir, _setup([]))
    assert (await flow.async_step_replace())["type"] == "form"
    form = flow.async_show_form.call_args.kwargs
    assert form["errors"] == {}
    assert form["description_placeholders"] == {"sensor": LOST}


async def test_replace_runs_the_replacement(ir):
    coordinator = _setup([], states={NEW: _state("1.0")})
    flow = await _flow(ir, coordinator)
    result = await flow.async_step_replace({"new_entity_id": NEW})
    assert result["type"] == "create_entry"
    coordinator.async_replace_sensor_and_reload.assert_awaited_once_with(LOST, NEW)


@pytest.mark.parametrize("new_id, accepted, errors", [
    (OTHER, True, {"new_entity_id": "already_configured"}),
    ("sensor.nowhere", True, {"new_entity_id": "entity_not_found"}),
    (NEW, False, {"base": "replace_failed"}),
])
async def test_failed_replacement_is_a_form_error(ir, new_id, accepted, errors):
    coordinator = _setup([], states={NEW: _state("1.0"), OTHER: _state("1.0")})
    coordinator.energy_sensors = [LOST, OTHER]
    coordinator.async_replace_sensor_and_reload.return_value = accepted
    flow = await _flow(ir, coordinator)
    result = await flow.async_step_replace({"new_entity_id": new_id})
    assert result["type"] == "form"
    assert flow.async_show_form.call_args.kwargs["errors"] == errors
    assert not flow.async_create_entry.called


@pytest.mark.parametrize("break_it, reason", [
    (lambda c: c.hass.config_entries.async_get_entry.configure_mock(return_value=None), "entry_not_found"),
    (lambda c: c.hass.data[DOMAIN].clear(), "not_loaded"),
    (lambda c: c.energy_sensors.remove(LOST), "already_resolved"),
])
async def test_replace_aborts_when_there_is_nothing_to_replace(ir, break_it, reason):
    coordinator = _setup([], states={NEW: _state("1.0")})
    break_it(coordinator)
    flow = await _flow(ir, coordinator)
    result = await flow.async_step_replace({"new_entity_id": NEW})
    assert result == {"type": "abort", "reason": reason}
    assert not coordinator.async_replace_sensor_and_reload.called


async def test_irradiance_issue_still_gets_its_own_flow():
    flow = await repairs.async_create_fix_flow(
        MagicMock(), f"dni_dhi_outage_4d_active_{ENTRY}", {"entry_id": ENTRY}
    )
    assert isinstance(flow, repairs.DniDhiOutageRepairFlow)


# --- wiring ------------------------------------------------------------

async def test_checked_at_the_hour_boundary_with_the_closed_hour(hass):
    """After the log append, before the hour's reports are reset."""
    coordinator = _coordinator(hass)
    _prime_hour(coordinator, aux=False, delta={"sensor.heater": 1.5})
    seen = []
    with patch(
        "custom_components.heating_analytics.hourly_processor.async_check_lost_sensors",
        lambda h, c: seen.append((len(c._hourly_log), dict(c._hourly_delta_per_unit))),
    ):
        await coordinator._process_hourly_data(datetime(2023, 10, 27, 13, 0, 0))
    assert seen == [(1, {"sensor.heater": 1.5})]


@pytest.mark.parametrize("accepted", [True, False])
async def test_service_and_repair_share_replace_and_reload(hass, accepted):
    coordinator = _coordinator(hass)
    coordinator.async_replace_sensor_source = AsyncMock(return_value=accepted)
    hass.config_entries.async_reload = AsyncMock()
    hass.data = {DOMAIN: {"e": coordinator}}
    await handle_replace_sensor(
        hass, SimpleNamespace(data={"old_entity_id": LOST, "new_entity_id": NEW})
    )
    coordinator.async_replace_sensor_source.assert_awaited_once_with(LOST, NEW)
    assert hass.config_entries.async_reload.await_count == int(accepted)
