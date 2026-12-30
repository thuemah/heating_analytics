"""The repair notice for a unit set to Off that keeps using electricity."""
from __future__ import annotations

import asyncio
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from zoneinfo import ZoneInfo

import pytest

from custom_components.heating_analytics import (
    async_remove_entry,
    async_unload_entry,
    repairs,
)
from custom_components.heating_analytics.const import (
    DOMAIN,
    MODE_COOLING,
    MODE_DHW,
    MODE_GUEST_HEATING,
    MODE_HEATING,
    MODE_OFF,
)
from tests.test_lost_sensor_repair import _Registry
from tests.test_units_reporting_log import _coordinator, _prime_hour

UNIT, OTHER, NEW = "sensor.heater", "sensor.cable", "sensor.heater_v2"
ENTRY = "entry1"
ISSUE = f"off_unit_in_use_{ENTRY}_{UNIT}"
TODAY = date(2026, 12, 10)
HEATED = [0.5] * 24
IDLE = [0.0] * 24


def _day(ago: int, kwh=HEATED, *, mode=MODE_OFF, today=TODAY, tz=timezone.utc) -> list[dict]:
    """The logged hours of one local day; 24 values, or fewer for a short day."""
    start = datetime.combine(today - timedelta(days=ago), datetime.min.time(), tz)
    start = start.astimezone(timezone.utc)
    return [
        {
            "timestamp": (start + timedelta(hours=i)).astimezone(tz).isoformat(),
            # As logged: 0 kWh is left out, and so is the heating mode.
            "unit_breakdown": {UNIT: value} if value else {},
            "unit_modes": {} if mode == MODE_HEATING else {UNIT: mode},
        }
        for i, value in enumerate(kwh)
    ]


def _log(*days) -> list[dict]:
    """The given days (kWh lists) up to and including yesterday."""
    return [
        entry
        for ago, kwh in zip(range(len(days), 0, -1), days)
        for entry in _day(ago, kwh)
    ]


@pytest.fixture
def ir():
    with patch.object(repairs, "ir", _Registry()) as registry, patch.object(repairs, "er") as er:
        er.async_get.return_value.async_get.return_value = None
        yield registry


def _setup(log, *, mode=MODE_OFF):
    hass = MagicMock()
    hass.is_running = True
    hass.states.get.side_effect = {UNIT: SimpleNamespace(name="Panelovn")}.get
    modes = {UNIT: mode}

    async def set_mode(entity_id, new_mode):
        modes[entity_id] = new_mode

    coordinator = SimpleNamespace(
        hass=hass,
        entry=SimpleNamespace(entry_id=ENTRY, title="Huset"),
        energy_sensors=[UNIT],
        _hourly_log=log,
        get_unit_mode=lambda eid: modes.get(eid, MODE_HEATING),
        async_set_unit_mode=set_mode,
    )
    hass.data = {DOMAIN: {ENTRY: coordinator}}
    return coordinator


def _check(ir, coordinator, today=TODAY):
    now = datetime.combine(today, datetime.min.time(), timezone.utc)
    with patch.object(repairs.dt_util, "now", return_value=now):
        repairs.async_check_off_units(coordinator.hass, coordinator)
    return ir.issues.get((DOMAIN, ISSUE))


def _with_issue(ir, *, ignored=False):
    ir.async_create_issue(None, DOMAIN, ISSUE, translation_key="existing")
    ir.issues[(DOMAIN, ISSUE)].ignored = ignored


# --- raise -------------------------------------------------------------

def test_three_full_days_in_use_raise_the_notice(ir):
    issue = _check(ir, _setup(_log(HEATED, [0.3] * 24, [0.1] * 24)))
    assert issue.translation_key == "off_unit_in_use"
    assert issue.is_fixable is True
    assert issue.severity == "warning"
    assert issue.data == {"entry_id": ENTRY, "entity_id": UNIT}
    assert issue.translation_placeholders == {
        "name": "Huset",
        "sensor": f"Panelovn ({UNIT})",
        "kwh": "7.2",
        "first_day": "2026-12-07",
        "last_day": "2026-12-09",
    }


@pytest.mark.parametrize("day, raised", [
    ([0.05] * 4 + [0.0] * 20, True),   # exactly both limits
    ([0.05] * 3 + [0.0] * 21, False),  # below the daily limit
    ([0.049] * 24, False),             # every hour below the hourly limit
    ([0.02] * 24, False),              # 20 W standby, 0.48 kWh a day
    ([0.02] * 23 + [0.25], True),      # short use on top of standby
])
def test_limits(ir, day, raised):
    assert bool(_check(ir, _setup(_log(day, day, day)))) is raised


def test_two_days_are_not_enough(ir):
    assert _check(ir, _setup(_log(HEATED, HEATED))) is None
    assert _check(ir, _setup(_log(IDLE, HEATED, HEATED))) is None


def test_today_does_not_count(ir):
    """Not even when 23 of its hours are logged."""
    log = _log(HEATED, HEATED) + _day(0, HEATED[:23])
    assert _check(ir, _setup(log)) is None
    assert _check(ir, _setup(log + _day(0)[23:]), today=TODAY + timedelta(days=1))


def test_only_the_latest_days_count(ir):
    """An old stretch says nothing about the unit now."""
    log = _log(HEATED, HEATED, HEATED)
    assert _check(ir, _setup(log), today=TODAY + timedelta(days=1)) is None


@pytest.mark.parametrize("other_mode", [MODE_HEATING, MODE_GUEST_HEATING, MODE_DHW])
def test_a_day_with_another_mode_breaks_the_streak(ir, other_mode):
    log = _log(HEATED, HEATED, HEATED)
    log[30:31] = _day(2, mode=other_mode)[6:7]
    assert _check(ir, _setup(log)) is None


@pytest.mark.parametrize("hours, raised", [(21, False), (22, True)])
def test_a_day_with_missing_hours_breaks_the_streak(ir, hours, raised):
    assert bool(_check(ir, _setup(_log(HEATED, HEATED[:hours], HEATED)))) is raised


@pytest.mark.parametrize("change, hours", [(date(2026, 10, 25), 25), (date(2026, 3, 29), 23)])
def test_days_with_a_clock_change_are_full_days(ir, change, hours):
    oslo, today = ZoneInfo("Europe/Oslo"), change + timedelta(days=2)
    log = [
        entry
        for ago, count in ((3, 24), (2, hours), (1, 24))
        for entry in _day(ago, [0.5] * count, today=today, tz=oslo)
    ]
    assert {e["timestamp"][:10] for e in log[24:24 + hours]} == {change.isoformat()}
    issue = _check(ir, _setup(log), today=today)
    assert issue.translation_placeholders["kwh"] == f"{0.5 * (48 + hours) / 3:.1f}"


@pytest.mark.parametrize("mode", [MODE_HEATING, MODE_COOLING, MODE_DHW, MODE_GUEST_HEATING])
def test_a_unit_in_another_mode_is_never_raised(ir, mode):
    assert _check(ir, _setup(_log(HEATED, HEATED, HEATED), mode=mode)) is None


# --- hold and clear ----------------------------------------------------

@pytest.mark.parametrize("log", [
    _log(HEATED, HEATED, IDLE),
    _log(HEATED, IDLE, IDLE),
    _log(IDLE, IDLE, IDLE[:21]),
    [],
], ids=["one idle day", "two idle days", "short day", "empty log"])
def test_in_between_states_leave_the_issue_alone(ir, log):
    _with_issue(ir)
    assert _check(ir, _setup(log)).translation_key == "existing"
    ir.issues.clear()
    assert _check(ir, _setup(log)) is None


def test_three_idle_days_clear(ir):
    _with_issue(ir)
    assert _check(ir, _setup(_log(IDLE, [0.02] * 24, IDLE))) is None


def test_another_mode_clears_at_once(ir):
    _with_issue(ir)
    assert _check(ir, _setup(_log(HEATED, HEATED, HEATED), mode=MODE_HEATING)) is None


def test_ignored_notice_is_not_deleted_while_the_use_goes_on(ir):
    """Home Assistant keeps "ignored" when an issue is registered again."""
    _with_issue(ir, ignored=True)
    coordinator = _setup(_log(HEATED, HEATED, HEATED))
    with patch.object(ir, "async_delete_issue") as delete, patch.object(ir, "async_create_issue"):
        assert _check(ir, coordinator).ignored is True
        coordinator._hourly_log += _day(0, IDLE)
        assert _check(ir, coordinator, today=TODAY + timedelta(days=1)).ignored is True
    delete.assert_not_called()


def test_nothing_happens_before_home_assistant_runs(ir):
    coordinator = _setup(_log(HEATED, HEATED, HEATED))
    coordinator.hass.is_running = False
    assert _check(ir, coordinator) is None
    _with_issue(ir)
    coordinator._hourly_log = _log(IDLE, IDLE, IDLE)
    assert _check(ir, coordinator).translation_key == "existing"


def test_a_failure_stays_inside_and_with_its_unit(ir):
    coordinator = _setup(_log(HEATED, HEATED, HEATED))
    coordinator.energy_sensors = ["sensor.broken", UNIT]
    coordinator.get_unit_mode = lambda eid: 1 / 0 if eid == "sensor.broken" else MODE_OFF
    assert _check(ir, coordinator)
    coordinator._hourly_log = [{"timestamp": None}]
    assert _check(ir, coordinator)


async def test_only_a_removed_sensor_or_entry_deletes_issues(ir, hass):
    """Unloading must not: a deleted issue has forgotten that it was ignored."""
    others = {
        (DOMAIN, f"off_unit_in_use_entry2_{UNIT}"),
        (DOMAIN, f"dni_dhi_outage_4d_active_{ENTRY}"),
    }
    ours = {
        (DOMAIN, f"{kind}_{ENTRY}_{eid}")
        for kind in ("off_unit_in_use", "energy_sensor_lost")
        for eid in (UNIT, OTHER)
    }
    for domain, issue_id in ours | others:
        ir.async_create_issue(None, domain, issue_id)

    entry = SimpleNamespace(entry_id=ENTRY)
    hass.data = {DOMAIN: {ENTRY: SimpleNamespace(
        _async_save_data=AsyncMock(), _archive=SimpleNamespace(lock=asyncio.Lock()),
    )}}
    hass.config_entries.async_unload_platforms = AsyncMock(return_value=True)
    assert await async_unload_entry(hass, entry)
    assert ours <= set(ir.issues)

    # As at setup, after the sensor was removed or renamed.
    repairs.async_delete_sensor_issues(hass, ENTRY, keep=[OTHER])
    assert ours & set(ir.issues) == {key for key in ours if key[1].endswith(OTHER)}

    await async_remove_entry(hass, entry)
    assert set(ir.issues) == others


async def test_a_replaced_sensor_keeps_its_streak(ir, hass):
    """The log is renamed with the unit, so the notice comes back under the new id."""
    coordinator = _coordinator(hass)
    coordinator.entry.entry_id = ENTRY
    coordinator._hourly_log = _log(HEATED, HEATED, HEATED)
    coordinator._unit_modes[UNIT] = MODE_OFF
    assert _check(ir, coordinator)

    assert await coordinator.async_replace_sensor_source(UNIT, NEW, same_meter=True)
    repairs.async_delete_sensor_issues(hass, ENTRY, keep=coordinator.energy_sensors)
    assert ir.issues == {}
    _check(ir, coordinator)
    assert set(ir.issues) == {(DOMAIN, f"off_unit_in_use_{ENTRY}_{NEW}")}


# --- fix flow ----------------------------------------------------------

async def _flow(ir, coordinator, *, issue=True):
    data = {"entry_id": ENTRY, "entity_id": UNIT}
    if issue:
        ir.async_create_issue(
            None, DOMAIN, ISSUE, translation_placeholders={"sensor": UNIT}, data=data
        )
    flow = await repairs.async_create_fix_flow(coordinator.hass, ISSUE, data)
    flow.hass = coordinator.hass
    flow.issue_id = ISSUE
    return flow


async def test_flow_opens_with_a_menu_that_explains(ir):
    flow = await _flow(ir, _setup([]))
    assert (await flow.async_step_init())["type"] == "menu"
    menu = flow.async_show_menu.call_args.kwargs
    assert menu["menu_options"] == ["set_heating", "set_cooling", "ignore"]
    assert all(hasattr(flow, f"async_step_{option}") for option in menu["menu_options"])
    assert menu["description_placeholders"] == {"sensor": UNIT}


@pytest.mark.parametrize("step, mode", [
    ("async_step_set_heating", MODE_HEATING),
    ("async_step_set_cooling", MODE_COOLING),
])
async def test_choosing_a_mode_sets_it(ir, step, mode):
    coordinator = _setup(_log(HEATED, HEATED, HEATED))
    flow = await _flow(ir, coordinator)
    assert (await getattr(flow, step)())["type"] == "create_entry"
    assert coordinator.get_unit_mode(UNIT) == mode
    assert _check(ir, coordinator) is None


async def test_ignore_keeps_the_issue(ir):
    """An abort: on any other result Home Assistant deletes the issue."""
    coordinator = _setup([])
    flow = await _flow(ir, coordinator)
    assert await flow.async_step_ignore() == {"type": "abort", "reason": "issue_ignored"}
    assert ir.issues[(DOMAIN, ISSUE)].ignored is True
    assert coordinator.get_unit_mode(UNIT) == MODE_OFF


async def test_ignore_after_the_notice_went_away(ir):
    flow = await _flow(ir, _setup([]), issue=False)
    assert (await flow.async_step_ignore())["reason"] == "already_resolved"


async def test_a_mode_set_meanwhile_is_not_overwritten(ir):
    coordinator = _setup([], mode=MODE_GUEST_HEATING)
    flow = await _flow(ir, coordinator)
    result = await flow.async_step_set_heating()
    assert result == {"type": "abort", "reason": "already_resolved"}
    assert coordinator.get_unit_mode(UNIT) == MODE_GUEST_HEATING


@pytest.mark.parametrize("break_it, reason", [
    (lambda c: c.hass.config_entries.async_get_entry.configure_mock(return_value=None), "entry_not_found"),
    (lambda c: c.hass.data[DOMAIN].clear(), "not_loaded"),
    (lambda c: c.energy_sensors.remove(UNIT), "already_resolved"),
])
async def test_setting_a_mode_aborts_when_there_is_no_unit(ir, break_it, reason):
    coordinator = _setup([])
    break_it(coordinator)
    flow = await _flow(ir, coordinator)
    assert await flow.async_step_set_cooling() == {"type": "abort", "reason": reason}
    assert coordinator.get_unit_mode(UNIT) == MODE_OFF


# --- wiring ------------------------------------------------------------

async def test_the_hour_that_completes_the_third_day_raises_the_notice(ir, hass):
    """Through the real hour boundary, which logs an Off unit's energy."""
    coordinator = _coordinator(hass)
    coordinator.entry.entry_id = ENTRY
    coordinator._hourly_log = _log(HEATED, HEATED, HEATED[:21])
    coordinator._unit_modes[UNIT] = MODE_OFF
    assert _check(ir, coordinator) is None

    _prime_hour(coordinator, aux=False, delta={UNIT: 0.4})
    start = datetime(2026, 12, 9, 23, tzinfo=timezone.utc)
    coordinator._collector.start_time = start
    now = start + timedelta(hours=1)
    with patch.object(repairs.dt_util, "now", return_value=now):
        await coordinator._process_hourly_data(now)

    assert coordinator._hourly_log[-1]["unit_breakdown"] == {UNIT: 0.4}
    assert coordinator._hourly_log[-1]["unit_modes"] == {UNIT: MODE_OFF}
    assert (DOMAIN, ISSUE) in ir.issues
