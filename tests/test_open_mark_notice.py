"""The repair notice for a wrong-readings mark that is still open."""
# ruff: noqa: F811 - the fixtures are imported
from __future__ import annotations

from datetime import datetime, timedelta
from unittest.mock import patch

import pytest

from custom_components.heating_analytics import invalid_periods as ip
from custom_components.heating_analytics import repairs
from custom_components.heating_analytics.const import DOMAIN
from tests.archive_helpers import NOW, OSLO
from tests.test_archive_services import _clock, house, installs  # noqa: F401
from tests.test_lost_sensor_repair import _Registry
from tests.test_storage_backup_round_trip import AC, HEATER

START = datetime(2026, 11, 1, tzinfo=OSLO)
DAY = timedelta(days=1)


@pytest.fixture(autouse=True)
def local_time():
    from homeassistant.util import dt as dt_util
    with patch.object(dt_util, "as_local", lambda d: d.astimezone(OSLO)), \
            patch.object(dt_util, "parse_datetime", datetime.fromisoformat):
        yield


@pytest.fixture
def ir():
    with patch.object(repairs, "ir", _Registry()) as registry, patch.object(repairs, "er") as er:
        er.async_get.return_value.async_get.return_value = None
        yield registry


@pytest.fixture
def coord(installs):
    coordinator = installs.long
    coordinator.hass.is_running = True
    coordinator.hass.states.get = lambda eid: None
    return coordinator


def _check(ir, coord, now, unit=HEATER):
    with _clock(now):
        repairs.async_check_open_marks(coord.hass, coord)
    return ir.issues.get((DOMAIN, f"invalid_mark_open_{coord.entry.entry_id}_{unit}"))


async def test_raised_two_weeks_after_the_mark_was_made_not_after_its_start(ir, coord):
    with _clock(NOW):  # two months after the readings went wrong
        await coord.async_mark_invalid_period(HEATER, START, None, None)
    assert not _check(ir, coord, NOW + 14 * DAY - timedelta(seconds=1))
    issue = _check(ir, coord, NOW + 14 * DAY)
    assert (issue.translation_key, issue.is_fixable) == ("invalid_mark_open", False)
    assert issue.translation_placeholders["since"] == "2026-11-01 00:00"
    assert HEATER in issue.translation_placeholders["sensor"]
    assert not _check(ir, coord, NOW + 14 * DAY, unit=AC)


async def test_ending_the_mark_clears_the_notice_at_once_and_the_ignore_with_it(ir, coord):
    with _clock(NOW):
        await coord.async_mark_invalid_period(HEATER, START, None, None)
    later = NOW + 20 * DAY
    _check(ir, coord, later).ignored = True
    assert _check(ir, coord, later)
    with _clock(later):
        await coord.async_remove_invalid_period(HEATER, NOW + 5 * DAY, None)
        assert ir.issues == {}
        # A new fault, in the same hour, is a mark of its own.
        await coord.async_mark_invalid_period(HEATER, later, None, None)
    assert not _check(ir, coord, later + 13 * DAY)
    assert _check(ir, coord, later + 14 * DAY).ignored is False


async def test_a_mark_with_an_end_is_not_reported(ir, coord):
    with _clock(NOW):
        await coord.async_mark_invalid_period(HEATER, START, START + DAY, None)
    _check(ir, coord, NOW + 100 * DAY)
    assert ir.issues == {}


async def test_an_open_mark_on_a_removed_sensor_is_reported_until_it_ends(ir, coord):
    """It still pauses the house, and the sensor's own checks no longer run."""
    with _clock(NOW):
        await coord.async_mark_invalid_period(HEATER, START, None, None)
    coord.energy_sensors = [AC]
    later = NOW + 14 * DAY
    assert ip.invalid_units_at(coord, later)
    assert _check(ir, coord, later)
    with _clock(later):  # the setup after the reconfiguration
        repairs.async_delete_sensor_issues(coord.hass, coord.entry.entry_id, keep=[AC])
        assert ir.issues
        await coord.async_remove_invalid_period(HEATER, NOW, None)
    assert ir.issues == {}


def test_cutting_a_mark_keeps_when_it_was_made():
    with _clock(NOW):
        marks = ip.with_mark([], HEATER, START, None, None)
    with _clock(NOW + 10 * DAY):
        marks = ip.without(marks, HEATER, START + DAY, START + 2 * DAY)
    assert len(marks) == 2
    assert {ip.timestamp_instant(m["marked_at"]) for m in marks} == {NOW}
    # Stored before the time was recorded: counted from its start.
    assert ip.periods_from([{"entity_id": HEATER, "start": START.isoformat()}])[0]["marked_at"] is None


def test_an_old_mark_without_the_time_counts_from_its_start(ir, coord):
    coord._invalid_periods = ip.periods_from([{"entity_id": HEATER, "start": START.isoformat()}])
    assert not _check(ir, coord, START + 13 * DAY)
    assert _check(ir, coord, START + 14 * DAY)


async def test_renamed_with_the_sensor_and_gone_with_the_entry(ir, coord):
    with _clock(NOW):
        await coord.async_mark_invalid_period(HEATER, START, None, None)
    later, entry_id = NOW + 14 * DAY, coord.entry.entry_id
    assert _check(ir, coord, later)
    other_entry = (DOMAIN, f"invalid_mark_open_other_{HEATER}")
    ir.async_create_issue(None, *other_entry)
    coord.hass.config_entries.async_update_entry = lambda entry, data: None
    coord.hass.data = {DOMAIN: {entry_id: coord}}
    with _clock(later):
        coord._replace_sensor_in_state(HEATER, "sensor.new", True)
        repairs.async_delete_sensor_issues(coord.hass, entry_id, keep=["sensor.new"])
    assert set(ir.issues) == {other_entry, (DOMAIN, f"invalid_mark_open_{entry_id}_sensor.new")}
    repairs.async_delete_sensor_issues(coord.hass, entry_id)
    assert set(ir.issues) == {other_entry}
