"""What the user sees of the hourly archive: the choice, the notices, the
diagnostics file and the texts (#1167)."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

sys.modules.setdefault("homeassistant.data_entry_flow", MagicMock())
sys.modules.setdefault("homeassistant.helpers.selector", MagicMock())


class _FakeConfigFlow:
    """Same harness as ``test_config_flow_retention_default``."""

    def __init_subclass__(cls, **kwargs):
        return None


import homeassistant.config_entries as _ce  # noqa: E402

_ce.ConfigFlow = _FakeConfigFlow

import voluptuous as vol  # noqa: E402  (MagicMock courtesy of conftest)

from custom_components.heating_analytics import (  # noqa: E402
    async_remove_entry,
    config_entry_diagnostics,
    config_flow,
    hourly_archive,
    repairs,
)
from custom_components.heating_analytics.config_flow import (  # noqa: E402
    HeatingAnalyticsConfigFlow,
)
from custom_components.heating_analytics.const import (  # noqa: E402
    CONF_HOURLY_LOG_ARCHIVE as ARCHIVE,
    CONF_HOURLY_LOG_RETENTION_DAYS as DAYS,
    DOMAIN,
)
from tests.archive_helpers import clock, make_coordinator, make_log, month_files  # noqa: E402
from tests.test_lost_sensor_repair import _Registry  # noqa: E402

BASICS = {
    config_flow.CONF_NAME: "Huset",
    "weather_entity": "weather.home",
    "energy_sensors": ["sensor.a"],
}


# --- The choice -------------------------------------------------------------

def _shown() -> str:
    """The choice the form was last rendered with."""
    return next(
        call.kwargs["default"]
        for call in reversed(vol.Optional.call_args_list)
        if call.args and call.args[0] == DAYS
    )


def _flow(entry_data=None):
    flow = HeatingAnalyticsConfigFlow()
    flow.hass = MagicMock()
    flow.hass.data = {}
    weather = SimpleNamespace(attributes={"temperature": 1.0, "wind_speed": 2.0})
    flow.hass.states.get.return_value = weather
    entry = SimpleNamespace(data=entry_data)
    flow.hass.config_entries.async_get_entry.return_value = entry
    flow.context = {"entry_id": "e1"}
    flow.async_show_form = MagicMock(side_effect=lambda **kw: kw)
    flow.async_create_entry = lambda title, data: data
    flow.async_update_reload_and_abort = lambda entry, data: data
    return flow


async def _set_up(choice=None) -> dict:
    """The setup wizard; ``None`` submits what the form shows."""
    flow = _flow()
    await flow.async_step_user(dict(BASICS))
    await flow.async_step_physics({"balance_point": 17.0})
    await flow.async_step_advanced({DAYS: choice or _shown()})
    return await flow.async_step_feature_config({})


async def _reconfigure(data: dict, choice=None) -> dict:
    flow = _flow(dict(data))
    await flow.async_step_reconfigure()
    await flow.async_step_reconfigure(dict(BASICS))
    await flow.async_step_reconfigure_physics({"balance_point": 17.0})
    await flow.async_step_reconfigure_advanced({DAYS: choice or _shown()})
    return await flow.async_step_reconfigure_feature_config({})


def _stored(data) -> tuple:
    # The type too: an older version does int() on it, and "180" is not 180.
    assert type(data[DAYS]) is int
    return data[DAYS], data.get(ARCHIVE, "absent")


async def test_new_install():
    assert _stored(await _set_up()) == (90, "absent")
    assert _stored(await _set_up("365")) == (365, "absent")
    assert _stored(await _set_up("archive")) == (180, True)


async def test_every_change_of_the_choice():
    data = await _set_up()
    for choice, stored in (
        ("365", (365, "absent")),   # never chosen: still no trace of the archive
        ("archive", (180, True)),
        ("archive", (180, True)),
        ("90", (90, False)),        # there may be files now
        ("180", (180, False)),
        ("archive", (180, True)),
        ("180", (180, False)),      # the very number that is kept beside Archive
    ):
        data = await _reconfigure(data, choice)
        assert _stored(data) == stored, choice


@pytest.mark.parametrize("choice", ["90", "180", "365", "archive"])
async def test_untouched_reconfigure_changes_nothing(choice):
    new = await _set_up(choice)
    assert _stored(await _reconfigure(new)) == _stored(new)
    for start in (new, await _set_up("archive")):
        before = await _reconfigure(start, choice)
        after = await _reconfigure(before)
        assert _shown() == choice
        assert after == before


@pytest.mark.parametrize("choice", ["180", "archive"])
async def test_steps_without_the_field_keep_the_choice(choice):
    before = await _reconfigure(await _set_up("archive"), choice)
    flow = _flow()
    flow._flow_data = dict(before)
    assert _stored(flow._build_final_data({})) == _stored(before)


async def test_form_shown_again_keeps_what_was_just_chosen():
    """A sensor in two heat-source lists re-shows the page with an error."""
    lists = [f for f in config_flow.HEAT_SOURCE_FORM_FIELDS][:2]
    data = await _set_up("archive")
    for choice in ("90", "archive"):
        flow = _flow(dict(data))
        await flow.async_step_reconfigure()
        form = await flow.async_step_reconfigure_advanced(
            {DAYS: choice, **{field: ["sensor.a"] for field in lists}}
        )
        assert form["errors"] == {"base": "heat_source_conflict"}
        assert _shown() == choice


async def test_options_have_a_text_in_every_language():
    select = MagicMock()
    with patch.object(config_flow.selector, "SelectSelectorConfig", select):
        _flow()._schema_advanced(None, {})
    config = next(c.kwargs for c in select.call_args_list if "translation_key" in c.kwargs)
    assert config["options"] == ["90", "180", "365", "archive"]

    folder = Path(config_flow.__file__).parent / "translations"
    for path in folder.glob("*.json"):
        texts = json.loads(path.read_text(encoding="utf-8"))
        options = texts["selector"][config["translation_key"]]["options"]
        assert list(options) == config["options"], path.name
        steps = texts["config"]["step"]
        helps = {steps[s]["data_description"][DAYS] for s in ("advanced", "reconfigure_advanced")}
        assert len(helps) == 1 and options["archive"] in helps.pop(), path.name


# --- Notices ----------------------------------------------------------------

@pytest.fixture(scope="module")
def year():
    return make_log(200)


@pytest.fixture
def ir():
    with patch.object(repairs, "ir", _Registry()) as registry:
        yield registry


@pytest.fixture
def minutes():
    """The clock the notices use, moved by the test."""
    now = [0.0]
    with patch("time.monotonic", lambda: now[0] * 60):
        yield lambda value: now.__setitem__(0, value)


def _make(hass, tmp_path, log, **kwargs):
    coord = make_coordinator(hass, tmp_path, copy.deepcopy(log), **kwargs)
    coord.entry.title, coord.entry.entry_id = "Huset", "e1"
    coord._archive._entry_id = "e1"
    return coord


@pytest.fixture
def coord(hass, tmp_path, year, ir, minutes):
    with clock():
        yield _make(hass, tmp_path, year)


def _full_disk():
    return patch.object(
        hourly_archive.os, "replace",
        side_effect=OSError(28, "No space left on device", "/home/anna/x"),
    )


def _notice(ir, kind):
    return ir.issues.get((DOMAIN, f"{kind}_e1"))


async def test_one_failed_attempt_is_no_alarm(coord, ir, minutes):
    with _full_disk():
        await coord.async_trim_hourly_log()
        minutes(1)
        await coord.async_trim_hourly_log()  # an import, right after the hour
    assert not ir.issues
    minutes(60)
    await coord.async_trim_hourly_log()
    assert not ir.issues
    assert month_files(coord)


async def test_lasting_write_error_raises_a_notice_until_it_works(coord, ir, minutes, year):
    with _full_disk():
        await coord.async_trim_hourly_log()
        minutes(60)
        await coord.async_trim_hourly_log()
    issue = _notice(ir, "archive_write_failed")
    assert issue.is_fixable is False  # or Home Assistant shows no Ignore button
    assert issue.translation_key == "archive_write_failed"
    assert issue.translation_placeholders["name"] == "Huset"
    assert issue.translation_placeholders["folder"] == ".storage/heating_analytics_archive_e1"
    assert "No space left" in issue.translation_placeholders["error"]
    assert coord._hourly_log == year

    minutes(120)
    await coord.async_trim_hourly_log()
    assert not ir.issues


async def _damage(coord) -> tuple[str, str]:
    await coord.async_trim_hourly_log()
    name, path = next(iter(month_files(coord).items()))
    Path(path).rename(path + ".good")
    Path(path).write_bytes(b"garbage")
    return name, path


async def _read(coord):
    return await coord.async_on_full_log(lambda: len(coord._hourly_log))


async def test_unreadable_file_is_named_until_it_is_back(coord, ir, year):
    name, path = await _damage(coord)
    assert await _read(coord) < len(year)
    issue = _notice(ir, "archive_unreadable")
    assert issue.is_fixable is False
    assert issue.translation_placeholders == {
        "name": "Huset", "folder": ".storage/heating_analytics_archive_e1",
        "files": f"- `{name}`",
    }

    Path(path + ".good").replace(path)
    assert await _read(coord) == len(year)
    assert not ir.issues


async def test_file_taken_away_is_no_longer_named(coord, ir):
    _name, path = await _damage(coord)
    await _read(coord)
    assert ir.issues
    Path(path).unlink()
    await _read(coord)
    assert not ir.issues
    assert not coord._archive.unreadable


@pytest.mark.parametrize("damaged", ["2026-07.1.jsonl.gz", "edit.1.json"])
@pytest.mark.parametrize("then", ["still", "put back", "deleted"])
async def test_named_files_are_looked_at_again_at_startup(coord, ir, hass, tmp_path, damaged, then):
    """What the notice asks for works, and an "ignore" lives until it is done."""
    await coord.async_trim_hourly_log()
    async with coord._archive.lock:
        await coord._archive.async_add_rename("sensor.x", "sensor.y", "2026-12-26T08:00:00+01:00")
    path = Path(coord._archive.directory, damaged)
    good = path.read_bytes()
    path.write_bytes(b"garbage")
    await _read(coord)
    issue = _notice(ir, "archive_unreadable")
    assert issue.is_persistent is True and issue.data == {"files": damaged}

    if then == "put back":
        path.write_bytes(good)
    elif then == "deleted":
        path.unlink()
    again = _make(hass, tmp_path, copy.deepcopy(coord._hourly_log))
    await again._async_align_log_with_archive()
    # A deleted note of a replacement is still missing: old hours need it.
    gone = then == "put back" or (then == "deleted" and damaged[:4] != "edit")
    assert (_notice(ir, "archive_unreadable") is None) is gone
    assert again._archive.unreadable == (set() if gone else {damaged})


async def test_write_notice_outlives_a_reload_while_the_disk_is_full(
    coord, ir, minutes, hass, tmp_path, year
):
    with _full_disk():
        await coord.async_trim_hourly_log()
        minutes(60)
        await coord.async_trim_hourly_log()
        again = _make(hass, tmp_path, year)
        hass.data = {DOMAIN: {"e1": again}}
        await again._async_align_log_with_archive()
    assert _notice(ir, "archive_write_failed")


async def test_choosing_a_number_of_days_clears_outdated_notices(coord, ir, hass, tmp_path, year):
    for kind in ("archive_write_failed", "archive_unreadable"):
        ir.async_create_issue(hass, DOMAIN, f"{kind}_e1", data={"files": "x"})
    other = (DOMAIN, "archive_unreadable_e2")
    ir.async_create_issue(hass, *other)
    given_up = _make(hass, tmp_path, year[-90 * 24:], archive=False, retention=90)
    await given_up._async_align_log_with_archive()
    assert set(ir.issues) == {other}


async def test_removed_entry_takes_its_notices_along(ir, hass):
    hass.data = {}
    for kind in ("archive_write_failed", "archive_unreadable"):
        for entry_id in ("e1", "e2"):
            ir.async_create_issue(hass, DOMAIN, f"{kind}_{entry_id}")
    await async_remove_entry(hass, SimpleNamespace(entry_id="e1"))
    assert {issue_id[-2:] for _domain, issue_id in ir.issues} == {"e2"}


async def test_a_broken_check_does_not_reach_the_caller(coord):
    with patch.object(repairs, "ir", MagicMock(async_delete_issue=MagicMock(side_effect=RuntimeError))):
        await coord.async_trim_hourly_log()
    assert month_files(coord)


async def test_never_chosen_does_nothing(hass, tmp_path, year):
    coord = _make(hass, tmp_path, year[-24:], archive=None)
    with patch.object(repairs, "ir") as ir:
        repairs.async_check_archive(hass, coord)
    assert not ir.mock_calls


async def test_giving_up_the_archive_with_a_full_disk_deletes_nothing(coord, hass, tmp_path, year):
    """The hours the archive should have taken over wait in the log."""
    with _full_disk():
        back = _make(hass, tmp_path, year, archive=False, retention=90)
        await back._async_align_log_with_archive()
        await back.async_trim_hourly_log()
        assert back._hourly_log == year
    await back.async_trim_hourly_log()
    assert back._hourly_log == year[-90 * 24:]
    archived = await back._archive.async_read()
    assert list(archived.values()) == year[:-90 * 24]


# --- Diagnostics file -------------------------------------------------------

async def _download(hass, coord):
    hass.data = {DOMAIN: {"e1": coord}}
    return await config_entry_diagnostics.async_get_config_entry_diagnostics(hass, coord.entry)


async def test_diagnostics_with_archive(coord, hass):
    await coord.async_trim_hourly_log()
    files = month_files(coord)
    result = await _download(hass, coord)
    section = result["hourly_archive"]
    assert result["config"][ARCHIVE] is True
    assert (section["chosen"], section["files"]) == (True, len(files))
    assert section["write_error"] is None and section["bytes"] > 0


async def test_diagnostics_tells_the_error_but_not_the_path(coord, hass):
    with _full_disk():
        await coord.async_trim_hourly_log()
    error = (await _download(hass, coord))["hourly_archive"]["write_error"]
    assert "anna" in coord._archive.write_error
    assert "No space left on device" in error and "anna" not in error


async def test_diagnostics_without_archive_does_no_file_work(hass, tmp_path, year):
    coord = _make(hass, tmp_path, year[-24:], archive=None)
    coord._archive.async_summary = AsyncMock(side_effect=AssertionError("file work"))
    assert "hourly_archive" not in await _download(hass, coord)


async def test_diagnostics_survive_a_broken_archive(coord, hass):
    coord._archive.async_summary = AsyncMock(side_effect=PermissionError("/home/anna"))
    result = await _download(hass, coord)
    assert result["hourly_archive"] == {"error": "PermissionError"}
    assert "daily_history" in result
