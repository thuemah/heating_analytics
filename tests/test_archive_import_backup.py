"""CSV import / export and backup / restore with the hourly archive (#1167).

Every test compares the whole log with the whole expected log: an hour that
is lost, doubled or changed shows up as a difference.
"""
from __future__ import annotations

import asyncio
import base64
import csv
import gzip
import json
import os
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from zoneinfo import ZoneInfo

import orjson
import pytest

from custom_components.heating_analytics.helpers import log_entry_instant
from custom_components.heating_analytics.hourly_archive import ArchiveError, entry_month
from tests.archive_helpers import (
    NOW, OSLO, clock, hour_entry, make_coordinator, make_log, month_files,
)
from tests.conftest import MockHomeAssistantError, side_effect_parse_datetime
from tests.test_storage_backup_round_trip import AC, HEATER

NEW, OTHER = "sensor.new_heater", "sensor.other"
OS_REPLACE = "custom_components.heating_analytics.hourly_archive.os.replace"
MAPPING = {"timestamp": "t", "temperature": "temp", "energy": "kwh"}


@pytest.fixture(scope="module")
def log():
    return make_log(160)


@pytest.fixture(autouse=True)
def oslo():
    def as_local(moment):
        return moment.replace(tzinfo=OSLO) if moment.tzinfo is None else moment.astimezone(OSLO)

    # Plain functions: they are called a million times here, and a mock
    # keeps a record of every call.
    dt_util = "custom_components.heating_analytics.storage.dt_util"
    with (
        clock(),
        patch(f"{dt_util}.as_local", as_local),
        patch(f"{dt_util}.parse_datetime", side_effect_parse_datetime),
    ):
        yield


@pytest.fixture
def machine(hass, tmp_path):
    """Make coordinators, each with a storage folder of its own."""
    def make(entries, name="here", **choice):
        coord = make_coordinator(hass, tmp_path / name, _copy(entries), **choice)
        coord.storage._validate_external_path = str
        # The coordinators share one ``hass``; the folder must be their own.
        coord._archive._hass = SimpleNamespace(
            async_add_executor_job=hass.async_add_executor_job,
            config=SimpleNamespace(path=lambda *parts: os.path.join(str(tmp_path / name), *parts)),
        )
        return coord
    return make


async def _all(coord) -> list[dict]:
    """Every hour there is, after checking that none is there twice.

    An hour can be both archived and live, but only as the same hour.
    """
    archived = list(coord._archive.iter_sync())
    live = {log_entry_instant(e): e for e in coord._hourly_log}
    assert len(dict(archived)) == len(archived)
    assert len(live) == len(coord._hourly_log)
    assert all(live.get(instant, entry) == entry for instant, entry in archived)
    return await coord.async_on_full_log(lambda: list(coord._hourly_log), 1000)


def _copy(data):
    return orjson.loads(orjson.dumps(data))


def _bytes(coord) -> dict[str, bytes]:
    files = {}
    for name, path in month_files(coord).items():
        with open(path, "rb") as f:
            files[name] = f.read()
    return files


def _renamed(entries, old, new) -> list[dict]:
    """``entries`` after a sensor replacement, by plain text."""
    return orjson.loads(orjson.dumps(entries).replace(old.encode(), new.encode()))


async def _replace(coord, old, new, minutes=0):
    states = MagicMock(get=lambda eid: SimpleNamespace(state="1.0", name=eid, attributes={}))
    with patch.object(coord.hass, "states", states), clock(NOW + timedelta(minutes=minutes)):
        assert await coord.async_replace_sensor_source(old, new)


def _while_reading(coord, name, change):
    """Run ``change`` on the event loop once, while a worker is in ``name``."""
    loop, real, done = asyncio.get_running_loop(), getattr(coord._archive, name), []

    def hooked(*args, **kwargs):
        if not done:
            done.append(asyncio.run_coroutine_threadsafe(change(), loop))
            done[0].result(timeout=10)
        return real(*args, **kwargs)

    return patch.object(coord._archive, name, hooked)


# --- CSV import -------------------------------------------------------------

def _csv(path, entries, *columns):
    columns = columns or ("temp", "kwh")
    values = {"temp": lambda e: e["temp"], "kwh": lambda e: e["actual_kwh"], "dni": lambda e: e["hour"] * 10}
    rows = [",".join(["t", *columns])]
    rows += [",".join([e["timestamp"], *(str(values[c](e)) for c in columns)]) for e in entries]
    path.write_text("\n".join(rows))
    return str(path)


async def _import(coord, path, entries, update_model=False):
    await coord.import_csv_data(_csv(path, entries), MAPPING, update_model)


def _key(entry) -> tuple:
    return entry["timestamp"], entry["temp"], entry["actual_kwh"], bool(entry.get("unit_breakdown"))


async def test_old_imported_hours_are_archived_and_never_replace_any(machine, tmp_path, log):
    """The CSV starts long before the log and covers all of it, gaps included."""
    old = make_log(300)
    missing = slice(700, 800)  # in months already archived
    logged = log[: missing.start] + log[missing.stop:]
    coord = machine(logged)
    await coord.async_trim_hourly_log()
    files = _bytes(coord)
    rows = [{**e, "temp": 1.0, "actual_kwh": 0.5} for e in old]

    await _import(coord, tmp_path / "h.csv", rows)

    here = {e["timestamp"] for e in logged}
    expected = [
        next(own) if e["timestamp"] in here else e
        for own in [iter(logged)] for e in rows
    ]
    assert list(map(_key, await _all(coord))) == [
        (e["timestamp"], e["temp"], e["actual_kwh"], e["timestamp"] in here) for e in expected
    ]
    assert [e for e in await _all(coord) if e["timestamp"] in here] == logged
    assert min(map(entry_month, coord._hourly_log)) == "2026-09"
    assert {n: c for n, c in _bytes(coord).items() if n in files} == files

    # Every day is complete in the daily history, also the partly archived ones.
    for day in ("2026-04-15", old[0]["timestamp"][:10], *{e["timestamp"][:10] for e in log[missing]}):
        hours = [e for e in expected if e["timestamp"].startswith(day)]
        stored = coord._daily_history[day]
        assert sum(filter(None, stored["hourly_vectors"]["hours"])) == len(hours)
        assert stored["kwh"] == pytest.approx(sum(e["actual_kwh"] for e in hours), abs=0.01)

    files = _bytes(coord)
    await _import(coord, tmp_path / "h.csv", rows)
    assert _bytes(coord) == files  # nothing is new the second time


@pytest.mark.parametrize("daily", [False, True])
async def test_import_learns_what_a_365_day_install_learns(machine, tmp_path, log, daily):
    gap = slice(700, 1300)
    learned = []
    for choice in ({"archive": None, "retention": 365}, {}):
        coord = machine(log[: gap.start] + log[gap.stop:], str(choice), **choice)
        coord.daily_learning_mode = daily
        coord._apply_strategies_to_global_model = MagicMock()
        await coord.async_trim_hourly_log()
        await _import(coord, tmp_path / "h.csv", log[gap], update_model=True)
        learned.append((
            coord._correlation_data, coord._learned_u_coefficient,
            coord._apply_strategies_to_global_model.mock_calls,
            [(e["temp_key"], e["inertia_temp"]) for e in await _all(coord)],
        ))
    assert learned[0] == learned[1]
    assert learned[0][1] if daily else learned[0][0]


async def test_import_while_a_month_moves_and_hours_and_sensors_change(machine, tmp_path, log):
    coord = machine(log[:1000] + log[1100:])
    extra = hour_entry(NOW.replace(minute=0))

    async def change():
        coord._hourly_log.append(_copy(extra))
        await coord.async_trim_hourly_log()
        await _replace(coord, HEATER, NEW)

    with _while_reading(coord, "iter_sync", change):
        await _import(coord, tmp_path / "h.csv", log)
    everything = await _all(coord)
    assert [e["timestamp"] for e in everything] == [e["timestamp"] for e in [*log, extra]]
    own = [e for e in everything if "unit_breakdown" in e]
    assert own == _renamed(log[:1000] + log[1100:] + [extra], HEATER, NEW)


async def test_imported_row_twice_is_one_hour(machine, tmp_path, log):
    coord = machine(log[200:-200])
    rows = log[:200] + log[-200:]
    await _import(coord, tmp_path / "h.csv", sorted(rows * 2, key=lambda e: e["timestamp"]))
    assert len(await _all(coord)) == len(log)


async def test_month_moves_after_the_archive_was_searched(machine, tmp_path, log):
    """The imported hours are in the log when it is looked up, archived later."""
    coord, tasks = machine(log), []
    real = coord._archive.async_days

    async def slow(days):
        tasks.append(asyncio.create_task(coord.async_trim_hourly_log()))
        await asyncio.sleep(0.2)
        return await real(days)

    with patch.object(coord._archive, "async_days", slow):
        await _import(coord, tmp_path / "h.csv", log)
    await tasks[0]
    assert month_files(coord)
    assert await _all(coord) == log


async def test_full_disk_during_import_loses_nothing(machine, tmp_path, log):
    coord = machine(log[2000:])
    with patch(OS_REPLACE, side_effect=OSError(28, "No space left on device")):
        await _import(coord, tmp_path / "h.csv", log[:2000])
    assert len(coord._hourly_log) == len(log)
    await coord.async_trim_hourly_log()
    assert list(map(_key, await _all(coord))) == [
        (*_key(e)[:3], n >= 2000) for n, e in enumerate(log)
    ]


async def test_weather_import_reaches_archived_hours(machine, tmp_path, log):
    """Same hours as on a 365-day install, and the old files stay as they are."""
    path = _csv(tmp_path / "w.csv", [{**e, "temp": 3.0} for e in log[300:-300]], "temp", "dni")
    mapping = {"timestamp": "t", "temperature": "temp", "direct_normal_irradiance": "dni"}
    reference = machine(log, "reference", archive=None, retention=365)
    await reference.import_csv_data(path, mapping)

    coord = machine(log)
    coord._backfill_daily_from_hourly()
    days = _copy(coord._daily_history)
    await coord.async_trim_hourly_log()
    files = _bytes(coord)
    await coord.import_csv_data(path, mapping)

    assert await _all(coord) == reference._hourly_log != log
    after = _bytes(coord)
    assert {n: after[n] for n in files} == files
    # An archived day's summary: weather patched, energy and units kept.
    day = coord._daily_history["2026-08-10"]
    assert day["temp"] == 3.0 and day["hourly_vectors"]["temp"] == [3.0] * 24
    assert day["unit_breakdown"] == days["2026-08-10"]["unit_breakdown"]

    await coord.import_csv_data(path, mapping)
    assert _bytes(coord) == after


async def test_weather_import_on_a_partly_archived_day(machine, tmp_path, log):
    """The rule, not the exception: a month in UTC begins at 02:00 in Oslo."""
    coord = machine(log)
    coord._backfill_daily_from_hourly()
    await coord.async_trim_hourly_log()
    assert coord._hourly_log[0]["timestamp"][:13] == "2026-09-01T02"
    day = "2026-09-01"
    path = _csv(tmp_path / "w.csv", [{**e, "temp": 3.0} for e in log if e["timestamp"][:10] == day], "temp")
    await coord.import_csv_data(path, {"timestamp": "t", "temperature": "temp"})
    assert coord._daily_history[day]["hourly_vectors"]["temp"] == [3.0] * 24
    assert coord._daily_history[day]["kwh"] == pytest.approx(
        sum(e["actual_kwh"] for e in log if e["timestamp"][:10] == day), abs=0.01
    )


async def test_weather_import_on_a_full_disk_says_so_and_changes_nothing(machine, tmp_path, log):
    coord = machine(log)
    await coord.async_trim_hourly_log()
    path = _csv(tmp_path / "w.csv", [{**e, "temp": 3.0} for e in log], "temp")
    with patch(OS_REPLACE, side_effect=OSError(28, "No space left on device")):
        with pytest.raises(MockHomeAssistantError, match="No space left"):
            await coord.import_csv_data(path, {"timestamp": "t", "temperature": "temp"})
    assert await _all(coord) == log


@pytest.mark.parametrize("retention", [90, 365])
async def test_import_without_archive_deletes_as_before(machine, tmp_path, log, retention):
    coord = machine(log[2000:], archive=None, retention=retention)
    await _import(coord, tmp_path / "h.csv", log[:2000])
    assert [e["timestamp"] for e in coord._hourly_log] == [e["timestamp"] for e in log[-retention * 24:]]
    assert log[30]["timestamp"][:10] in coord._daily_history
    assert not os.path.exists(tmp_path / "here")


@pytest.mark.parametrize("kwh", [0.05, 2.0])
async def test_startup_never_replaces_a_whole_day_with_part_of_it(machine, log, kwh):
    """At 0.05 kWh an hour the energy alone does not show that hours are missing."""
    hours = [{**e, "actual_kwh": kwh} for e in log if e["timestamp"].startswith("2026-11-10")]
    coord = machine(hours)
    coord._backfill_daily_from_hourly()
    whole = _copy(coord._daily_history)
    del coord._hourly_log[:14]
    coord._backfill_daily_from_hourly()
    assert coord._daily_history == whole


# --- CSV export -------------------------------------------------------------

async def _exported(coord, path) -> list[dict]:
    await coord.export_csv_data(str(path), "hourly")
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


async def test_export_has_every_hour_once_under_todays_ids(machine, tmp_path):
    log = make_log(450)
    reference = machine(log, "reference", archive=None, retention=1000)
    coord = machine(log)
    await coord.async_trim_hourly_log()
    coord._hourly_log[:0] = _copy(log[5000:5100])  # also in the archive
    for c in (reference, coord):
        await _replace(c, HEATER, NEW)
    coord._hourly_log[-1]["dni"] = reference._hourly_log[-1]["dni"] = 5.0  # a column of its own
    expected = await _exported(reference, tmp_path / "expected.csv")
    exported = await _exported(coord, tmp_path / "archive.csv")
    assert exported == expected
    assert [r["timestamp"] for r in exported] == [e["timestamp"] for e in log]
    assert [float(r["unit_0_actual"]) for r in exported] == [e["unit_breakdown"][HEATER] for e in log]


async def test_export_while_hours_and_sensors_change(machine, tmp_path, log):
    coord = machine(log)
    await coord.async_trim_hourly_log()
    tasks = []

    async def change():
        coord._hourly_log.append(hour_entry(NOW.replace(minute=0)))
        tasks.append(asyncio.create_task(_replace(coord, HEATER, NEW)))

    with _while_reading(coord, "iter_sync", change):
        exported = await _exported(coord, tmp_path / "h.csv")
    await tasks[0]
    assert [float(r["unit_0_actual"]) for r in exported] == [e["unit_breakdown"][HEATER] for e in log]
    assert NEW in coord.energy_sensors


# --- Backup and restore -----------------------------------------------------

async def _backup(coord, path, minutes=0) -> dict:
    with clock(NOW + timedelta(minutes=minutes)):
        await coord.async_backup_data(str(path))
    return json.loads(path.read_text())


async def test_a_new_machine_gets_everything_back(machine, tmp_path, log):
    source = machine(log, "source")
    await source.async_trim_hourly_log()
    await _replace(source, HEATER, NEW)
    await _replace(source, AC, HEATER, 1)  # the old id is used again
    later = 35 * 24 * 60
    with clock(NOW + timedelta(minutes=later)):
        await source.async_trim_hourly_log()  # files that have the new ids already
    expected = await _all(source)
    await _backup(source, tmp_path / "b.json", later)

    here = machine([])
    await here.async_restore_data(str(tmp_path / "b.json"))
    assert await _all(here) == expected
    assert expected == _renamed(_renamed(log, HEATER, NEW), AC, HEATER)
    assert here._daily_history == source._daily_history

    files = _bytes(here)
    await here.async_restore_data(str(tmp_path / "b.json"))
    assert _bytes(here) == files
    assert await _all(here) == expected


async def test_backup_while_a_month_moves(machine, tmp_path, log):
    """Taken between the copy of the archive and the copy of the log."""
    source, tasks = machine(log, "source"), []

    async def move():
        source._hourly_log.append(hour_entry(NOW.replace(minute=0)))
        tasks.append(asyncio.create_task(source.async_trim_hourly_log()))
        await asyncio.sleep(0.05)

    real = source._archive.async_backup

    async def slow():
        found = await real()
        await move()
        return found

    with patch.object(source._archive, "async_backup", slow):
        await _backup(source, tmp_path / "b.json")
    await tasks[0]
    assert month_files(source)
    here = machine([])
    await here.async_restore_data(str(tmp_path / "b.json"))
    assert await _all(here) == [*log, hour_entry(NOW.replace(minute=0))]


@pytest.mark.parametrize("retention", [90, 180, 365])
async def test_restored_on_an_install_without_the_choice(machine, tmp_path, retention):
    """It gets the hours inside its retention, and no files."""
    log = make_log(380)
    source = machine(log, "source")
    await source.async_trim_hourly_log()
    await _replace(source, HEATER, NEW)
    live = len(source._hourly_log)
    await _backup(source, tmp_path / "b.json", 1)
    here = machine([], archive=None, retention=retention)
    await here.async_restore_data(str(tmp_path / "b.json"))
    # 90 days: the log itself is longer.  The next hour trims it, as always.
    assert here._hourly_log == _renamed(log, HEATER, NEW)[-max(retention * 24, live):]
    await here.async_trim_hourly_log()
    assert here._hourly_log == _renamed(log, HEATER, NEW)[-retention * 24:]
    assert not os.path.exists(tmp_path / "here")


@pytest.mark.parametrize("retention", [90, 365])
async def test_restored_after_the_archive_was_given_up(machine, tmp_path, log, retention):
    source = machine(log, "source")
    await source.async_trim_hourly_log()
    await _backup(source, tmp_path / "b.json")
    here = machine([], archive=False, retention=retention)
    await here.async_restore_data(str(tmp_path / "b.json"))
    await here.async_trim_hourly_log()
    assert here._hourly_log == log[-retention * 24:]
    again = machine(here._hourly_log)
    await again._async_align_log_with_archive()
    assert await _all(again) == log


@pytest.mark.parametrize("with_files", [True, False])
@pytest.mark.parametrize("same_machine", [True, False])
async def test_backup_from_before_a_replacement(machine, tmp_path, log, with_files, same_machine):
    """Its files and its log carry the old id; the configuration the new one."""
    here = machine(log if with_files else log[-500:])
    if with_files:
        await here.async_trim_hourly_log()
    await _backup(here, tmp_path / "b.json")
    if not same_machine:
        here = machine(log[:10], "other")  # with a replacement of its own
        await here.async_trim_hourly_log()
        await _replace(here, AC, OTHER, -60)
        assert await _all(here) == _renamed(log[:10], AC, OTHER)
    await _replace(here, HEATER, NEW, 1)
    await here.async_restore_data(str(tmp_path / "b.json"))

    # The backup's AC is not the one replaced here before it was made.
    expected = _renamed(log if with_files else log[-500:], HEATER, NEW)
    if not with_files and not same_machine:
        expected = _renamed(_renamed(log[:10], AC, OTHER), HEATER, NEW) + expected
    assert await _all(here) == expected
    with clock(NOW + timedelta(days=100)):  # archived now, and for good
        await here.async_trim_hourly_log()
    assert await _all(here) == expected


async def test_backup_from_after_a_replacement_into_other_edits(machine, tmp_path, log):
    """The files' edit numbers count the source's list, not the one here."""
    source = machine(log, "source")
    await source.async_trim_hourly_log()
    await _replace(source, HEATER, NEW)
    await _backup(source, tmp_path / "b.json", 1)
    here = machine(log[:10])
    await here.async_trim_hourly_log()
    await _replace(here, AC, OTHER, -60)
    await here.async_restore_data(str(tmp_path / "b.json"))
    assert await _all(here) == _renamed(log, HEATER, NEW)


async def test_backup_does_not_say_when_it_was_made(machine, tmp_path, log):
    """Replaced after the newest hour, before the backup: already in its log."""
    here = machine(log)
    await here.async_trim_hourly_log()
    await _replace(here, HEATER, NEW)
    await _replace(here, AC, HEATER, 1)
    path = tmp_path / "b.json"
    backup = await _backup(here, path, 2)
    del backup["last_updated"]
    path.write_text(json.dumps(backup))
    await here.async_restore_data(str(path))
    assert await _all(here) == _renamed(_renamed(log, HEATER, NEW), AC, HEATER)


async def test_same_file_name_with_other_content(machine, tmp_path, log):
    """The hours become the backup's; the file that was here is not touched."""
    source = machine(log, "source")
    await source.async_trim_hourly_log()
    await _backup(source, tmp_path / "b.json")
    mine = [{**e, "temp": 42.0} for e in log[::3]]
    here = machine(mine)
    await here.async_trim_hourly_log()
    files = _bytes(here)
    names = set(files) & set(_bytes(source))
    assert names

    await here.async_restore_data(str(tmp_path / "b.json"))
    after = _bytes(here)
    assert {n: after[n] for n in files} == files
    assert await _all(here) == log
    await here.async_restore_data(str(tmp_path / "b.json"))
    assert _bytes(here) == after


def _newer(content: bytes) -> bytes:
    header, *lines = gzip.decompress(content).split(b"\n")
    return gzip.compress(b"\n".join([orjson.dumps({**orjson.loads(header), "format": 9}), *lines]))


@pytest.mark.parametrize("damage", [
    lambda text: text[:100] + "?" + text[101:],
    lambda text: text[: len(text) // 8 * 4],
    lambda text: None,
    lambda text: base64.b64encode(_newer(base64.b64decode(text))).decode(),
], ids=["not base64", "half", "not text", "newer"])
async def test_damaged_file_in_the_backup_costs_only_its_month(machine, tmp_path, log, damage):
    source = machine(log, "source")
    source._correlation_data["4"] = {"normal": 1.5}
    await source.async_trim_hourly_log()
    path = tmp_path / "b.json"
    backup = await _backup(source, path)
    files = backup["hourly_archive"]["files"]
    files["2026-07.1.jsonl.gz"] = damage(files["2026-07.1.jsonl.gz"])
    files["../evil.jsonl.gz"] = "AAAA"
    path.write_text(json.dumps(backup))
    here = machine([])
    await here.async_restore_data(str(path))
    assert here._correlation_data == {"4": {"normal": 1.5}}
    assert await _all(here) == [e for e in log if entry_month(e) != "2026-07"]


@pytest.mark.parametrize("archive", ["text", {"format": 9, "files": {}}, {"format": 1, "files": [], "edits": 3}])
async def test_unusable_archive_in_the_backup(machine, tmp_path, log, archive):
    source = machine(log[-100:], "source")
    path = tmp_path / "b.json"
    path.write_text(json.dumps({**await _backup(source, path), "hourly_archive": archive}))
    here = machine([])
    if archive == {"format": 1, "files": [], "edits": 3}:
        await here.async_restore_data(str(path))
    else:
        with pytest.raises(MockHomeAssistantError, match="cannot be read by this version"):
            await here.async_restore_data(str(path))
    assert await _all(here) == log[-100:]


async def test_full_disk_during_restore(machine, tmp_path, log):
    source = machine(log, "source")
    source._correlation_data["4"] = {"normal": 1.5}
    await source.async_trim_hourly_log()
    await _backup(source, tmp_path / "b.json")
    here = machine([])
    with patch(OS_REPLACE, side_effect=OSError(28, "No space left on device")):
        with pytest.raises(MockHomeAssistantError, match="No space left"):
            await here.async_restore_data(str(tmp_path / "b.json"))
    assert here._correlation_data == {"4": {"normal": 1.5}}  # the rest is restored
    assert here._hourly_log == source._hourly_log
    await here.async_restore_data(str(tmp_path / "b.json"))
    assert here._archive.write_error is None
    assert await _all(here) == log


async def test_old_backup_makes_the_log_long_until_it_is_archived(machine, tmp_path, log):
    """Made by an earlier version, on this install, with 365 days."""
    before = machine(log[:-1000], "before", archive=None, retention=365)
    assert "hourly_archive" not in await _backup(before, tmp_path / "b.json")
    here = machine(log)
    await here.async_trim_hourly_log()
    # Changed here since: the restore takes that back.
    first = log_entry_instant(log[0])
    async with here._archive.lock:
        await here._archive.async_update_hours({first: {"temp": 42.0}})
    files = _bytes(here)
    await here.async_restore_data(str(tmp_path / "b.json"))
    after = _bytes(here)
    assert files.items() < after.items()
    assert await _all(here) == log[:-1000]
    await here.async_restore_data(str(tmp_path / "b.json"))
    assert _bytes(here) == after


async def test_hour_and_replacement_during_a_restore(machine, tmp_path, log):
    source = machine(log, "source")
    await source.async_trim_hourly_log()
    await _backup(source, tmp_path / "b.json")
    here, tasks = machine([]), []
    extra = hour_entry(NOW.replace(minute=0))

    async def replace():
        tasks.append(asyncio.create_task(_replace(here, HEATER, NEW, 1)))

    real = here._archive.async_store

    async def log_an_hour(month, lines):
        if here._hourly_log[-1]["timestamp"] != extra["timestamp"]:
            here._hourly_log.extend(
                [extra] if HEATER in here.energy_sensors else _renamed([extra], HEATER, NEW)
            )
        await real(month, lines)

    path = tmp_path / "b.json"
    data = json.loads(path.read_text())
    # Hours old enough to be archived, still in the log of the backup.
    data["hourly_log"] = log[1000:]
    path.write_text(json.dumps(data))
    with _while_reading(here, "_add_backup_sync", replace), patch.object(here._archive, "async_store", log_an_hour):
        await here.async_restore_data(str(path))
    await tasks[0]
    assert await _all(here) == _renamed([*log, extra], HEATER, NEW)


async def test_backup_without_the_choice_reads_no_files(machine, tmp_path, log):
    coord = machine(log[-10:], archive=None)
    coord._archive._job = AsyncMock(side_effect=AssertionError("file work"))
    assert "hourly_archive" not in await _backup(coord, tmp_path / "b.json")
    await coord.async_restore_data(str(tmp_path / "b.json"))
    assert coord._hourly_log == log[-10:]


async def test_failed_service_is_not_a_problem_with_moving(machine, log):
    """``write_error`` is about hours that wait in the live log."""
    coord = machine(log)
    await coord.async_trim_hourly_log()
    change = {log_entry_instant(log[0]): {"temp": 1.0}}
    async with coord._archive.lock:
        with patch("custom_components.heating_analytics.hourly_archive.os.replace", side_effect=OSError("full")):
            with pytest.raises(ArchiveError):
                await coord._archive.async_update_hours(change)
        assert coord._archive.write_error is None
        coord._archive.write_error = "disk full"
        assert await coord._archive.async_update_hours(change) == 1
        assert coord._archive.write_error == "disk full"
    # The hourly attempt finds nothing waiting: the problem is over.
    await coord.async_trim_hourly_log()
    assert coord._archive.write_error is None


async def test_import_does_not_delete_hours_that_wait_for_the_archive(machine, tmp_path, log):
    """Archive given up on a full disk: the import has no trim of its own."""
    coord = machine(log[24:], archive=False, retention=90)
    with patch(OS_REPLACE, side_effect=OSError("full")):
        await coord._async_align_log_with_archive()
        await _import(coord, tmp_path / "a.csv", log[:24])
    assert len(coord._hourly_log) == len(log)
    await coord.async_trim_hourly_log()
    assert coord._hourly_log == log[-90 * 24:]
    assert len(await coord._archive.async_read()) == len(log) - 90 * 24


async def test_import_into_a_damaged_month_is_refused_before_anything_is_learned(machine, tmp_path, log):
    """The bare imported hours would win when the good file is put back."""
    coord = machine(log)
    await coord.async_trim_hourly_log()
    name, path = next(iter(month_files(coord).items()))
    with open(path, "rb") as f:
        good = f.read()
    with open(path, "wb") as f:
        f.write(b"garbage")
    before, live = set(month_files(coord)), _copy(coord._hourly_log)
    with patch.object(coord.learning, "learn_from_historical_import") as learn:
        with pytest.raises(MockHomeAssistantError, match=name):
            await _import(coord, tmp_path / "a.csv", log[:48], update_model=True)
    learn.assert_not_called()
    assert set(month_files(coord)) == before
    assert coord._hourly_log == live
    with open(path, "wb") as f:
        f.write(good)
    assert await _all(coord) == log


# --- Undoing, repeating and breaking off -------------------------------------

@pytest.fixture(scope="module")
def last_winter():
    """Hours from before the log, as a CSV file has them."""
    return make_log(330)[:20 * 24]


@pytest.mark.parametrize("restore", [True, False])
async def test_wrong_import_is_put_right_by_the_right_file(machine, tmp_path, log, last_winter, restore):
    coord = machine(log)
    await coord.async_trim_hourly_log()
    await _backup(coord, tmp_path / "b.json")
    wrong = [{**e, "actual_kwh": 1000.0} for e in last_winter]
    await _import(coord, tmp_path / "wrong.csv", wrong)
    if restore:
        await coord.async_restore_data(str(tmp_path / "b.json"))
        assert await _all(coord) == log
    await _import(coord, tmp_path / "right.csv", last_winter)

    got = {e["timestamp"]: e["actual_kwh"] for e in await _all(coord)}
    assert got == {e["timestamp"]: e["actual_kwh"] for e in [*last_winter, *log]}
    day = last_winter[48]["timestamp"][:10]
    assert coord._daily_history[day]["kwh"] == pytest.approx(
        sum(e["actual_kwh"] for e in last_winter if e["timestamp"][:10] == day), abs=0.1
    )
    files = _bytes(coord)
    await _import(coord, tmp_path / "right.csv", last_winter)
    assert _bytes(coord) == files


@pytest.mark.parametrize("archive", [None, True])
async def test_file_that_begins_in_the_middle_of_a_day(machine, tmp_path, log, archive):
    """The day's other hours have left the log, but not its summary."""
    coord = machine(log, archive=archive, retention=90)
    coord._backfill_daily_from_hourly()
    await coord.async_trim_hourly_log()
    noon = next(n for n, e in enumerate(log) if n > 48 and e["hour"] == 12)
    day = log[noon]["timestamp"][:10]
    whole = _copy(coord._daily_history[day])
    await _import(coord, tmp_path / "a.csv", log[noon:noon + 60])
    assert coord._daily_history[day] == whole


async def test_restore_undoes_an_import_and_keeps_logged_hours(machine, tmp_path, log, last_winter):
    coord = machine(log[:-200])
    await coord.async_trim_hourly_log()
    await _import(coord, tmp_path / "right.csv", last_winter[:100])
    right = await _all(coord)
    await _backup(coord, tmp_path / "b.json")
    await _import(coord, tmp_path / "wrong.csv", [{**e, "actual_kwh": 1000.0} for e in last_winter[100:]])
    coord._hourly_log.extend(_copy(log[-200:]))
    with clock(NOW + timedelta(days=100)):  # all of it archived since
        await coord.async_trim_hourly_log()
        for _ in range(3):
            await coord.async_restore_data(str(tmp_path / "b.json"))
            assert await _all(coord) == [*right, *log[-200:]]
            files = sorted(os.listdir(coord._archive.directory))
        assert sorted(os.listdir(coord._archive.directory)) == files
        assert sum(n.startswith("edit.") for n in files) == 1


async def test_import_is_accepted_when_the_damaged_file_is_deleted(machine, tmp_path, log):
    coord = machine(log)
    await coord.async_trim_hourly_log()
    path = month_files(coord)["2026-07.1.jsonl.gz"]
    with open(path, "wb") as f:
        f.write(b"garbage")
    with pytest.raises(MockHomeAssistantError, match="delete it"):
        await _import(coord, tmp_path / "a.csv", log[:48])
    os.remove(path)
    await _import(coord, tmp_path / "a.csv", log[:48])
    assert not coord._archive.unreadable
    assert [e["timestamp"] for e in (await _all(coord))[:48]] == [e["timestamp"] for e in log[:48]]


@pytest.mark.parametrize("archive", [None, True])
async def test_day_that_was_counted_twice_can_be_put_right(machine, tmp_path, log, last_winter, archive):
    """The import could do that before; its summary says 48 hours."""
    coord = machine(log, archive=archive, retention=90)
    day = last_winter[48]["timestamp"][:10]
    rows = [e for e in last_winter if e["timestamp"][:10] == day]
    twice = coord._aggregate_daily_logs([e for e in rows for _ in range(2)])
    coord._daily_history[day] = twice
    await _import(coord, tmp_path / "a.csv", rows)
    assert coord._daily_history[day]["kwh"] == pytest.approx(twice["kwh"] / 2, abs=0.1)


@pytest.mark.parametrize("archive", [None, True])
async def test_an_imported_hour_keeps_what_midnight_added_to_the_day(machine, tmp_path, log, archive):
    """No log entry holds it, so a summary made from the hours alone lost it."""
    coord = machine(log, archive=archive, retention=365)
    await coord.async_trim_hourly_log()
    coord._backfill_daily_from_hourly()
    missing = coord._hourly_log[30]
    day = missing["timestamp"][:10]
    midnight = {
        "track_c_distribution": [{"synthetic_kwh_el": 1.0}], "track_c_kwh": 30.0,
        "midnight_indoor_temp": 21.4, "track_used": "C_live",
    }
    summary = coord._daily_history[day]
    summary.update(midnight, track_b_cop_distribution=[1])
    del coord._hourly_log[30]
    await _import(coord, tmp_path / "a.csv", [{**missing, "actual_kwh": missing["actual_kwh"] + 5}])
    after = coord._daily_history[day]
    assert after["kwh"] == pytest.approx(summary["kwh"] + 5, abs=0.02)
    assert {k: after[k] for k in midnight} == midnight
    # Made from the old total, and from units the new hour does not have.
    assert "track_b_cop_distribution" not in after and "unit_heating_kwh" not in after


async def test_restore_takes_a_weather_import_back(machine, tmp_path, log):
    coord = machine(log)
    await coord.async_trim_hourly_log()
    await _backup(coord, tmp_path / "b.json")
    path = _csv(tmp_path / "f.csv", [{**e, "temp": 99.0} for e in log[:48]], "temp")
    await coord.import_csv_data(path, {"timestamp": "t", "temperature": "temp"})
    assert (await _all(coord))[0]["temp"] == 99.0
    await coord.async_restore_data(str(tmp_path / "b.json"))
    assert await _all(coord) == log


async def test_import_cut_off_before_the_summaries_were_saved(machine, tmp_path, log, last_winter):
    """The hours are archived, the main file is the old one: import again."""
    coord = machine(log)
    await coord.async_trim_hourly_log()
    live = _copy(coord._hourly_log)
    await _import(coord, tmp_path / "a.csv", last_winter)
    days = {d: s["kwh"] for d, s in coord._daily_history.items()}
    again = machine(live)
    assert not again._daily_history
    await _import(again, tmp_path / "a.csv", last_winter)
    assert {d: s["kwh"] for d, s in again._daily_history.items() if d in days} == days
    assert len(days) >= 20


async def test_imported_hours_never_hide_logged_ones(machine, log):
    """Bare hours from a time without Archive, stored after the logged ones."""
    coord = machine(log)
    await coord.async_trim_hourly_log()
    files = _bytes(coord)
    bare = [{k: v for k, v in e.items() if k[:4] != "unit"} for e in log[:200]]
    coord._hourly_log[:0] = bare
    assert await coord.async_on_full_log(lambda: list(coord._hourly_log)) == log
    await coord.async_trim_hourly_log()
    assert _bytes(coord) == files
    assert await _all(coord) == log


@pytest.mark.parametrize("damaged", ["edit.1.json", "2026-07.1.jsonl.gz"])
async def test_weather_import_is_refused_while_a_file_is_damaged(machine, tmp_path, log, damaged):
    coord = machine(log)
    await coord.async_trim_hourly_log()
    await _replace(coord, HEATER, NEW)
    path = os.path.join(coord._archive.directory, damaged)
    with open(path, "rb") as f:
        good = f.read()
    with open(path, "wb") as f:
        f.write(b"x")
    files = _bytes(coord)
    weather = _csv(tmp_path / "w.csv", log[:48], "dni")
    with pytest.raises(MockHomeAssistantError, match=damaged):
        await coord.import_csv_data(weather, {"timestamp": "t", "dni": "dni"})
    assert _bytes(coord) == files
    with open(path, "wb") as f:
        f.write(good)
    assert await _all(coord) == _renamed(log, HEATER, NEW)


async def test_archive_is_not_restored_while_an_edit_is_damaged(machine, tmp_path, log):
    """Stored without it, the hours would keep the old sensor for good."""
    coord = machine(log)
    await coord.async_trim_hourly_log()
    await _backup(coord, tmp_path / "b.json")
    await _replace(coord, HEATER, NEW, 1)
    path, files = os.path.join(coord._archive.directory, "edit.1.json"), _bytes(coord)
    with open(path, "rb") as f:
        good = f.read()
    with open(path, "wb") as f:
        f.write(b"x")
    with pytest.raises(MockHomeAssistantError, match="edit.1.json"):
        await coord.async_restore_data(str(tmp_path / "b.json"))
    assert _bytes(coord) == files
    with open(path, "wb") as f:
        f.write(good)
    await coord.async_restore_data(str(tmp_path / "b.json"))
    assert await _all(coord) == _renamed(log, HEATER, NEW)


async def test_hour_written_in_another_time_zone_belongs_to_the_same_file(machine, log):
    """At midnight on the 1st the local month depends on the zone: a newer
    copy must still replace the older one."""
    coord = machine(log)
    await coord.async_trim_hourly_log()
    n = next(n for n, e in enumerate(log) if e["timestamp"].startswith("2026-08-01T01"))
    for zone, temp in (("Pacific/Honolulu", 41.0), ("Pacific/Kiritimati", 42.0), ("Europe/Oslo", 43.0)):
        moved = log_entry_instant(log[n]).astimezone(ZoneInfo(zone)).isoformat()
        coord._hourly_log.insert(0, {**log[n], "timestamp": moved, "temp": temp})
        await coord.async_trim_hourly_log()
        assert [e["temp"] for e in await _all(coord)] == [
            temp if k == n else e["temp"] for k, e in enumerate(log)
        ]
    assert list(coord._archive.iter_sync()) == list((await coord._archive.async_read()).items())


# --- Foundation -------------------------------------------------------------

async def test_a_service_never_sees_a_unit_under_two_names(machine, log):
    coord = machine(log)
    await coord.async_trim_hourly_log()
    tasks, real = [], coord._archive.async_read

    async def replaced_after_reading(first_month=None):
        hours = await real(first_month)
        tasks.append(asyncio.create_task(_replace(coord, HEATER, NEW)))
        await asyncio.sleep(0.05)
        return hours

    with patch.object(coord._archive, "async_read", replaced_after_reading):
        assert await coord.async_on_full_log(lambda: _copy(coord._hourly_log)) == log
    await tasks[0]
    assert await _all(coord) == _renamed(log, HEATER, NEW)
