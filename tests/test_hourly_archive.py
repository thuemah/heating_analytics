"""The hourly archive: no hour may be lost or counted twice (#1167)."""
from __future__ import annotations

import asyncio
import copy
import gzip
import os
import threading
import time
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import orjson
import pytest

from custom_components.heating_analytics import async_unload_entry, hourly_archive
from custom_components.heating_analytics.const import DOMAIN
from custom_components.heating_analytics.helpers import log_entry_instant
from tests.archive_helpers import (
    NOW, OSLO, clock, file_lines, hour_entry, make_coordinator, make_log, month_files,
)
from tests.test_storage_backup_round_trip import AC, HEATER

NEW = "sensor.new_heater"
LATER = datetime(2027, 1, 30, 8, 20, tzinfo=OSLO)


@pytest.fixture(scope="module")
def year():
    return make_log(200)


@pytest.fixture
def coord(hass, tmp_path, year):
    with clock():
        yield make_coordinator(hass, tmp_path, copy.deepcopy(year))


async def _everything(coord) -> list[dict]:
    """What a service sees."""
    return await coord.async_on_full_log(lambda: list(coord._hourly_log))


def _months(entries) -> set[str]:
    return {hourly_archive.entry_month(e) for e in entries}


async def _replace(coord, old, new):
    states = MagicMock(get=lambda eid: SimpleNamespace(state="1.0", name=eid, attributes={}))
    with patch.object(coord.hass, "states", states):
        return await coord.async_replace_sensor_source(old, new)


# --- Moving -----------------------------------------------------------------

async def test_old_months_move_and_everything_is_still_read(coord, year):
    await coord.async_trim_hourly_log()

    # 90 days before 26 December is 27 September: September is not over yet.
    assert min(_months(coord._hourly_log)) == "2026-09"
    assert _months(coord._hourly_log).isdisjoint(n[:7] for n in month_files(coord))
    assert len(coord._hourly_log) < len(year)
    assert await _everything(coord) == year


async def test_month_moves_when_its_last_hour_is_old_enough(hass, tmp_path, year):
    for day, oldest in (("2026-12-30", "2026-10"), ("2026-12-29", "2026-09")):
        with clock(datetime.fromisoformat(f"{day}T00:20:00+01:00")):
            coord = make_coordinator(hass, tmp_path / day, copy.deepcopy(year))
            await coord.async_trim_hourly_log()
            assert min(_months(coord._hourly_log)) == oldest


async def test_a_month_file_is_never_rewritten(coord):
    await coord.async_trim_hourly_log()
    before = {n: (os.stat(p).st_mtime_ns, os.stat(p).st_ino) for n, p in month_files(coord).items()}

    with clock(LATER):
        await coord.async_trim_hourly_log()

    after = {n: (os.stat(p).st_mtime_ns, os.stat(p).st_ino) for n, p in month_files(coord).items()}
    assert set(after) - set(before) == {"2026-09.1.jsonl.gz", "2026-10.1.jsonl.gz"}
    assert {n: after[n] for n in before} == before


async def test_october_keeps_the_repeated_hour(coord, year):
    with clock(LATER):
        await coord.async_trim_hourly_log()
        lines = file_lines(month_files(coord)["2026-10.1.jsonl.gz"])
        assert lines[0]["hours"] == len(lines) - 1 == 31 * 24  # in UTC
        assert sum(e["timestamp"].startswith("2026-10-25") for e in lines[1:]) == 25
        read = await _everything(coord)
    assert sum(e["timestamp"].startswith("2026-10-25") for e in read) == 25
    assert read == year


async def test_unreadable_timestamp_does_not_stop_the_archive(coord, year):
    coord._hourly_log.insert(0, {"timestamp": "garbage", "temp": 1.0})
    await coord.async_trim_hourly_log()
    assert coord._hourly_log[0]["timestamp"] == "garbage"
    assert (await _everything(coord))[1:] == year


# --- Failures ---------------------------------------------------------------

@pytest.mark.parametrize("target", ["os.replace", "os.fsync", "open"])
async def test_failed_write_leaves_the_hours_in_the_log(coord, year, target):
    """Full disk, read-only disk: the log is too long until it works again."""
    real_open = open

    def fail(*args, **kwargs):
        if target == "open" and "w" not in str(args[1:]):
            return real_open(*args, **kwargs)
        raise OSError(28, "No space left on device")

    name = f"custom_components.heating_analytics.hourly_archive.{target}"
    with patch(name, side_effect=fail, create=True):
        await coord.async_trim_hourly_log()
    assert coord._hourly_log == year
    assert "No space left" in coord._archive.write_error
    assert not month_files(coord)

    await coord.async_trim_hourly_log()
    assert coord._archive.write_error is None
    assert len(coord._hourly_log) < len(year)
    assert await _everything(coord) == year


async def test_disk_fills_up_halfway(coord, year):
    real, calls = os.replace, []

    def third_fails(src, dst):
        calls.append(dst)
        if len(calls) == 3:
            raise OSError(28, "No space left on device")
        return real(src, dst)

    with patch("custom_components.heating_analytics.hourly_archive.os.replace", third_fails):
        await coord.async_trim_hourly_log()
    assert len(month_files(coord)) == 2
    assert await _everything(coord) == year


async def test_file_that_does_not_hold_what_was_written(coord, year):
    """A disk that lies: the read-back differs, so nothing is removed."""
    real = hourly_archive.HourlyArchive._write_file_sync

    def truncating(self, name, content):
        path = real(self, name, content)
        with open(path, "r+b") as f:
            f.truncate(len(content) // 2)
        return path

    with patch.object(hourly_archive.HourlyArchive, "_write_file_sync", truncating):
        await coord.async_trim_hourly_log()
    assert coord._hourly_log == year
    assert coord._archive.write_error

    await coord.async_trim_hourly_log()  # the damaged file stays, a good one is added
    assert "2026-06.2.jsonl.gz" in month_files(coord)
    assert await _everything(coord) == year


async def test_power_cut_between_storing_and_saving(coord, year, hass, tmp_path):
    """The main storage still has the moved hours at the next start."""
    await coord.async_trim_hourly_log()
    files = month_files(coord)
    again = make_coordinator(hass, tmp_path, copy.deepcopy(year))

    assert await _everything(again) == year
    await again.async_trim_hourly_log()
    assert month_files(again) == files
    assert await _everything(again) == year


async def test_unknown_error_does_not_reach_the_hour_boundary(coord, year):
    with patch.object(
        hourly_archive.HourlyArchive, "_store_month_sync", side_effect=RuntimeError("bug")
    ):
        await coord.async_trim_hourly_log()
    assert coord._hourly_log == year
    assert "bug" in coord._archive.write_error


async def test_hour_changed_while_it_was_stored_stays(coord, year):
    """The file holds the old form, so the changed hour is not removed."""
    real = coord._archive.async_store
    first = coord._hourly_log[0]

    async def change_meanwhile(month, lines):
        await real(month, lines)
        first["temp"] = 99.0

    with patch.object(coord._archive, "async_store", change_meanwhile):
        await coord.async_trim_hourly_log()
    assert coord._hourly_log[0] is first
    assert (await _everything(coord))[0]["temp"] == 99.0


async def test_hour_logged_while_a_month_is_stored(coord, year):
    real = coord._archive.async_store
    extra = hour_entry(NOW.replace(minute=0))

    async def log_meanwhile(month, lines):
        await real(month, lines)
        if coord._hourly_log[-1] is not extra:
            coord._hourly_log.append(extra)

    with patch.object(coord._archive, "async_store", log_meanwhile):
        await coord.async_trim_hourly_log()
    assert await _everything(coord) == [*year, extra]


@pytest.mark.parametrize("damage", ["truncated", "bit", "empty", "newer"])
async def test_damaged_file_costs_only_its_month(coord, year, damage):
    await coord.async_trim_hourly_log()
    path = month_files(coord)["2026-07.1.jsonl.gz"]
    with open(path, "rb") as f:
        content = f.read()
    if damage == "newer":
        header, *entries = file_lines(path)
        bad = gzip.compress(b"\n".join(map(orjson.dumps, [{**header, "format": 2}, *entries])))
    else:
        middle = len(content) // 2
        bad = {
            "truncated": content[:middle], "empty": b"",
            "bit": content[:middle] + bytes([content[middle] ^ 1]) + content[middle + 1:],
        }[damage]
    with open(path, "wb") as f:
        f.write(bad)

    assert await _everything(coord) == [e for e in year if hourly_archive.entry_month(e) != "2026-07"]
    assert coord._archive.unreadable == {"2026-07.1.jsonl.gz"}
    await coord.async_trim_hourly_log()
    with open(path, "rb") as f:
        assert f.read() == bad  # left as it is

    with open(path, "wb") as f:  # put back from a backup
        f.write(content)
    assert await _everything(coord) == year
    assert coord._archive.unreadable == set()


# --- Duplicates and order ---------------------------------------------------

async def test_restored_hours_are_counted_once_and_live_wins(coord, year):
    await coord.async_trim_hourly_log()
    files = month_files(coord)
    restored = copy.deepcopy(year[:1500])
    coord._hourly_log[:0] = restored
    assert await _everything(coord) == year
    await coord.async_trim_hourly_log()
    assert month_files(coord) == files  # nothing new to store

    changed = copy.deepcopy(year[:1500])
    changed[100]["temp"] = 42.0
    coord._hourly_log[:0] = changed
    assert (await _everything(coord))[100]["temp"] == 42.0
    await coord.async_trim_hourly_log()
    assert set(month_files(coord)) - set(files) == {f"{hourly_archive.entry_month(changed[100])}.2.jsonl.gz"}
    everything = await _everything(coord)
    assert everything[100]["temp"] == 42.0
    assert len(everything) == len(year)


async def test_same_hour_with_another_offset_is_one_hour(coord, year):
    await coord.async_trim_hourly_log()
    moved = copy.deepcopy(year[500])
    moved["timestamp"] = log_entry_instant(moved).isoformat()
    coord._hourly_log.insert(0, moved)
    assert len(await _everything(coord)) == len(year)


# --- Sensor replacement -----------------------------------------------------

async def test_replaced_sensor_is_renamed_without_touching_the_files(coord, year):
    await coord.async_trim_hourly_log()
    files = {n: open(p, "rb").read() for n, p in month_files(coord).items()}

    assert await _replace(coord, HEATER, NEW)

    assert {n: open(p, "rb").read() for n, p in month_files(coord).items()} == files
    everything = await _everything(coord)
    assert HEATER not in orjson.dumps(everything).decode()
    assert [e["unit_breakdown"][NEW] for e in everything] == [e["unit_breakdown"][HEATER] for e in year]


async def test_reused_id_is_not_renamed_by_an_old_edit(coord, year):
    """HEATER -> NEW, and later AC -> HEATER: two units, never mixed."""
    await coord.async_trim_hourly_log()
    assert await _replace(coord, HEATER, NEW)
    assert await _replace(coord, AC, HEATER)
    with clock(LATER):
        await coord.async_trim_hourly_log()  # September and October: new ids, new files
        everything = await _everything(coord)
    assert [e["unit_breakdown"] for e in everything] == [
        {NEW: e["unit_breakdown"][HEATER], HEATER: e["unit_breakdown"][AC]} for e in year
    ]


async def test_replacement_waits_for_a_move_in_progress(coord, year):
    started, go = asyncio.Event(), asyncio.Event()
    real = coord._archive.async_store

    async def slow(month, lines):
        started.set()
        await go.wait()
        await real(month, lines)

    with patch.object(coord._archive, "async_store", slow):
        move = asyncio.create_task(coord.async_trim_hourly_log())
        await started.wait()
        replace = asyncio.create_task(_replace(coord, HEATER, NEW))
        await asyncio.sleep(0.05)
        assert HEATER in coord.energy_sensors
        go.set()
        await move
        assert await replace
    everything = await _everything(coord)
    assert len(everything) == len(year)
    assert HEATER not in orjson.dumps(everything).decode()


async def test_replacement_is_refused_when_it_cannot_be_noted(coord, year):
    await coord.async_trim_hourly_log()
    with patch("custom_components.heating_analytics.hourly_archive.os.replace", side_effect=OSError("full")):
        assert not await _replace(coord, HEATER, NEW)
    assert HEATER in coord.energy_sensors
    assert await _everything(coord) == year


def _edit_files(coord) -> dict[str, bytes]:
    folder = coord._archive.directory
    return {n: open(os.path.join(folder, n), "rb").read() for n in sorted(os.listdir(folder)) if n.startswith("edit.")}


def _put(coord, name, content):
    path = os.path.join(coord._archive.directory, name)
    if content is None:
        os.remove(path)
    else:
        with open(path, "wb") as f:
            f.write(content)


@pytest.mark.parametrize("damage", [b"{", None, b'{"format": 1, "kind": "rename_unit"}'])
@pytest.mark.parametrize("number", [1, 2])
async def test_lost_edit_is_reported_and_right_when_it_is_back(coord, year, number, damage):
    """Damaged or gone, first or last: its number is never given to another."""
    expected = [
        {"sensor.c": e["unit_breakdown"][AC], NEW: e["unit_breakdown"][HEATER]} for e in year
    ]
    await coord.async_trim_hourly_log()
    assert await _replace(coord, HEATER, NEW)
    assert await _replace(coord, AC, "sensor.b")
    with clock(LATER):
        await coord.async_trim_hourly_log()  # files that count two edits
        files = _edit_files(coord)
        assert list(files) == ["edit.1.json", "edit.2.json"]
        _put(coord, f"edit.{number}.json", damage)

        assert await _replace(coord, "sensor.b", "sensor.c")  # still works
        assert "edit.3.json" in _edit_files(coord)
        assert len(await _everything(coord)) == len(year)
        assert coord._archive.unreadable == {f"edit.{number}.json"}
        assert coord._archive.names_uncertain

        _put(coord, f"edit.{number}.json", files[f"edit.{number}.json"])
        assert [e["unit_breakdown"] for e in await _everything(coord)] == expected
        assert not coord._archive.unreadable


async def test_months_still_move_with_a_damaged_edit(coord, year):
    await coord.async_trim_hourly_log()
    await _replace(coord, HEATER, NEW)
    good = _edit_files(coord)["edit.1.json"]
    _put(coord, "edit.1.json", b"{")
    with clock(LATER):
        await coord.async_trim_hourly_log()
        assert coord._archive.write_error is None
        assert file_lines(month_files(coord)["2026-10.1.jsonl.gz"])[0]["edits"] == 1
        _put(coord, "edit.1.json", good)
        everything = await _everything(coord)
    assert len(everything) == len(year)
    assert HEATER not in orjson.dumps(everything).decode()


async def test_giving_up_the_archive_waits_for_a_damaged_edit(coord, hass, tmp_path, year):
    """In the live log the old ids would stay for good."""
    await coord.async_trim_hourly_log()
    await _replace(coord, HEATER, NEW)
    good, live = _edit_files(coord)["edit.1.json"], copy.deepcopy(coord._hourly_log)
    _put(coord, "edit.1.json", b"{")
    back = make_coordinator(hass, tmp_path, live, archive=False, retention=365)
    back.energy_sensors = coord.energy_sensors
    assert not await back._async_align_log_with_archive()
    assert back._hourly_log == coord._hourly_log
    _put(coord, "edit.1.json", good)
    assert await back._async_align_log_with_archive()
    assert len(back._hourly_log) == len(year)
    assert HEATER not in orjson.dumps(back._hourly_log).decode()


async def test_replacement_cut_off_after_the_note_is_taken_back(coord, hass, tmp_path, year):
    """Power cut: neither the configuration nor the main file got it."""
    await coord.async_trim_hourly_log()
    live = copy.deepcopy(coord._hourly_log)
    await coord._archive.async_add_rename(HEATER, NEW, NOW.isoformat())
    again = make_coordinator(hass, tmp_path, live)
    for _ in range(2):
        await again._async_align_log_with_archive()
        assert await _everything(again) == year
    assert list(_edit_files(again)) == ["edit.1.json", "edit.2.json"]
    # Another sensor is chosen instead: nothing is left under the first one.
    assert await _replace(again, HEATER, "sensor.third")
    names = orjson.dumps(await _everything(again)).decode()
    assert HEATER not in names and NEW not in names
    await again._async_align_log_with_archive()
    assert len(_edit_files(again)) == 3  # a finished one stays


async def test_cancelled_replacement_is_finished(coord, year):
    await coord.async_trim_hourly_log()
    written, real = threading.Event(), coord._archive._add_edit_sync

    def slow(edit):
        real(edit)
        written.set()
        time.sleep(0.05)

    with patch.object(coord._archive, "_add_edit_sync", slow):
        task = asyncio.create_task(_replace(coord, HEATER, NEW))
        await asyncio.to_thread(written.wait)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        async with asyncio.timeout(10):
            while HEATER in coord.energy_sensors:
                await asyncio.sleep(0.01)
    assert HEATER not in orjson.dumps(await _everything(coord)).decode()


async def test_cancelled_job_keeps_the_lock_until_its_thread_is_done(coord, year):
    """A replacement in between would leave the written hours on the old id."""
    await coord.async_trim_hourly_log()
    started, real = threading.Event(), coord._archive._store_month_sync

    def slow(month, lines):
        started.set()
        time.sleep(0.1)
        return real(month, lines)

    async def update():
        async with coord._archive.lock:
            await coord._archive.async_update_hours({log_entry_instant(year[0]): {"dni": 5.0}})

    with patch.object(coord._archive, "_store_month_sync", slow):
        task = asyncio.create_task(update())
        await asyncio.to_thread(started.wait)
        task.cancel()
        assert await _replace(coord, HEATER, NEW)
    everything = await _everything(coord)
    assert everything[0]["dni"] == 5.0
    assert HEATER not in orjson.dumps(everything).decode()


async def test_unloaded_archive_is_not_written_to(coord, year, hass):
    hass.data = {DOMAIN: {coord.entry.entry_id: coord, "other": None}}
    hass.config_entries.async_unload_platforms = AsyncMock(return_value=True)
    assert await async_unload_entry(hass, coord.entry)
    await coord.async_trim_hourly_log()
    assert not month_files(coord)
    assert coord._hourly_log == year
    assert not await _replace(coord, HEATER, NEW)


async def test_clock_far_behind(coord, hass, tmp_path, year):
    """A machine without a clock battery starts in the past."""
    await coord.async_trim_hourly_log()
    with clock(NOW.replace(year=2021)):
        for choice in ({}, {"archive": False, "retention": 180}):
            again = make_coordinator(hass, tmp_path, copy.deepcopy(coord._hourly_log), **choice)
            await again._async_align_log_with_archive()
            assert len(again._hourly_log) <= max(len(coord._hourly_log), 180 * 24)
            assert again._hourly_log[-1] == year[-1]


# --- The choice -------------------------------------------------------------

async def test_choosing_archive_moves_at_startup(coord, year):
    assert await coord._async_align_log_with_archive()
    assert month_files(coord)
    assert not await coord._async_align_log_with_archive()


@pytest.mark.parametrize("retention", [90, 180, 365])
async def test_giving_up_the_archive_brings_the_window_back(coord, year, hass, tmp_path, retention):
    await coord.async_trim_hourly_log()
    files = month_files(coord)
    back = make_coordinator(
        hass, tmp_path, copy.deepcopy(coord._hourly_log), archive=False, retention=retention
    )
    await back._async_align_log_with_archive()
    await back.async_trim_hourly_log()
    assert back._hourly_log == year[-retention * 24:]
    assert await _everything(back) == year[-retention * 24:]
    # 90 days leaves out what the live log held of September: stored first.
    assert set(month_files(back)) - set(files) == ({"2026-09.1.jsonl.gz"} if retention == 90 else set())
    files = month_files(back)

    again = make_coordinator(hass, tmp_path, copy.deepcopy(back._hourly_log))
    await again._async_align_log_with_archive()
    assert month_files(again) == files
    assert await _everything(again) == year


@pytest.mark.parametrize("retention", [90, 180, 365])
async def test_without_archive_nothing_changes(hass, tmp_path, year, retention):
    """Never chosen: no file work at all, and the old trim."""
    with clock():
        coord = make_coordinator(hass, tmp_path, copy.deepcopy(year), archive=None, retention=retention)
        hass.async_add_executor_job = MagicMock(side_effect=AssertionError("file work"))
        assert not await coord._async_align_log_with_archive()
        await coord.async_trim_hourly_log()
        assert coord._hourly_log == year[-retention * 24:]
        assert await _everything(coord) == year[-retention * 24:]
        coord.storage._store.async_save.reset_mock()
        assert await _replace(coord, HEATER, NEW)
    assert os.listdir(tmp_path) == []


# --- Reading ----------------------------------------------------------------

async def test_combined_log_is_in_place_for_one_call_only(coord):
    await coord.async_trim_hourly_log()
    live = coord._hourly_log

    def work():
        assert coord._hourly_log is not live
        assert coord.model.hourly_log is coord._hourly_log
        raise ValueError("a service that fails")

    with pytest.raises(ValueError):
        await coord.async_on_full_log(work)
    assert coord._hourly_log is live


async def test_async_work_is_refused(coord):
    async def work():
        """Would run after the live log is back."""

    with pytest.raises(TypeError):
        await coord.async_on_full_log(work)


async def test_how_far_back(hass, tmp_path):
    log = make_log(800)
    with clock():
        coord = make_coordinator(hass, tmp_path, copy.deepcopy(log))
        await coord.async_trim_hourly_log()
        assert await _everything(coord) == log[-365 * 24:]
        count = await coord.async_on_full_log(lambda: len(coord._hourly_log), days_back=30)
        assert count == 365 * 24
        for days in (730, 3000):  # comparing with a period many years ago
            count = await coord.async_on_full_log(lambda: len(coord._hourly_log), days_back=days)
            assert count == 738 * 24


async def test_failed_reading_answers_from_the_live_log(coord):
    await coord.async_trim_hourly_log()
    with patch.object(hourly_archive.HourlyArchive, "_read_sync", side_effect=RuntimeError("bug")):
        assert await _everything(coord) == coord._hourly_log


async def test_summary(coord, year):
    await coord.async_trim_hourly_log()
    summary = await coord._archive.async_summary()
    assert summary["first_month"] == "2026-06"
    assert summary["last_month"] == "2026-08"
    assert summary["hours_in_files"] == len(year) - len(coord._hourly_log)
    assert summary["bytes"] > 0
    assert summary["write_error"] is None and summary["unreadable"] == []
