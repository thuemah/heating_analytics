"""Backup and CSV export while the event loop goes on changing the data.

Both files are written in an executor job.  Until it is done the event loop
can log an hour, learn a new bucket or rename a unit, so the job must work on
a copy taken before it was submitted: the file is the state at the call, and
a dict that grows cannot stop it.  The same goes for the hourly auto-log row.

The job runs in a real thread here, and ``_ChangesWhileRead`` makes the change
at a fixed point: when that thread has read the first item of the dict.
"""
from __future__ import annotations

import asyncio
import csv
import json
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from tests.test_storage_backup_round_trip import (
    AC, BACKUP_TIME, HEATER, _at, _coordinator, _populate,
)

NEW = "sensor.renamed"


class _ChangesWhileRead(dict):
    """A dict the event loop changes something in while a worker reads it."""

    def __init__(self, data, change) -> None:
        super().__init__(data)
        self._change = change
        self._loop = asyncio.get_running_loop()
        self._loop_thread = threading.get_ident()

    def _walk(self, items):
        for item in items:
            if self._change and threading.get_ident() != self._loop_thread:
                change, self._change = self._change, None
                asyncio.run_coroutine_threadsafe(change(), self._loop).result(timeout=10)
            yield item

    def items(self):
        return self._walk(super().items())

    def values(self):
        return self._walk(super().values())

    def __iter__(self):
        return self._walk(super().__iter__())


@pytest.fixture
def coord(hass, tmp_path):
    async def in_thread(fn, *args):
        return await asyncio.to_thread(fn, *args)

    hass.async_add_executor_job = in_thread
    hass.config.path.return_value = str(tmp_path)
    hass.config.is_allowed_path.return_value = False
    coord = _coordinator(hass)
    coord.async_refresh = AsyncMock()
    _populate(coord)
    first = coord._hourly_log[0]
    coord._hourly_log = [
        {
            **first, "timestamp": f"2026-10-31T{h:02d}:00:00+00:00", "hour": h,
            "unit_breakdown": {HEATER: 1.0 + h, AC: 0.5},
            "unit_expected_breakdown": {HEATER: 1.1 + h, AC: 0.4},
            "units_reporting": [AC, HEATER],
        }
        for h in range(4)
    ]
    vectors = {k: [float(h) for h in range(24)] for k in ("temp", "wind", "actual_kwh")}
    coord._daily_history = {
        f"2026-10-{d}": {
            "kwh": 30.0 + d, "temp": 5.0, "tdd": 12.0,
            "unit_breakdown": {HEATER: 30.0 + d}, "hourly_vectors": vectors,
        }
        for d in (28, 29, 30)
    }
    with _at(BACKUP_TIME):
        yield coord


async def _write(coord, tmp_path, kind) -> str:
    path = tmp_path / f"{kind}.out"
    if kind == "backup":
        await coord.async_backup_data(str(path))
    else:
        await coord.export_csv_data(str(path), kind)
    return path.read_text()


def _rename(coord):
    async def change():
        states = MagicMock(get=lambda eid: SimpleNamespace(state="1.0", name=eid, attributes={}))
        with patch.object(coord.hass, "states", states):
            assert await coord.async_replace_sensor_source(HEATER, NEW)
    return change


def _log_an_hour(coord):
    async def change():
        coord._hourly_log.append({
            **coord._hourly_log[0], "timestamp": "2026-10-31T04:00:00+00:00", "hour": 4,
        })
    return change


def _learn_a_bucket(coord):
    async def change():
        coord._correlation_data["-9"] = {"normal": 3.3}
    return change


def _close_a_day(coord):
    async def change():
        coord._daily_history["2026-10-31"] = {"kwh": 1.0}
    return change


def _enrich_an_hour(coord):
    """A weather import adds fields to the hours already logged."""
    async def change():
        coord._hourly_log[1]["dni"] = 210.0
    return change


@pytest.mark.parametrize(("kind", "change", "read"), [
    pytest.param("backup", _learn_a_bucket, "bucket", id="backup-new-bucket"),
    pytest.param("backup", _enrich_an_hour, "hour", id="backup-new-field"),
    pytest.param("backup", _close_a_day, "day", id="backup-new-day"),
    pytest.param("backup", _log_an_hour, "hour", id="backup-new-hour"),
    pytest.param("backup", _rename, "hour", id="backup-rename"),
    pytest.param("daily", _close_a_day, "day", id="daily-new-day"),
    pytest.param("hourly", _enrich_an_hour, "hour", id="hourly-new-field"),
    pytest.param("hourly", _log_an_hour, "hour", id="hourly-new-hour"),
    pytest.param("hourly", _rename, "hour", id="hourly-rename"),
])
async def test_file_is_the_state_at_the_call(coord, tmp_path, kind, change, read):
    """Same file as when nothing else happens while it is written."""
    undisturbed = await _write(coord, tmp_path, kind)

    changed = asyncio.Event()

    async def change_once():
        await change(coord)()
        changed.set()

    if read == "bucket":
        coord._correlation_data = _ChangesWhileRead(coord._correlation_data, change_once)
    elif read == "day":
        coord._daily_history = _ChangesWhileRead(coord._daily_history, change_once)
    else:
        coord._hourly_log[1] = _ChangesWhileRead(coord._hourly_log[1], change_once)

    run_in_thread = coord.hass.async_add_executor_job

    async def run_then_change(fn, *args):
        result = await run_in_thread(fn, *args)
        if not changed.is_set():  # the job read a copy, so nothing triggered it
            await change_once()
        return result

    coord.hass.async_add_executor_job = run_then_change
    assert await _write(coord, tmp_path, kind) == undisturbed
    assert changed.is_set()


@pytest.mark.parametrize("kind", ["backup", "daily", "hourly"])
async def test_change_before_the_job_starts_is_not_in_the_file(coord, tmp_path, kind):
    """The executor can be busy, so the job may start long after the call."""
    undisturbed = await _write(coord, tmp_path, kind)
    run_in_thread = coord.hass.async_add_executor_job

    async def change_then_run(fn, *args):
        for change in (_learn_a_bucket, _enrich_an_hour, _close_a_day, _log_an_hour):
            await change(coord)()
        return await run_in_thread(fn, *args)

    coord.hass.async_add_executor_job = change_then_run
    assert await _write(coord, tmp_path, kind) == undisturbed


async def test_renamed_unit_is_not_split_over_two_ids(coord, tmp_path):
    """The harm of the torn backup: restored, half of the unit's history
    belongs to a sensor that no longer exists."""
    coord._hourly_log[1] = _ChangesWhileRead(coord._hourly_log[1], _rename(coord))
    text = await _write(coord, tmp_path, "backup")

    backup = json.loads(text)
    ids = {eid for e in backup["hourly_log"] for eid in e["unit_breakdown"]}
    ids |= set(backup["correlation_data_per_unit"]) | set(backup["solar_coefficients_per_unit"])
    assert ids == {HEATER, AC}


class _RenamedWhileRead(_ChangesWhileRead):
    """Changes when the worker looks up the units, having read their ids."""

    def get(self, key, default=None):
        if key == "unit_breakdown":
            next(self._walk([key]))
        return super().get(key, default)


async def test_auto_logged_hour_keeps_a_renamed_units_energy(coord, tmp_path):
    """It was looked up under the old id in the renamed hour: logged as 0."""
    entry = {
        **coord._hourly_log[1], "inertia_temp": 4.0, "wind_bucket": "normal",
        "deviation": 0.0, "auxiliary_active": False,
    }
    entry = coord._hourly_log[1] = _RenamedWhileRead(entry, _rename(coord))
    coord.csv_auto_logging = True
    coord.csv_hourly_path = str(tmp_path / "auto.csv")
    # On the class: the shared helper mocks it on the instance.
    await type(coord.storage).append_hourly_log_csv(coord.storage, entry)

    with open(coord.csv_hourly_path, newline="", encoding="utf-8") as f:
        (row,) = csv.DictReader(f)
    assert (row["unit_0_actual"], row["unit_0_expected"]) == ("2.0", "2.1")
