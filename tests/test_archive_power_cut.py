"""A power cut at every point where the hourly archive or the main file is written.

An installation starts, moves its old months, replaces a sensor and gives some
archived hours new weather.  The power is cut at the first, second, third ...
write.  A new coordinator then loads the main file that was last really saved,
with the archive files as they are on disk, and does the same again.  Every
hour must exist exactly once, unchanged, under today's sensor names.
"""
from __future__ import annotations

import os
from types import SimpleNamespace
from unittest.mock import patch

import orjson
import pytest

from custom_components.heating_analytics import hourly_archive
from custom_components.heating_analytics.helpers import log_entry_instant
from tests.archive_helpers import clock, make_coordinator, make_log
from tests.test_storage_backup_round_trip import HEATER

NEW = "sensor.new_heater"
WRITES = 7  # two months, the main file, the edit, the main file twice, new weather


class PowerCut(BaseException):
    """Not an Exception: no code may handle it and go on."""


class Disk:
    """The main file, and the power cut just before or after one write."""

    def __init__(self, main: dict) -> None:
        self.main = orjson.dumps(main)
        self.writes, self.cut, self.after = 0, None, False

    def write(self, action):
        self.writes += 1
        if self.writes == self.cut and not self.after:
            raise PowerCut
        action()
        if self.writes == self.cut:
            raise PowerCut

    async def load(self):
        return orjson.loads(self.main)

    async def save(self, payload):
        content = orjson.dumps(payload, option=orjson.OPT_NON_STR_KEYS, default=str)
        self.write(lambda: setattr(self, "main", content))


async def _live_a_while(hass, folder, disk, entry_data, weather):
    """Start on what is on disk and do everything; each part can be repeated."""
    coord = make_coordinator(hass, folder, [])
    coord.entry.data = {**coord.entry.data, **entry_data}
    coord.energy_sensors = list(coord.entry.data["energy_sensors"])
    coord.storage._store = SimpleNamespace(
        async_load=disk.load, async_save=disk.save, path="unused"
    )
    hass.config_entries.async_update_entry = lambda entry, data: entry_data.update(data)
    await coord._async_load_data()
    if HEATER in coord.energy_sensors:
        assert await coord.async_replace_sensor_source(HEATER, NEW, same_meter=True)
    async with coord._archive.lock:
        await coord._archive.async_update_hours(weather)
    return coord


@pytest.mark.parametrize("after", [False, True], ids=["before", "after"])
@pytest.mark.parametrize("cut", range(1, WRITES + 1))
async def test_power_cut_at_every_write(hass, tmp_path, cut, after):
    log = make_log(160)[::12]  # two hours a day: every month, small files
    weather = {log_entry_instant(e): {"dni": 500.0} for e in log[:3]}
    want = orjson.loads(orjson.dumps(log).replace(HEATER.encode(), NEW.encode()))
    for entry in want[:3]:
        entry["dni"] = 500.0

    disk, entry_data = Disk({"hourly_log": log, "daily_history": {}}), {}
    files = SimpleNamespace(**{k: getattr(os, k) for k in dir(os) if k[0] != "_"})
    files.replace = lambda src, dst: disk.write(lambda: os.replace(src, dst))
    with clock(), patch.object(hourly_archive, "os", files):
        disk.cut, disk.after = cut, after
        with pytest.raises(PowerCut):
            await _live_a_while(hass, tmp_path, disk, dict(entry_data), weather)
        disk.cut = None
        # The entry is saved a moment after the main file: lost here as well,
        # so the replacement is done again.
        coord = await _live_a_while(hass, tmp_path, disk, entry_data, weather)
        archived = dict(coord._archive.iter_sync())

    live = {log_entry_instant(e): e for e in coord._hourly_log}
    assert len(live) == len(coord._hourly_log) and not archived.keys() & live.keys()
    assert _hours([*archived.values(), *live.values()]) == _hours(want)
    assert len(orjson.loads(disk.main)["hourly_log"]) == len(live)


def _hours(entries) -> list[dict]:
    return [{**e, "units_reporting": sorted(e["units_reporting"])} for e in entries]
