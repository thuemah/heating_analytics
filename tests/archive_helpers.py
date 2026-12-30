"""A real coordinator with an hourly log and archive files on disk."""
from __future__ import annotations

import asyncio
import gzip
import math
import os
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, patch
from zoneinfo import ZoneInfo

import orjson

from custom_components.heating_analytics.const import (
    CONF_HOURLY_LOG_ARCHIVE,
    CONF_HOURLY_LOG_RETENTION_DAYS,
)
from tests.test_storage_backup_round_trip import AC, HEATER, TANK, _coordinator

OSLO = ZoneInfo("Europe/Oslo")
NOW = datetime(2026, 12, 26, 8, 20, tzinfo=OSLO)


def hour_entry(instant: datetime) -> dict:
    """A plausible logged hour, different for every instant."""
    local = instant.astimezone(OSLO)
    n = int(instant.timestamp() // 3600)
    temp = round(6 - 9 * math.cos(2 * math.pi * (local.timetuple().tm_yday - 200) / -365) + n % 7 / 10, 2)
    heater, ac = round(max(0.0, 17 - temp) * 0.06, 3), round(0.05 + n % 5 / 50, 3)
    return {
        "timestamp": local.isoformat(), "hour": local.hour, "temp": temp,
        "inertia_temp": temp, "temp_key": str(round(temp)), "tdd": round(abs(17 - temp) / 24, 3),
        "bp_at_log_time": 17.0, "effective_wind": float(n % 9), "wind_bucket": "normal",
        "actual_kwh": round(heater + ac, 3), "expected_kwh": round(heater + 0.1, 3),
        "deviation": 0.0, "auxiliary_active": False, "aux_impact_kwh": 0.0,
        "solar_factor": round(max(0.0, math.sin((local.hour - 6) / 12 * math.pi)) * (n % 3) / 3, 3),
        "learning_status": "active", "model_updated": True,
        "unit_breakdown": {HEATER: heater, AC: ac},
        "unit_expected_breakdown": {HEATER: heater, AC: 0.1},
        "unit_expected_base": {HEATER: heater, AC: 0.1},
        "unit_modes": {AC: "cooling"} if temp > 17 else {},
        "units_reporting": sorted([HEATER, AC, TANK]),
    }


def make_log(days: int, now: datetime = NOW) -> list[dict]:
    """The completed hours of the last ``days`` days, oldest first."""
    end = now.astimezone(timezone.utc).replace(minute=0, second=0, microsecond=0)
    return [hour_entry(end - timedelta(hours=h)) for h in range(days * 24, 0, -1)]


def make_coordinator(hass, tmp_path, log, *, archive: bool | None = True, retention: int = 180):
    """``archive=None``: the Archive choice has never been made."""
    async def in_thread(func, *args):
        return await asyncio.to_thread(func, *args)

    hass.async_add_executor_job = in_thread
    hass.config.path.side_effect = lambda *parts: os.path.join(str(tmp_path), *parts)
    hass.config.is_allowed_path.return_value = False
    coord = _coordinator(hass)
    data = {**coord.entry.data, CONF_HOURLY_LOG_RETENTION_DAYS: retention}
    if archive is not None:
        data[CONF_HOURLY_LOG_ARCHIVE] = archive
    coord.entry.data = data
    coord._hourly_log_max_entries = retention * 24
    coord.hourly_archive_known = archive is not None
    coord.hourly_archive_enabled = archive is True
    coord.async_refresh = AsyncMock()
    coord._hourly_log = log
    return coord


def clock(now: datetime = NOW):
    """The one ``dt_util`` mock every module shares."""
    return patch("custom_components.heating_analytics.coordinator.dt_util.now", return_value=now)


def month_files(coord) -> dict[str, str]:
    """Name -> path of the month files on disk."""
    folder = coord._archive.directory
    names = os.listdir(folder) if os.path.isdir(folder) else []
    return {n: os.path.join(folder, n) for n in sorted(names) if n.endswith(".jsonl.gz")}


def file_lines(path: str) -> list[dict]:
    """Header and entries of a month file."""
    with open(path, "rb") as f:
        return [orjson.loads(line) for line in gzip.decompress(f.read()).split(b"\n")]
