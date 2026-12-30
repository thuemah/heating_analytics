"""CSV import and live logging never log the same hour twice."""
import logging
from datetime import timedelta, timezone
from unittest.mock import AsyncMock, patch

import pytest

from tests.test_storage_backup_round_trip import (
    RESTORE_TIME as NOW,  # 09:10
    TestRestoringAnOldBackupMidHour as _Live,
    _at,
    _coordinator,
    backup_hass,  # noqa: F401 — fixture
)

NINE = NOW.replace(minute=0)
MAPPING = {"timestamp": "t", "temperature": "temp"}


CET = timezone(timedelta(hours=1))


@pytest.fixture
def local_time_is_cet():
    """The suite's ``as_local`` returns its argument unchanged."""
    def as_local(dt):
        return dt.replace(tzinfo=CET) if dt.tzinfo is None else dt.astimezone(CET)

    with patch(
        "custom_components.heating_analytics.storage.dt_util.as_local", side_effect=as_local
    ):
        yield


def _hours(coord):
    return [entry["timestamp"][11:16] for entry in coord._hourly_log]


async def _import(coord, path, hours, *, energy=True, update_model=False, now=NOW,
                  stamp=lambda t: t.isoformat()):
    rows = [f"{stamp(NINE + timedelta(hours=h))},6.0,1.0" for h in hours]
    path.write_text("\n".join(["t,temp,kwh", *rows]))
    coord.storage._validate_external_path = lambda p: p
    mapping = {**MAPPING, "energy": "kwh"} if energy else MAPPING
    with _at(now):
        await coord.storage.import_csv_data(str(path), mapping, update_model)


@pytest.mark.asyncio
async def test_the_running_hour_is_logged_once(backup_hass, tmp_path, caplog):  # noqa: F811
    coord = _coordinator(backup_hass)
    coord.forecast.update_daily_forecast = AsyncMock()
    await _Live._tick(coord, 1000.0, NINE)
    await _Live._tick(coord, 1000.1, NOW)

    with caplog.at_level(logging.WARNING):
        await _import(coord, tmp_path / "h.csv", (-2, -1, 0, 1, 2))
    assert _hours(coord) == ["07:00", "08:00"]
    assert "skipped 3 row(s)" in caplog.text

    await _Live._tick(coord, 1000.4, NINE + timedelta(minutes=59))
    await _Live._tick(coord, 1000.4, NINE + timedelta(hours=1))
    assert _hours(coord) == ["07:00", "08:00", "09:00"]
    assert coord._hourly_log[-1]["actual_kwh"] == pytest.approx(0.4)


@pytest.mark.asyncio
async def test_unfinished_hours_are_not_learned(backup_hass, tmp_path):  # noqa: F811
    coord = _coordinator(backup_hass)
    await _import(coord, tmp_path / "h.csv", (0, 1), update_model=True)
    assert not coord._hourly_log
    assert not coord._correlation_data


@pytest.mark.asyncio
async def test_no_warning_when_every_hour_is_complete(backup_hass, tmp_path, caplog):  # noqa: F811
    coord = _coordinator(backup_hass)
    with caplog.at_level(logging.WARNING):
        await _import(coord, tmp_path / "h.csv", (-2, -1), update_model=True)
    assert _hours(coord) == ["07:00", "08:00"]
    assert coord._correlation_data
    assert "skipped" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("stamp", [
    lambda t: t.isoformat(),                                        # UTC
    lambda t: t.astimezone(CET).isoformat(),
    lambda t: t.astimezone(CET).replace(tzinfo=None).isoformat(),   # local, no offset
    lambda t: t.astimezone(timezone(timedelta(hours=-5))).isoformat(),
], ids=["utc", "local", "naive", "other zone"])
async def test_a_logged_hour_is_not_imported_again(
    backup_hass, tmp_path, local_time_is_cet, stamp  # noqa: F811
):
    coord = _coordinator(backup_hass)
    coord.forecast.update_daily_forecast = AsyncMock()
    start = NINE.astimezone(CET)  # 10:00, logged live with that offset
    for minutes, meter in ((-60, 1000.0), (-1, 1000.4), (0, 1000.4), (10, 1000.5)):
        await _Live._tick(coord, meter, start + timedelta(minutes=minutes))

    await _import(coord, tmp_path / "h.csv", (-11, -10, -2, -1), stamp=stamp)
    assert [(e["timestamp"], e["hour"]) for e in coord._hourly_log] == [
        ("2026-11-04T23:00:00+01:00", 23),
        ("2026-11-05T00:00:00+01:00", 0),
        ("2026-11-05T08:00:00+01:00", 8),
        ("2026-11-05T09:00:00+01:00", 9),
    ]
    assert coord._hourly_log[-1]["actual_kwh"] == pytest.approx(0.4)
    assert {"2026-11-04", "2026-11-05"} <= set(coord._daily_history)


@pytest.mark.asyncio
async def test_the_hour_that_just_ended_is_left_to_live_logging(backup_hass, tmp_path):  # noqa: F811
    """The hour has turned, but the update that logs it has not run yet."""
    coord = _coordinator(backup_hass)
    coord.forecast.update_daily_forecast = AsyncMock()
    await _Live._tick(coord, 1000.0, NINE)
    await _Live._tick(coord, 1000.4, NINE + timedelta(minutes=59))

    ten = NINE + timedelta(hours=1)
    await _import(coord, tmp_path / "h.csv", (-1, 0), now=ten + timedelta(seconds=20))
    assert _hours(coord) == ["08:00"]
    await _Live._tick(coord, 1000.4, ten + timedelta(seconds=40))
    assert _hours(coord) == ["08:00", "09:00"]
    assert coord._hourly_log[-1]["actual_kwh"] == pytest.approx(0.4)


@pytest.mark.asyncio
async def test_hours_without_updates_are_imported(backup_hass, tmp_path):  # noqa: F811
    """After missed updates only the hour they stopped in is still to be logged."""
    coord = _coordinator(backup_hass)
    coord.forecast.update_daily_forecast = AsyncMock()
    await _Live._tick(coord, 1000.0, NINE)
    await _Live._tick(coord, 1000.4, NINE + timedelta(minutes=30))

    now = NINE + timedelta(hours=3, minutes=5)
    await _import(coord, tmp_path / "h.csv", range(-1, 5), now=now)
    assert _hours(coord) == ["08:00", "10:00", "11:00"]
    await _Live._tick(coord, 1000.4, now + timedelta(minutes=1))
    assert _hours(coord) == ["08:00", "09:00", "10:00", "11:00"]
