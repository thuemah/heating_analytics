"""Wind direction is recorded per hour and read by no model path."""
from __future__ import annotations

import csv
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from custom_components.heating_analytics.coordinator import HeatingDataCoordinator
from custom_components.heating_analytics.daily_processor import DailyProcessor
from custom_components.heating_analytics.helpers import (
    mean_wind_bearing,
    parse_wind_bearing,
)
from custom_components.heating_analytics.observation import ObservationCollector
from custom_components.heating_analytics.storage import StorageManager

NOW = datetime(2026, 11, 1, 12, 0)


@pytest.mark.parametrize(
    "raw, expected",
    [
        (0, 0.0), (270.5, 270.5), (360, 0.0), ("90", 90.0),
        ("N", 0.0), ("nnw", 337.5), (" SW ", 225.0),
        (None, None), ("variable", None), (-1, None), (999, None),
        (float("nan"), None), (True, None),
    ],
)
def test_parse(raw, expected):
    assert parse_wind_bearing(raw) == expected


def _collect(*ticks):
    c = ObservationCollector()
    for speed, bearing in ticks:
        c.accumulate_weather(
            5.0, speed, "normal", 0.0, (0.0, 0.0, 0.0), False, NOW,
            wind_speed=speed, wind_bearing=bearing,
        )
    return c


def test_mean_across_north_is_north():
    bearing, steadiness = _collect((5.0, 350.0), (5.0, 10.0)).wind_direction()
    assert bearing == 0
    assert steadiness == pytest.approx(0.985, abs=0.001)


def test_mean_is_weighted_by_speed_and_skips_ticks_without_bearing():
    bearing, steadiness = _collect((9.0, 90.0), (1.0, 270.0), (20.0, None)).wind_direction()
    assert bearing == 90
    assert steadiness == pytest.approx(0.8)


@pytest.mark.parametrize(
    "ticks",
    [(), ((5.0, None),), ((0.0, 180.0),), ((5.0, 0.0), (5.0, 180.0))],
    ids=["no ticks", "no bearing", "calm", "cancels out"],
)
def test_no_direction(ticks):
    assert _collect(*ticks).wind_direction() is None


def test_reset_clears_direction():
    c = _collect((5.0, 90.0))
    c.reset()
    assert c.wind_direction() is None


async def _run_hour(hass, primary, secondary=None):
    """Real update loop for one hour; returns (log entry, saved model state)."""
    entry = MagicMock()
    entry.data = {
        "balance_point": 17.0, "learning_rate": 0.1,
        "weather_entity": "weather.a", "secondary_weather_entity": "weather.b",
        "energy_sensors": ["sensor.x"],
        "outdoor_temp_source": "weather", "wind_source": "weather",
        "wind_gust_source": "weather",
    }
    meter = {"v": 100.0}
    base = {"temperature": 3.0, "wind_speed": 6.0, "wind_speed_unit": "m/s"}

    def get(eid):
        if eid == "weather.a":
            return SimpleNamespace(name=eid, state="cloudy", attributes={**base, **primary})
        if eid == "weather.b" and secondary is not None:
            return SimpleNamespace(name=eid, state="cloudy", attributes=secondary)
        if eid == "sensor.x":
            return SimpleNamespace(name=eid, state=str(meter["v"]), attributes={"unit_of_measurement": "kWh"})
        return None

    with patch("custom_components.heating_analytics.storage.Store") as store, \
            patch.object(hass, "states", MagicMock(get=get)):
        store.return_value.async_load = AsyncMock(return_value={})
        store.return_value.async_save = AsyncMock()
        coord = HeatingDataCoordinator(hass, entry)
        coord.storage.async_load_data = AsyncMock()
        coord._async_save_data = AsyncMock()
        coord.storage.append_hourly_log_csv = AsyncMock()
        for hour, minute in ((12, 0), (12, 20), (12, 40), (13, 0)):
            meter["v"] += 0.4
            with patch(
                "custom_components.heating_analytics.coordinator.dt_util.now",
                return_value=datetime(2026, 11, 1, hour, minute),
            ):
                await coord._async_update_data()
    assert len(coord._hourly_log) == 1
    return coord._hourly_log[0], (coord._correlation_data, coord._correlation_data_per_unit)


async def test_logged_from_the_weather_entity(hass):
    entry, _ = await _run_hour(hass, {"wind_bearing": "W"})
    assert entry["wind_bearing"] == 270
    assert entry["wind_steadiness"] == 1.0


async def test_unusable_primary_falls_back_to_secondary(hass):
    entry, _ = await _run_hour(hass, {"wind_bearing": "variable"}, {"wind_bearing": 45})
    assert entry["wind_bearing"] == 45


async def test_nothing_else_changes(hass):
    with_dir, model_with = await _run_hour(hass, {"wind_bearing": 270})
    without, model_without = await _run_hour(hass, {})
    assert "wind_bearing" not in without and "wind_steadiness" not in without
    assert {k: v for k, v in with_dir.items() if k not in ("wind_bearing", "wind_steadiness")} == without
    assert model_with == model_without


def test_daily_vector_folds_the_repeated_dst_hour_circularly():
    def row(hour, offset, **extra):
        return {
            "timestamp": f"2026-10-25T{hour:02d}:00:00{offset}", "hour": hour,
            "temp": 5.0, "effective_wind": 3.0, "actual_kwh": 1.0, "tdd": 0.5,
            **extra,
        }

    coord = MagicMock(solar_enabled=False, balance_point=17.0)
    vector = DailyProcessor(coord).aggregate_logs([
        row(1, "+02:00"),
        row(2, "+02:00", wind_bearing=350),
        row(2, "+01:00", wind_bearing=20),
        row(3, "+01:00", wind_bearing=0),
    ])["hourly_vectors"]["wind_bearing"]
    assert vector[1] is None
    assert vector[2] == 5
    assert vector[3] == 0
    assert mean_wind_bearing([]) is None


async def test_csv_exports_carry_the_direction(mock_coordinator, tmp_path):
    async def run(func, *args):
        return func(*args)

    mock_coordinator.hass.async_add_executor_job.side_effect = run
    mock_coordinator.energy_sensors = []
    # The oldest hour predates the field.
    mock_coordinator._hourly_log = [
        {"timestamp": "a", "temp": 1.0},
        {"timestamp": "b", "temp": 1.0, "wind_bearing": 270, "unit_modes": {"x": "off"}},
    ]
    mock_coordinator._daily_history = {
        "2026-01-01": {"kwh": 1.0, "hourly_vectors": {"temp": [1.0] * 24}},
        "2026-01-02": {"kwh": 1.0, "hourly_vectors": {"wind_bearing": [None, 0] + [90] * 22}},
    }
    storage = StorageManager(mock_coordinator)
    storage._validate_external_path = lambda p: p

    async def export(kind):
        path = tmp_path / f"{kind}.csv"
        await storage.export_csv_data(str(path), kind)
        return list(csv.DictReader(path.open()))

    hourly = await export("hourly")
    assert [r["wind_bearing"] for r in hourly] == ["", "270"]
    assert "unit_modes" not in hourly[0]
    daily = await export("daily")
    assert daily[0]["vec_wind_bearing_01"] == ""
    assert [daily[1][f"vec_wind_bearing_0{h}"] for h in range(3)] == ["", "0", "90"]


async def test_direction_survives_a_restart_within_the_hour(hass):
    entry = MagicMock()
    entry.data = {"balance_point": 17.0}
    saved = {}

    async def save(data):
        saved.update(data)

    with patch("custom_components.heating_analytics.storage.Store") as store, patch(
        "homeassistant.util.dt.now", return_value=NOW
    ):
        store.return_value.async_save = AsyncMock(side_effect=save)
        store.return_value.async_load = AsyncMock(side_effect=lambda: saved)
        before = HeatingDataCoordinator(hass, entry)
        before._collector = _collect((5.0, 90.0), (5.0, 180.0))
        await before.storage.async_save_data(force=True)
        after = HeatingDataCoordinator(hass, entry)
        await after.storage.async_load_data()
    assert after._collector.sample_count == 2
    assert after._collector.wind_direction() == before._collector.wind_direction()
    assert after._collector.wind_direction()[0] == 135


async def test_auto_log_csv_has_the_columns(mock_coordinator, tmp_path):
    async def run(func, *args):
        return func(*args)

    mock_coordinator.hass.async_add_executor_job.side_effect = run
    mock_coordinator.csv_auto_logging = True
    mock_coordinator.csv_hourly_path = str(tmp_path / "log.csv")
    mock_coordinator.energy_sensors = []
    row = {
        "timestamp": "t", "hour": 1, "temp": 1.0, "inertia_temp": 1.0,
        "effective_wind": 1.0, "wind_bucket": "normal", "actual_kwh": 1.0,
        "expected_kwh": 1.0, "deviation": 0.0, "auxiliary_active": False,
    }
    storage = StorageManager(mock_coordinator)
    await storage.append_hourly_log_csv(row)
    await storage.append_hourly_log_csv({**row, "wind_bearing": 0, "wind_steadiness": 0.9})
    with open(mock_coordinator.csv_hourly_path) as f:
        rows = list(csv.DictReader(f))
    assert [r["wind_bearing"] for r in rows] == ["", "0"]
    assert rows[1]["wind_steadiness"] == "0.9"
