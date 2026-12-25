"""The "Download diagnostics" file: useful, private, and hard to break."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from custom_components.heating_analytics import diagnostics as platform
from custom_components.heating_analytics.const import DOMAIN
from custom_components.heating_analytics.coordinator import HeatingDataCoordinator

A, AB, STALE = "sensor.anna_room", "sensor.anna_room_floor", "sensor.garage"
PRIVATE = ("anna", "garage", "home_sweet", "/config/", "secret", "mpc-entry")


def _data():
    return {
        "name": "home_sweet home",
        "balance_point": 16.5,
        "solar_enabled": True,
        "energy_sensors": [A, AB],
        "aux_affected_entities": [AB],
        "solar_affected_entities": [A, STALE],
        "screen_affected_entities": [],
        "heat_source_types": {A: "direct_electric"},
        "mpc_managed_sensor": AB,
        "mpc_entry_id": "mpc-entry",
        "weather_entity": "weather.home_sweet",
        "outdoor_temp_sensor": "sensor.anna_outdoor",
        "outdoor_temp_source": "weather",
        "wind_source": "weather",
        "wind_gust_source": "weather",
        "wind_unit": "km/h",
        "csv_hourly_path": "/config/anna.csv",
        "added_later": "secret",
    }


def _log(hours):
    now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    return [
        {
            "timestamp": (t := now - timedelta(hours=hours - i)).isoformat(),
            "hour": t.hour, "temp": 5.0, "temp_key": "5", "inertia_temp": 5.0,
            "effective_wind": 2.0, "wind_bucket": "normal", "tdd": 0.48,
            "actual_kwh": 1.234, "expected_kwh": 1.1, "solar_factor": 0.0,
            "auxiliary_active": False, "learning_status": "active",
            "unit_breakdown": {A: 1.234}, "units_reporting": [A],
            "unit_modes": {AB: "off"}, "dni_dhi_source": "native",
        }
        for i in range(hours)
    ]


@pytest.fixture
def setup(hass):
    entry = MagicMock(entry_id="e1")
    entry.data = _data()
    with patch("custom_components.heating_analytics.storage.Store") as store:
        store.return_value.async_load = AsyncMock(return_value={})
        coord = HeatingDataCoordinator(hass, entry)
    coord._hourly_log = _log(48)
    del coord._hourly_log[10]
    coord._correlation_data = {"-5": {"normal": 2.0}, "5": {"normal": 1.0, "high_wind": 1.2}}
    coord._correlation_data_per_unit = {A: {"5": {"normal": 1.0}}}
    coord._observation_counts = {A: {"5": {"normal": 40}}}
    coord._solar_coefficients_per_unit = {A: {"heating": {"s": 0.4, "e": float("nan"), "w": 0.0}}}
    coord._daily_history = {"2026-01-01": {"kwh": 1.0, "balance_point": 16.5}}
    states = {
        A: SimpleNamespace(state="12.0", attributes={"unit_of_measurement": "kWh", "friendly_name": "Anna"}),
        "weather.home_sweet": SimpleNamespace(state="cloudy", attributes={"temperature": 1, "cloud_coverage": 0}),
    }
    hass.data = {DOMAIN: {"e1": coord}}
    with patch.object(hass, "states", MagicMock(get=states.get)):
        yield hass, entry, coord


async def _download(hass, entry):
    result = await platform.async_get_config_entry_diagnostics(hass, entry)
    return result, json.dumps(result, allow_nan=False)


async def test_every_section_is_produced(setup):
    hass, entry, _ = setup
    result, _ = await _download(hass, entry)

    assert result["loaded"] is True
    assert not [k for k, v in result.items() if isinstance(v, dict) and "error" in v]
    assert result["config"]["balance_point"] == 16.5
    assert result["config"]["wind_unit"] == "km/h"
    assert result["weather"]["primary"]["attributes_present"]["cloud_coverage"] is True
    assert result["weather"]["primary"]["attributes_present"]["wind_bearing"] is False
    assert result["weather"]["secondary"] is None
    assert result["model"]["global_buckets"] == {
        "count": {"normal": 2, "high_wind": 1}, "temp_min": -5, "temp_max": 5,
    }
    assert result["units"]["unit_0"]["observations"] == 40
    assert result["units"]["unit_0"]["heat_source"]["type"] == "direct_electric"
    assert result["units"]["unit_1"]["sensor"]["exists"] is False
    assert result["hourly_log"]["entries"] == 47
    assert result["hourly_log"]["missing_hours"] == 1
    assert result["hourly_log"]["unit_hours"] == {
        "unit_0": {"reporting": 47}, "unit_1": {"reporting": 0, "off": 47},
    }
    assert result["daily_history"]["days"] == 1
    assert "verdict" in result["four_d_readiness"]
    assert "verdict" in result["diagnose_model_summary"]


async def test_nothing_private_is_in_the_file(setup):
    hass, entry, _ = setup
    result, text = await _download(hass, entry)

    for word in PRIVATE:
        assert word not in text.lower(), word
    assert "1.234" not in text  # hourly consumption
    config = result["config"]
    assert config["energy_sensors"] == ["unit_0", "unit_1"]
    # A list that still holds an id which is no unit is worth seeing.
    assert config["solar_affected_entities"] == ["unit_0", "not_a_unit_0"]
    assert config["mpc_managed_sensor"] == "unit_1"
    assert config["added_later"] == "**REDACTED**"


async def test_a_broken_section_does_not_stop_the_rest(setup):
    hass, entry, coord = setup
    coord.diagnose_model = MagicMock(side_effect=ValueError(f"bad data for {STALE}"))
    result, text = await _download(hass, entry)
    assert result["diagnose_model_summary"] == {"error": "ValueError"}
    assert result["hourly_log"]["entries"] == 47
    assert "garage" not in text


async def test_empty_and_unloaded_entries(setup):
    hass, entry, coord = setup
    coord._hourly_log = []
    coord._daily_history = {}
    coord._correlation_data = {}
    result, _ = await _download(hass, entry)
    assert not [k for k, v in result.items() if isinstance(v, dict) and "error" in v]

    hass.data = {}
    result, _ = await _download(hass, entry)
    assert result["loaded"] is False
    assert set(result) == {"config", "loaded"}


async def test_download_changes_nothing(setup):
    hass, entry, coord = setup
    before = json.dumps([coord._hourly_log, coord._daily_history, coord._correlation_data,
                         coord._correlation_data_per_unit, coord._solar_coefficients_per_unit,
                         coord._observation_counts, entry.data])
    await _download(hass, entry)
    after = json.dumps([coord._hourly_log, coord._daily_history, coord._correlation_data,
                        coord._correlation_data_per_unit, coord._solar_coefficients_per_unit,
                        coord._observation_counts, entry.data])
    assert after == before
