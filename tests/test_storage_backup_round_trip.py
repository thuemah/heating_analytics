"""Backup and restore, on a real coordinator.

``async_save_data`` and ``async_backup_data`` write the same payload, minus
``storage._NOT_IN_BACKUP``.  They used to keep a field list each: the backup
had lost the unit modes, the learned U-coefficient and the screen
preferences, and a restore then wiped them.

``test_every_saved_field_is_restored_or_excluded`` is the guard for the next
field.  When it fails for a field you just added to ``_build_payload``:
restore the field in ``async_restore_data`` and give it a value in
``_populate`` below, or name it in ``_NOT_IN_BACKUP`` if it only describes
the moment it was saved.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from custom_components.heating_analytics.const import (
    ATTR_FORECAST_TODAY,
    ATTR_LAST_HOUR_ACTUAL,
    ATTR_LAST_HOUR_DEVIATION,
    ATTR_LAST_HOUR_DEVIATION_PCT,
    ATTR_LAST_HOUR_EXPECTED,
    ATTR_PREDICTED,
    ATTR_TDD,
    ATTR_TDD_DAILY_STABLE,
    ATTR_TEMP_FORECAST_TODAY,
    MODE_COOLING,
    MODE_DHW,
    SOLAR_MODEL_VERSION,
)
from custom_components.heating_analytics.coordinator import HeatingDataCoordinator
from custom_components.heating_analytics.storage import _NOT_IN_BACKUP

HEATER, AC, TANK = "sensor.heater", "sensor.ac", "sensor.tank"
UNITS = [HEATER, AC, TANK]
BACKUP_TIME = datetime(2026, 11, 1, 14, 40, tzinfo=timezone.utc)
RESTORE_TIME = datetime(2026, 11, 5, 9, 10, tzinfo=timezone.utc)

# Describe the file itself; written fresh on every save.
STAMPS = {"last_save_date", "last_updated", "battery_model"}


def _coordinator(hass) -> HeatingDataCoordinator:
    entry = MagicMock()
    entry.entry_id = "test_entry"
    entry.data = {
        "balance_point": 17.0, "learning_rate": 0.1,
        "weather_entity": "weather.a", "energy_sensors": list(UNITS),
        "outdoor_temp_source": "weather", "wind_source": "weather",
        "wind_gust_source": "weather",
    }
    with patch("custom_components.heating_analytics.storage.Store") as store:
        store.return_value.async_save = AsyncMock()
        coord = HeatingDataCoordinator(hass, entry)
    coord._is_loaded = True
    coord.storage.append_hourly_log_csv = AsyncMock()
    return coord


@pytest.fixture
def backup_hass(hass, tmp_path):
    async def run(fn, *args):
        return fn(*args)

    hass.async_add_executor_job = run
    hass.config.path.return_value = str(tmp_path)
    hass.config.is_allowed_path.return_value = False
    return hass


def _at(now):
    """Clock for storage and coordinator (they share one ``dt_util`` mock)."""
    return patch("custom_components.heating_analytics.storage.dt_util.now", return_value=now)


def _populate(coord, now=BACKUP_TIME) -> None:
    """Give every saved field a value a fresh coordinator does not have."""
    solar = {"heating": {"s": 0.4, "e": 0.1, "w": 0.2}, "cooling": {"s": 0.3, "e": 0.0, "w": 0.1}}
    solar_4d = {"heating": {"s": 0.4, "e": 0.1, "w": 0.2, "diffuse": 0.3, "learned": True}}
    forecast_item = {"datetime": now.isoformat(), "temperature": 4.0, "wind_speed": 2.0}

    coord._correlation_data.update({"4": {"normal": 1.5}})
    coord._correlation_data_per_unit = {HEATER: {"4": {"normal": 1.1}}, AC: {"25": {"cooling": 0.6}}}
    coord._observation_counts = {HEATER: {"4": {"normal": 12}}}
    coord._learning_buffer_per_unit = {HEATER: {"3": {"normal": [1.0, 1.2]}}}
    coord._learning_buffer_global = {"3": {"normal": [1.4, 1.6]}}
    coord._learning_buffer_aux_per_unit = {HEATER: {"3": {"normal": [0.2]}}}
    coord._learning_buffer_solar_per_unit = {
        HEATER: {"heating": [(0.5, 0.0, 0.1, 0.3)], "cooling": [(0.4, 0.2, 0.0, 0.2)]}
    }
    coord._learning_buffer_solar_4d_per_unit = {HEATER: {"heating": [[0.5, 0.0, 0.1, 0.2, 0.3]]}}
    coord._aux_coefficients = {"4": {"normal": 0.7}}
    coord._aux_coefficients_per_unit = {HEATER: {"4": {"normal": 0.5}}}
    coord._solar_coefficients_per_unit = {HEATER: solar}
    coord._solar_coefficients_4d_per_unit = {HEATER: solar_4d}
    coord._critical_elev_per_facade_per_unit = {
        HEATER: {f: {"low": 6.0, "high": None} for f in ("s", "e", "w")}
    }
    coord._per_unit_min_base_thresholds = {HEATER: 0.08}
    coord._last_batch_fit_per_unit = {HEATER: {"heating": {"n": 30}}}
    coord._heat_source_state = {"last_run": now.isoformat(), "units": {AC: {"inferred": "reversible_heat_pump"}}}
    coord._tobit_sufficient_stats = {
        HEATER: {"heating": {"samples": [], "solar_model_version": SOLAR_MODEL_VERSION}}
    }
    coord._experimental_tobit_live_learner = not coord._experimental_tobit_live_learner
    coord._tobit_default_applied = not coord._tobit_default_applied
    coord._tobit_live_entities = frozenset({HEATER})
    coord._learned_u_coefficient = coord.data["learned_u_coefficient"] = 0.31
    coord._unit_modes = {AC: MODE_COOLING, TANK: MODE_DHW}
    coord.solar_optimizer.set_data({"model": {"heat": {"180": {"30": 60.0}}}})
    coord.learning_enabled = False
    coord.learning_rate = 0.07
    coord.auxiliary_heating_active = True
    coord.solar_correction_percent = 40.0
    coord._aux_cooldown_active = True
    coord._aux_cooldown_start_time = now

    logged = (now - timedelta(hours=1)).replace(minute=0)
    coord._hourly_log = [{
        "timestamp": logged.isoformat(), "hour": logged.hour, "temp": 4.0, "tdd": 0.5,
        "actual_kwh": 1.4, "expected_kwh": 1.5, "effective_wind": 2.0,
        "unit_breakdown": {HEATER: 1.4},
    }]
    coord._daily_history = {"2026-10-31": {"kwh": 33.0, "temp": 5.0, "tdd": 12.0, "balance_point": 17.0}}
    coord._invalid_periods = [{
        "entity_id": HEATER, "start": "2026-10-31T00:00:00+00:00",
        "end": "2026-10-31T12:00:00+00:00", "note": "loose clamp",
        "marked_at": "2026-11-01T09:00:00+00:00",
    }]
    coord.refresh_invalid_periods()
    coord._accumulated_energy_today = 19.0
    coord._daily_individual = {HEATER: 19.0}
    coord._daily_aux_breakdown = {HEATER: {"allocated": 0.4, "overflow": 0.0}}
    coord._lifetime_individual = {HEATER: 5400.0}
    coord._solar_battery_state = 0.11
    coord._solar_carryover_state = 0.12
    coord._potential_battery_s, coord._potential_battery_e, coord._potential_battery_w = 0.13, 0.14, 0.15
    coord.data.update({
        ATTR_TDD: 7.0, ATTR_TDD_DAILY_STABLE: 11.0, ATTR_TEMP_FORECAST_TODAY: 4.5,
        ATTR_FORECAST_TODAY: 31.0, ATTR_PREDICTED: 32.0,
        ATTR_LAST_HOUR_ACTUAL: 1.4, ATTR_LAST_HOUR_EXPECTED: 1.5,
        ATTR_LAST_HOUR_DEVIATION: -0.1, ATTR_LAST_HOUR_DEVIATION_PCT: -6.7,
        "current_model_rate": 1.5, "current_unit_breakdown": {HEATER: {"net_kwh": 1.5}},
        "current_aux_impact_rate": 0.2, "current_calc_temp": 4.2,
    })
    coord._last_midnight_indoor_temp = 21.5

    forecast = coord.forecast
    forecast._forecast_history = [{"date": "2026-10-31", "forecast_kwh": 30.0, "actual_kwh": 33.0, "source": "primary"}]
    forecast._week_plan_history = [{"made_on": "2026-10-31", "planned_kwh": [30.0] * 7}]
    forecast._midnight_forecast_snapshot = {"date": now.date().isoformat(), "kwh": 31.0}
    forecast._cached_forecast_date = now.date().isoformat()
    forecast._last_live_update = now
    for attr in (
        "_reference_forecast", "_primary_reference_forecast", "_secondary_reference_forecast",
        "_live_forecast", "_cached_long_term_hourly", "_cached_long_term_daily",
    ):
        setattr(forecast, attr, [dict(forecast_item)])

    collector = coord._collector
    collector.energy_hour, collector.expected_energy_hour = 1.9, 1.0
    collector.aux_impact_hour, collector.orphaned_aux = 0.1, 0.05
    collector.aux_breakdown = {HEATER: {"allocated": 0.1, "overflow": 0.0}}
    collector.delta_per_unit[HEATER] = 1.9
    collector.expected_per_unit[HEATER] = 1.0
    collector.last_minute_processed = now.minute
    collector.start_time = now.replace(minute=0)
    collector.temp_sum, collector.wind_sum, collector.sample_count = 160.0, 80.0, 40
    coord._accumulation_start_time = now.replace(minute=0)
    coord._last_hour_processed = now.hour
    coord._last_hour_start = now.replace(minute=0)
    coord._last_energy_values = {HEATER: 1000.0}


async def _saved(coord, now) -> dict:
    """What ``async_save_data`` writes, through JSON like the real Store."""
    with _at(now):
        await coord.storage.async_save_data(force=True)
    return json.loads(json.dumps(coord.storage._store.async_save.await_args.args[0]))


async def _backup(coord, path) -> dict:
    with _at(BACKUP_TIME):
        await coord.storage.async_backup_data(str(path))
    return json.loads(path.read_text())


async def _restore(coord, path) -> None:
    with _at(RESTORE_TIME):
        await coord.storage.async_restore_data(str(path))


async def test_every_saved_field_is_restored_or_excluded(backup_hass, tmp_path):
    source, target = _coordinator(backup_hass), _coordinator(backup_hass)
    fresh = await _saved(target, RESTORE_TIME)
    _populate(source)
    saved = await _saved(source, BACKUP_TIME)
    assert _NOT_IN_BACKUP <= saved.keys(), "excluded, but no longer saved"

    durable = saved.keys() - _NOT_IN_BACKUP - STAMPS
    unpopulated = {k for k in durable if saved[k] == fresh[k]}
    assert not unpopulated, "give these a value in _populate, or the check below proves nothing"

    backup = await _backup(source, tmp_path / "backup.json")
    assert backup.keys() == saved.keys() - _NOT_IN_BACKUP

    await _restore(target, tmp_path / "backup.json")
    restored = await _saved(target, RESTORE_TIME)
    lost = {k: (saved[k], restored[k]) for k in durable if restored[k] != saved[k]}
    assert not lost, "saved and backed up, but async_restore_data does not bring it back"


async def test_modes_learned_u_and_screen_preferences_round_trip(backup_hass, tmp_path):
    """The reported loss: AC and hot-water tank came back as heating."""
    source, target = _coordinator(backup_hass), _coordinator(backup_hass)
    _populate(source)
    await _backup(source, tmp_path / "backup.json")
    await _restore(target, tmp_path / "backup.json")

    assert target.get_unit_mode(AC) == MODE_COOLING
    assert target.get_unit_mode(TANK) == MODE_DHW
    assert target._learned_u_coefficient == target.data["learned_u_coefficient"] == 0.31
    assert target.solar_optimizer.get_data() == source.solar_optimizer.get_data()


async def test_cooling_solar_model_survives_the_migration_chain(backup_hass, tmp_path):
    """Restore runs every migration on every file.  The pre-v3 step took the
    heating/cooling split for its own temperature-keyed shape: it kept the
    heating coefficients for both and pooled the samples."""
    source, target = _coordinator(backup_hass), _coordinator(backup_hass)
    _populate(source)
    await _backup(source, tmp_path / "backup.json")
    await _restore(target, tmp_path / "backup.json")

    assert target._solar_coefficients_per_unit == source._solar_coefficients_per_unit
    # Tuples again after JSON: the solar learners unpack them.
    assert target._learning_buffer_solar_per_unit == source._learning_buffer_solar_per_unit


async def test_old_backup_keeps_what_it_does_not_contain(backup_hass, tmp_path):
    """A file from before these fields were backed up has no opinion on them."""
    path = tmp_path / "old.json"
    path.write_text(json.dumps({
        "correlation_data": {"0": {"normal": 2.2}}, "daily_history": {}, "hourly_log": [],
    }))
    coord = _coordinator(backup_hass)
    _populate(coord, RESTORE_TIME)
    kept = {
        "unit_modes", "learned_u_coefficient", "solar_optimizer_data",
        "learning_buffer_global", "forecast_history", "week_plan_history",
        "last_midnight_indoor_temp",
    }
    before = await _saved(coord, RESTORE_TIME)
    await _restore(coord, path)
    after = await _saved(coord, RESTORE_TIME)

    assert after["correlation_data"] == {"0": {"normal": 2.2}}  # the restore ran
    assert {k: after[k] for k in kept} == {k: before[k] for k in kept}
    assert coord.data["learned_u_coefficient"] == 0.31


class TestRestoringAnOldBackupMidHour:
    """Restored four days later, ten minutes into an hour."""

    # Older versions backed up the hour in progress and the forecast; the
    # ``last_*`` markers never were, but must do no harm in a file either.
    OLD_FILE_EXTRAS = {
        "accumulated_energy_hour": 1.9,
        "accumulated_expected_energy_hour": 1.0,
        "hourly_delta_per_unit": {HEATER: 1.9},
        "accumulation_start_time": "2026-11-01T14:00:00+00:00",
        "last_energy_values": {HEATER: 1000.0},
        "last_hour_processed": 14,
        "last_hour_start": "2026-11-01T14:00:00+00:00",
        "last_minute_processed": 40,
        "cached_long_term_hourly": [{"datetime": "2026-11-01T14:00:00+00:00", "temperature": -20.0}],
        "cached_long_term_daily": [{"datetime": "2026-11-01", "temperature": -20.0}],
        "cached_forecast_date": "2026-11-01",
        "forecast_today": 99.0,
        "temp_forecast_today": -20.0,
    }

    @staticmethod
    async def _tick(coord, meter, now):
        states = {
            "weather.a": SimpleNamespace(
                name="weather.a", state="cloudy",
                attributes={"temperature": 6.0, "wind_speed": 2.0, "wind_speed_unit": "m/s"},
            ),
            HEATER: SimpleNamespace(
                name=HEATER, state=str(meter), attributes={"unit_of_measurement": "kWh"},
            ),
        }
        with _at(now), patch.object(coord.hass, "states", MagicMock(get=states.get)):
            await coord._async_update_data()

    @pytest.mark.parametrize("written_by_old_version", [False, True])
    async def test_only_the_real_hour_is_logged(self, backup_hass, tmp_path, written_by_old_version):
        source, coord = _coordinator(backup_hass), _coordinator(backup_hass)
        _populate(source)
        source.learning_enabled = True
        source.auxiliary_heating_active = source._aux_cooldown_active = False
        path = tmp_path / "backup.json"
        backup = await _backup(source, path)
        if written_by_old_version:
            path.write_text(json.dumps({**backup, **self.OLD_FILE_EXTRAS}))
        coord.forecast.update_daily_forecast = AsyncMock()
        coord._correlation_data.update(source._correlation_data)  # same model before and after

        # The meter has moved 1.5 kWh since the backup's last reading: below
        # max_energy_delta, so an old baseline would book it on this hour.
        nine = RESTORE_TIME.replace(minute=0)
        await self._tick(coord, 1001.5, nine)
        await self._tick(coord, 1001.6, nine + timedelta(minutes=9))
        await _restore(coord, path)
        for minute, meter in ((11, 1001.7), (30, 1001.8), (59, 1001.9)):
            await self._tick(coord, meter, nine + timedelta(minutes=minute))
            assert len(coord._hourly_log) == 1, "no hour ended, so none may be logged"
        await self._tick(coord, 1001.9, nine + timedelta(hours=1))

        restored, new = coord._hourly_log
        assert restored["timestamp"] == "2026-11-01T13:00:00+00:00"
        assert new["timestamp"] == nine.isoformat()
        assert new["actual_kwh"] == pytest.approx(0.4)
        assert new["unit_breakdown"] == {HEATER: pytest.approx(0.4)}
        # One hour of the prediction, not the backup's part added on top.
        assert new["expected_kwh"] == pytest.approx(coord.data["current_model_rate"], abs=0.1)

    async def test_todays_forecast_survives(self, backup_hass, tmp_path):
        coord = _coordinator(backup_hass)
        _populate(coord, RESTORE_TIME)
        path = tmp_path / "old.json"
        path.write_text(json.dumps({"correlation_data": {}, "daily_history": {}, **self.OLD_FILE_EXTRAS}))
        keys = [
            "reference_forecast", "live_forecast", "midnight_forecast_snapshot",
            "cached_daily_forecast", "cached_long_term_daily", "cached_forecast_date",
            "forecast_today", "temp_forecast_today",
        ]
        before = await _saved(coord, RESTORE_TIME)
        await _restore(coord, path)
        after = await _saved(coord, RESTORE_TIME)
        assert {k: after[k] for k in keys} == {k: before[k] for k in keys}
