"""CSV import learns on the one inertia axis (the whole kernel, cut at a gap > tau).

Until 1.3.17 the hourly import learned on a flat mean of the last four CSV
rows whatever tau was, and the daily import on the raw hourly temperature
(the entries carried no ``inertia_temp``).
"""
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pytest

from custom_components.heating_analytics.helpers import inertia_temperatures
from custom_components.heating_analytics.storage import StorageManager
from tests.helpers import bind_trim, bind_inertia_axis

START = datetime(2023, 1, 1, 0, 0, tzinfo=timezone.utc)
# A day at 0 °C, then a step to 10 °C: four hours after the step a flat
# four-hour mean reads 10 °C, the tau = 12 kernel still reads far below it.
TEMPS = [0.0] * 24 + [10.0] * 6


@pytest.fixture(autouse=True)
def _after_the_imported_hours():
    """Only completed hours are imported, and the suite's clock stands at 2023-01-01 12:00."""
    now = datetime(2023, 2, 1, tzinfo=timezone.utc)
    with patch("custom_components.heating_analytics.storage.dt_util.now", return_value=now):
        yield


def _write_csv(tmp_path, temps, start=START):
    lines = ["timestamp,temperature,energy"]
    for i, temp in enumerate(temps):
        lines.append(f"{(start + timedelta(hours=i)).isoformat()},{temp},1.0")
    path = tmp_path / "import.csv"
    path.write_text("\n".join(lines) + "\n")
    return str(path)


def _setup(coordinator, *, daily: bool):
    bind_inertia_axis(coordinator, tau=12.0)
    coordinator.balance_point = 17.0
    coordinator.learning_rate = 0.1
    bind_trim(coordinator)
    coordinator.solar_enabled = False
    coordinator.daily_learning_mode = daily
    coordinator._learned_u_coefficient = None
    coordinator._calculate_effective_wind = MagicMock(return_value=0.0)
    coordinator._get_wind_bucket = MagicMock(return_value="normal")
    coordinator.learning.learn_from_historical_import = MagicMock(return_value="learned")
    coordinator._apply_strategies_to_global_model = MagicMock()
    coordinator._aggregate_daily_logs = MagicMock(return_value={})
    coordinator._backfill_daily_from_hourly = MagicMock()

    async def _executor(func, *args):
        return func(*args)

    coordinator.hass.async_add_executor_job = MagicMock(side_effect=_executor)
    storage = StorageManager(coordinator)
    storage.async_save_data = MagicMock(side_effect=_noop)
    return storage


async def _noop(*args, **kwargs):
    return None


def _expected_keys(coordinator, entries):
    values = inertia_temperatures(entries, coordinator.inertia_weights, coordinator.inertia_tau)
    return [str(int(round(v))) for v in values]


async def _import(storage, path):
    mapping = {"timestamp": "timestamp", "temperature": "temperature", "energy": "energy"}
    with patch.object(StorageManager, "_validate_external_path", side_effect=lambda p: p):
        await storage.import_csv_data(path, mapping)


@pytest.mark.asyncio
async def test_hourly_import_learns_on_the_inertia_axis(mock_coordinator, tmp_path):
    storage = _setup(mock_coordinator, daily=False)
    await _import(storage, _write_csv(tmp_path, TEMPS))

    learned = [c.kwargs["temp_key"] for c in
               mock_coordinator.learning.learn_from_historical_import.call_args_list]
    expected = _expected_keys(mock_coordinator, mock_coordinator._hourly_log)
    assert learned == expected

    # Four hours after the step: the old flat four-hour mean read 10 °C.
    assert learned[27] != "10"
    assert int(learned[27]) < 5

    # The entries carry the axis like live entries do.
    assert [e["temp_key"] for e in mock_coordinator._hourly_log] == expected
    assert all("inertia_temp" in e for e in mock_coordinator._hourly_log)


@pytest.mark.asyncio
async def test_daily_import_entries_carry_inertia(mock_coordinator, tmp_path):
    storage = _setup(mock_coordinator, daily=True)
    await _import(storage, _write_csv(tmp_path, TEMPS[:24] + [10.0] * 24))

    mock_coordinator.learning.learn_from_historical_import.assert_not_called()
    days = [c.args[0] for c in mock_coordinator._apply_strategies_to_global_model.call_args_list]
    assert len(days) == 2
    second_day = days[1]
    # Without inertia_temp the strategies fell back to the raw 10 °C.
    assert second_day[0]["inertia_temp"] < 5.0
    values = inertia_temperatures(
        days[0] + second_day, mock_coordinator.inertia_weights, mock_coordinator.inertia_tau
    )
    assert [e["inertia_temp"] for e in days[0] + second_day] == [round(v, 2) for v in values]


@pytest.mark.asyncio
async def test_import_is_warmed_up_by_the_logged_hours(mock_coordinator, tmp_path):
    storage = _setup(mock_coordinator, daily=False)
    mock_coordinator._hourly_log = [
        {"timestamp": (START + timedelta(hours=i)).isoformat(), "hour": i, "temp": -10.0}
        for i in range(24)
    ]
    await _import(storage, _write_csv(tmp_path, [10.0] * 3, start=START + timedelta(hours=24)))

    first = mock_coordinator.learning.learn_from_historical_import.call_args_list[0].kwargs
    # A cold logged day before the import pulls its first hour well below 10 °C.
    assert int(first["temp_key"]) < 0
