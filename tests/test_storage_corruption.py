"""Test storage corruption resilience."""
import json
from unittest.mock import MagicMock, patch, AsyncMock
import pytest
from homeassistant.core import HomeAssistant
from homeassistant.helpers.update_coordinator import UpdateFailed
from custom_components.heating_analytics.storage import StorageManager

@pytest.mark.asyncio
async def test_a_store_that_cannot_be_read_stops_the_setup(hass: HomeAssistant):
    """Going on would start empty, and the next save would erase the history."""
    coordinator = MagicMock()
    # Mock hass manually as the fixture is behaving as async_generator in this context (weird pytest interaction)
    # or just use MagicMock for hass completely to avoid fixture complexity for unit test.
    mock_hass = MagicMock()
    coordinator.hass = mock_hass

    with patch("custom_components.heating_analytics.storage.Store") as mock_store_cls, \
            patch("custom_components.heating_analytics.storage.persistent_notification") as notify:
        mock_store = mock_store_cls.return_value
        mock_store.async_load = AsyncMock(side_effect=Exception("Corrupted JSON"))

        storage = StorageManager(coordinator)

        with pytest.raises(UpdateFailed, match="nothing is changed.*Corrupted JSON"):
            await storage.async_load_data()
        notify.async_create.assert_not_called()


@pytest.mark.asyncio
async def test_load_data_corrupt_file_notifies(hass: HomeAssistant):
    """Empty load with a .corrupt file beside the store: glob off the loop, notify."""
    coordinator = MagicMock()
    coordinator.entry.data = {}
    mock_hass = MagicMock()

    async def _executor(func, *args):
        return func(*args)

    mock_hass.async_add_executor_job = AsyncMock(side_effect=_executor)
    coordinator.hass = mock_hass

    with patch("custom_components.heating_analytics.storage.Store") as mock_store_cls, \
            patch("custom_components.heating_analytics.storage.persistent_notification") as notify, \
            patch("glob.glob", return_value=["/config/.storage/x.corrupt.1"]) as glob_mock:
        mock_store = mock_store_cls.return_value
        mock_store.async_load = AsyncMock(return_value=None)
        mock_store.path = "/config/.storage/x"

        storage = StorageManager(coordinator)
        await storage.async_load_data()

        glob_mock.assert_called_once_with("/config/.storage/x.corrupt*")
        mock_hass.async_add_executor_job.assert_any_call(glob_mock, "/config/.storage/x.corrupt*")
        notify.async_create.assert_called_once()
        assert notify.async_create.call_args[1]["notification_id"] == "heating_analytics_storage_corrupt"

@pytest.mark.asyncio
async def test_load_data_partial_missing(hass: HomeAssistant):
    """Test loading data when some keys are missing."""
    coordinator = MagicMock()

    coordinator.hass = MagicMock()
    coordinator._correlation_data = {}
    coordinator.forecast = MagicMock()
    coordinator.statistics = MagicMock()

    with patch("custom_components.heating_analytics.storage.Store") as mock_store_cls:
        mock_store = mock_store_cls.return_value
        mock_store.async_load = AsyncMock(return_value={
            "correlation_data": {"0": {"normal": 1.0}}
        })

        storage = StorageManager(coordinator)
        await storage.async_load_data()

        # Check that it loaded what was there
        assert coordinator._correlation_data == {"0": {"normal": 1.0}}

        # And defaults for others (not raising KeyError)
        # Verify _daily_history was NOT set back onto the coordinator (since it wasn't in storage)
        # Since coordinator is MagicMock, checking `hasattr` is tricky because it creates attributes on access.
        # Instead, we check if _daily_history equals what StorageManager sets it to (from dict) or if it remains unset/default.
        # But StorageManager sets `self.coordinator._daily_history = loaded_daily_history` where default is {}.
        # So it SHOULD be {} if missing from file.

        assert coordinator._daily_history == {}

@pytest.mark.asyncio
async def test_load_invalid_types(hass: HomeAssistant):
    """Test loading data with wrong types."""
    coordinator = MagicMock()
    coordinator.hass = MagicMock()
    coordinator._correlation_data = {}
    coordinator.forecast = MagicMock()
    coordinator.statistics = MagicMock()

    with patch("custom_components.heating_analytics.storage.Store") as mock_store_cls:
        mock_store = mock_store_cls.return_value
        # Correlation data should be dict, but file has list
        mock_store.async_load = AsyncMock(return_value={
            "correlation_data": [1, 2, 3]
        })

        storage = StorageManager(coordinator)
        await storage.async_load_data()

        # Should remain empty dict (default) because list is rejected
        assert coordinator._correlation_data == {}


# --- Part of the stored state cannot be used --------------------------------


@pytest.fixture
def broken(hass, tmp_path):
    """A coordinator whose storage file has 48 hours and one unusable field."""
    from tests.archive_helpers import clock, make_coordinator, make_log

    log = make_log(2)
    stored = {
        "correlation_data": {"0": {"normal": 1.0}},
        "hourly_log": log,
        "daily_history": {"2026-12-20": {"kwh": 40.0, "temp": 1.0}},
        "solar_optimizer_data": 5,  # read before the history
    }
    path = tmp_path / "store"
    path.write_text(json.dumps({"version": 10, "key": "x", "data": stored}))
    coord = make_coordinator(hass, tmp_path, [], archive=None)
    coord.storage._store.path = str(path)
    coord.storage._store.async_load = AsyncMock(return_value=json.loads(json.dumps(stored)))
    coord.storage._validate_external_path = str
    with clock(), patch("custom_components.heating_analytics.storage.persistent_notification") as notify:
        yield coord, path, log, notify


async def test_the_file_is_kept_and_can_be_restored(broken, tmp_path):
    coord, path, log, notify = broken
    await coord.storage.async_load_data()
    assert coord._hourly_log == []  # lost to this run, and to the next save
    [copy] = tmp_path.glob("heating_analytics_load_error_2026-12-26_*.json")
    assert copy.read_bytes() == path.read_bytes()
    assert str(copy) in notify.async_create.call_args[1]["message"]

    # Another start the same day does not replace it with what is left.
    path.write_text("{}")
    await coord.storage.async_load_data()
    assert len(list(tmp_path.glob("heating_analytics_load_error_*"))) == 1
    assert copy.read_bytes() != path.read_bytes()

    content = json.loads(copy.read_text())
    content["data"]["solar_optimizer_data"] = {}
    copy.write_text(json.dumps(content))
    await coord.async_restore_data(str(copy))
    assert coord._hourly_log == log
    assert coord._daily_history["2026-12-20"]["kwh"] == 40.0


async def test_without_a_copy_the_setup_stops(broken):
    coord, _path, _log, notify = broken
    with patch("custom_components.heating_analytics.storage.shutil.copy2", side_effect=OSError("disk full")):
        with pytest.raises(UpdateFailed, match="disk full"):
            await coord.storage.async_load_data()
    notify.async_create.assert_not_called()


# --- Ids that are no sensor any more ----------------------------------------


@pytest.mark.parametrize(("stored", "used"), [
    (["sensor.heater", "sensor.gone"], {"sensor.heater"}),
    (["sensor.gone"], set()),  # automatic, not "nobody"
])
async def test_the_tobit_list_drops_sensors_that_are_gone(hass, tmp_path, stored, used):
    from tests.archive_helpers import make_coordinator

    coord = make_coordinator(hass, tmp_path, [])
    coord.storage._store.async_load = AsyncMock(return_value={
        "correlation_data": {"0": {"normal": 1.0}}, "_tobit_default_applied": True,
        "experimental_tobit_live_learner": True, "tobit_live_entities": stored,
    })
    await coord.storage.async_load_data()
    assert coord._tobit_live_entities == used


async def test_the_tobit_service_refuses_an_unknown_sensor(hass, tmp_path, monkeypatch):
    import custom_components.heating_analytics as integration
    from tests.archive_helpers import make_coordinator

    coord = make_coordinator(hass, tmp_path, [])
    coord.storage._store.async_save = AsyncMock()
    monkeypatch.setattr(integration, "ServiceValidationError", LookupError)
    monkeypatch.setattr(integration, "_get_target_coordinator", lambda *_: coord)
    call = MagicMock(data={"entities": ["sensor.heater", "sensor.gone"]})
    with pytest.raises(LookupError, match="sensor.gone"):
        await integration.handle_set_tobit_live_entities(hass, call)
    assert coord._tobit_live_entities == frozenset()
    call.data["entities"].pop()
    await integration.handle_set_tobit_live_entities(hass, call)
    assert coord._tobit_live_entities == {"sensor.heater"}
