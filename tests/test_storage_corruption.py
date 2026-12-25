"""Test storage corruption resilience."""
from unittest.mock import MagicMock, patch, AsyncMock
import pytest
from homeassistant.core import HomeAssistant
from custom_components.heating_analytics.storage import StorageManager

@pytest.mark.asyncio
async def test_load_data_corrupted_json(hass: HomeAssistant):
    """Test loading data when JSON is corrupted."""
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

        # Run load
        await storage.async_load_data()

        # Should catch exception and notify
        notify.async_create.assert_called_once()
        assert notify.async_create.call_args[0][0] is mock_hass
        assert "Heating Analytics: Data Load Error" in notify.async_create.call_args[1]["title"]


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
