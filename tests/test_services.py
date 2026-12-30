"""Test integration services."""
import re
from pathlib import Path
from unittest.mock import MagicMock, patch, AsyncMock
import pytest
import voluptuous as vol
from custom_components import heating_analytics
from custom_components.heating_analytics import (
    SERVICE_EXIT_COOLDOWN,
    SERVICES,
    async_setup_entry,
    async_unload_entry,
)
from custom_components.heating_analytics.const import DOMAIN

@pytest.fixture
def mock_entry():
    entry = MagicMock()
    entry.entry_id = "test_entry"
    entry.data = {
        "outdoor_temp_sensor": "sensor.temp",
        "energy_sensors": ["sensor.heater"]
    }
    return entry

@pytest.mark.asyncio
async def test_exit_cooldown_service_registration(hass, mock_entry):
    """Test that the exit_cooldown service is registered."""
    hass.data = {}

    # Mock services register
    hass.services.async_register = MagicMock()
    # Mock async_forward_entry_setups
    hass.config_entries.async_forward_entry_setups = AsyncMock()

    with patch("custom_components.heating_analytics.HeatingDataCoordinator") as mock_coord_cls:
        mock_coord = mock_coord_cls.return_value
        mock_coord.async_config_entry_first_refresh = AsyncMock()
        mock_coord.storage = MagicMock()
        mock_coord.storage.async_load_data = AsyncMock()

        await async_setup_entry(hass, mock_entry)

        # Check if async_register was called with SERVICE_EXIT_COOLDOWN
        # We look for a call where args[1] == SERVICE_EXIT_COOLDOWN
        found = False
        for call in hass.services.async_register.call_args_list:
            if call.args[0] == DOMAIN and call.args[1] == SERVICE_EXIT_COOLDOWN:
                found = True
                break

        assert found, "SERVICE_EXIT_COOLDOWN was not registered"

@pytest.mark.asyncio
async def test_exit_cooldown_service_call(hass, mock_entry):
    """Test that calling the service invokes the coordinator method."""
    hass.data = {}

    # Capture the handler function
    handler = None
    def mock_register(domain, service, callback, schema=None, **kwargs):
        nonlocal handler
        if domain == DOMAIN and service == SERVICE_EXIT_COOLDOWN:
            handler = callback

    hass.services.async_register = MagicMock(side_effect=mock_register)
    # Mock async_forward_entry_setups
    hass.config_entries.async_forward_entry_setups = AsyncMock()

    with patch("custom_components.heating_analytics.HeatingDataCoordinator") as mock_coord_cls:
        mock_coord = mock_coord_cls.return_value
        mock_coord.async_config_entry_first_refresh = AsyncMock()
        mock_coord.storage = MagicMock()
        mock_coord.storage.async_load_data = AsyncMock()
        mock_coord.async_exit_cooldown = AsyncMock()

        # Patch _get_coordinators to bypass isinstance check on Mock object
        with patch("custom_components.heating_analytics._get_coordinators", return_value=[mock_coord]):
            await async_setup_entry(hass, mock_entry)

            assert handler is not None, "Service handler was not captured"

            # Simulate Service Call (no entity_id → first-available fallback)
            call = MagicMock()
            call.data = {}
            await handler(call)

            # Verify coordinator method called
            mock_coord.async_exit_cooldown.assert_awaited_once()


# ---------------------------------------------------------------------------
# The service table drives both registration and removal
# ---------------------------------------------------------------------------


def _entry(entry_id):
    entry = MagicMock()
    entry.entry_id = entry_id
    return entry


@pytest.fixture
def service_hass(hass):
    """hass whose ``registered`` list mirrors register / remove calls."""
    hass.data = {}
    hass.config_entries.async_forward_entry_setups = AsyncMock()
    hass.config_entries.async_unload_platforms = AsyncMock(return_value=True)
    hass.registered = []
    hass.services.async_register = MagicMock(
        side_effect=lambda domain, name, handler, **kwargs: hass.registered.append(name)
    )
    hass.services.async_remove = MagicMock(
        side_effect=lambda domain, name: hass.registered.remove(name)
    )
    with patch("custom_components.heating_analytics.HeatingDataCoordinator") as coord_cls:
        coord_cls.return_value.async_config_entry_first_refresh = AsyncMock()
        coord_cls.return_value._async_save_data = AsyncMock()
        yield hass


@pytest.mark.asyncio
async def test_setup_registers_every_service_and_last_unload_removes_them(service_hass):
    entry = _entry("a")
    await async_setup_entry(service_hass, entry)

    assert service_hass.registered == [row[0] for row in SERVICES]
    for call, (name, handler, schema, supports_response) in zip(
        service_hass.services.async_register.call_args_list, SERVICES, strict=True
    ):
        assert call.args[:2] == (DOMAIN, name)
        assert call.args[2].func is handler
        assert call.args[2].args == (service_hass,)
        assert call.kwargs == {"schema": schema, "supports_response": supports_response}

    assert await async_unload_entry(service_hass, entry)
    assert service_hass.registered == []
    assert all(c.args[0] == DOMAIN for c in service_hass.services.async_remove.call_args_list)


@pytest.mark.asyncio
async def test_services_stay_while_another_entry_remains(service_hass):
    first, second = _entry("a"), _entry("b")
    await async_setup_entry(service_hass, first)
    await async_setup_entry(service_hass, second)

    assert await async_unload_entry(service_hass, first)
    service_hass.services.async_remove.assert_not_called()

    assert await async_unload_entry(service_hass, second)
    assert service_hass.services.async_remove.call_count == len(SERVICES)


@pytest.mark.asyncio
async def test_failed_platform_unload_keeps_services(service_hass):
    entry = _entry("a")
    await async_setup_entry(service_hass, entry)
    service_hass.config_entries.async_unload_platforms.return_value = False

    assert not await async_unload_entry(service_hass, entry)
    service_hass.services.async_remove.assert_not_called()


def test_service_table_matches_services_yaml():
    text = (Path(heating_analytics.__file__).parent / "services.yaml").read_text(encoding="utf-8")
    documented = re.findall(r"^(\w+):", text, flags=re.MULTILINE)
    assert sorted(row[0] for row in SERVICES) == sorted(documented)
