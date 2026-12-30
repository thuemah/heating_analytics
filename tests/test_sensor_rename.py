"""An energy sensor renamed in Home Assistant is followed automatically."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from custom_components.heating_analytics import sensor_rename
from custom_components.heating_analytics.const import DOMAIN

A, A2, A3, B, B2 = "sensor.a", "sensor.a2", "sensor.a3", "sensor.b", "sensor.b2"
FOLLOWERS = sensor_rename._FOLLOWERS


class _Home:
    """A config entry that unloads and sets up like Home Assistant's."""

    def __init__(self):
        self.listeners = []
        self.replaced = []
        self.reloads = 0
        self.during_reload = lambda: None
        self.tasks = []
        self.states = {A, B}
        self.entry = SimpleNamespace(
            entry_id="e1", data={"energy_sensors": [A, B]}, async_on_unload=self._on_unload
        )
        self.hass = MagicMock()
        self.hass.data = {DOMAIN: {}}
        self.hass.states.get.side_effect = lambda eid: eid if eid in self.states else None
        self.hass.bus.async_listen.side_effect = self._listen
        self.hass.async_create_task.side_effect = (
            lambda coro, name, eager_start: self.tasks.append(asyncio.ensure_future(coro))
        )
        self.hass.config_entries.async_reload.side_effect = self._reload
        self.setup()

    def _on_unload(self, func):
        self.unload_callback = func

    def _listen(self, event_type, listener, event_filter):
        self.listeners.append((listener, event_filter))
        return lambda: self.listeners.remove((listener, event_filter))

    def setup(self):
        self.hass.data[DOMAIN]["e1"] = SimpleNamespace(async_replace_sensor_source=self._replace)
        sensor_rename.async_follow_sensor_renames(self.hass, self.entry)

    def unload(self):
        self.hass.data[DOMAIN].clear()
        self.unload_callback()

    async def _reload(self, entry_id):
        self.reloads += 1
        self.unload()
        self.during_reload()
        await asyncio.sleep(0)
        self.setup()

    async def _replace(self, old, new, *, same_meter):
        assert same_meter is True
        sensors = self.entry.data["energy_sensors"]
        if old not in sensors or new in sensors:
            return False
        self.entry.data = {"energy_sensors": [new if s == old else s for s in sensors]}
        self.replaced.append((old, new))
        await asyncio.sleep(0)
        return True

    def rename(self, old, new, *, has_state=True):
        self.states.discard(old)
        if has_state:
            self.states.add(new)
        self.fire({"action": "update", "entity_id": new, "old_entity_id": old})

    def fire(self, data):
        for listener, event_filter in list(self.listeners):
            if event_filter(data):
                listener(SimpleNamespace(data=data))

    async def settle(self):
        while self.tasks:
            await self.tasks.pop(0)

    @property
    def sensors(self):
        return self.entry.data["energy_sensors"]


@pytest.fixture
def home():
    return _Home()


async def test_rename_replaces_and_reloads(home):
    home.rename(A, A2)
    await home.settle()
    assert home.sensors == [A2, B]
    assert home.reloads == 1


async def test_other_registry_events_are_ignored(home):
    home.rename("sensor.unrelated", "sensor.unrelated2")
    home.fire({"action": "update", "entity_id": A, "changes": {"name": None}})
    home.fire({"action": "remove", "entity_id": A})
    assert home.tasks == []


async def test_burst_is_one_reload(home):
    home.rename(A, A2)
    home.rename(B, B2)
    home.rename(A2, A3)
    await home.settle()
    assert home.sensors == [A3, B2]
    assert home.reloads == 1


async def test_rename_while_the_entry_reloads_is_not_lost(home):
    def once():
        home.during_reload = lambda: None
        home.rename(B, B2)

    home.during_reload = once
    home.rename(A, A2)
    await home.settle()
    assert home.sensors == [A2, B2]
    assert home.reloads == 2
    assert len(home.listeners) == 1


async def test_reload_waits_for_the_new_state(home):
    home.rename(A, A2, has_state=False)
    await asyncio.sleep(0.15)
    assert home.sensors == [A2, B]
    assert home.reloads == 0
    home.states.add(A2)
    await home.settle()
    assert home.reloads == 1


async def test_entity_that_never_gets_a_state_still_follows(home, monkeypatch):
    monkeypatch.setattr(sensor_rename, "STATE_WAIT_SECONDS", 0.2)
    home.rename(A, A2, has_state=False)
    await home.settle()
    assert home.sensors == [A2, B]
    assert home.reloads == 1


async def test_new_id_already_configured_changes_nothing(home):
    home.rename(A, B)
    await home.settle()
    assert home.sensors == [A, B]
    assert home.reloads == 0


async def test_unload_stops_listening(home):
    home.unload()
    assert home.listeners == []
    assert home.hass.data[FOLLOWERS] == {}


async def test_entry_that_fails_to_come_back_stops_listening(home):
    home.setup = lambda: None
    home.rename(A, A2)
    await home.settle()
    assert home.listeners == []
    assert home.hass.data[FOLLOWERS] == {}
