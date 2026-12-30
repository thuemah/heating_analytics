"""Follow an energy sensor whose entity id is changed in Home Assistant (#1101)."""
from __future__ import annotations

import asyncio
import logging

from homeassistant.config_entries import ConfigEntry
from homeassistant.core import Event, HomeAssistant, callback
from homeassistant.helpers import entity_registry as er

from .const import DOMAIN

_LOGGER = logging.getLogger(__name__)

_FOLLOWERS = f"{DOMAIN}_rename_followers"

# How long to wait for the renamed entity to appear before reloading.
STATE_WAIT_SECONDS = 10


class SensorRenameFollower:
    """Replaces a renamed energy sensor in one config entry and reloads it.

    Renames are queued and handled by one task.  The follower outlives the
    reload that task makes: renaming a device renames several sensors in a
    row, and one that comes during the reload would otherwise be missed.
    """

    def __init__(self, hass: HomeAssistant, entry: ConfigEntry) -> None:
        self.hass = hass
        self.entry = entry
        self._pending: list[tuple[str, str]] = []
        self._busy = False
        self._unsub = hass.bus.async_listen(
            er.EVENT_ENTITY_REGISTRY_UPDATED, self._on_update, event_filter=self._is_rename
        )

    @callback
    def _is_rename(self, event_data) -> bool:
        return "old_entity_id" in event_data

    @callback
    def _on_update(self, event: Event) -> None:
        old, new = event.data["old_entity_id"], event.data["entity_id"]
        # A sensor can be renamed again before the first rename is handled.
        configured = self.entry.data.get("energy_sensors", [])
        if old not in configured and old not in [renamed for _, renamed in self._pending]:
            return
        self._pending.append((old, new))
        if not self._busy:
            self._busy = True
            # Not a task of the entry: unloading waits for those, and this
            # one does the unloading.  Not started eagerly: that would run it
            # inside the registry update, before Home Assistant has moved the
            # entity, and before the other renames of the same burst.
            self.hass.async_create_task(
                self._work(), f"{DOMAIN} follow sensor rename", eager_start=False
            )

    async def _work(self) -> None:
        try:
            while self._pending:
                if await self._replace_pending():
                    await self.hass.config_entries.async_reload(self.entry.entry_id)
        finally:
            self._busy = False
            if self._coordinator is None:
                self._close()

    @property
    def _coordinator(self):
        return self.hass.data.get(DOMAIN, {}).get(self.entry.entry_id)

    async def _replace_pending(self) -> bool:
        """Handle the queued renames; ``True`` when the entry needs a reload."""
        renamed = set()
        for _ in range(int(STATE_WAIT_SECONDS * 10)):
            while self._pending:
                old, new = self._pending.pop(0)
                coordinator = self._coordinator
                if coordinator is None:
                    _LOGGER.warning("%s was renamed to %s while the entry was not loaded", old, new)
                elif await coordinator.async_replace_sensor_source(old, new, same_meter=True):
                    renamed.discard(old)
                    renamed.add(new)
            # The entity is added again under its new id a moment after the
            # event.  Wait for it: the reload names the unit's own entities
            # after it, and has only the bare entity id to use without it.
            if all(self.hass.states.get(entity_id) for entity_id in renamed):
                break
            await asyncio.sleep(0.1)
        return bool(renamed)

    @callback
    def async_entry_unloaded(self) -> None:
        if not self._busy:
            self._close()

    def _close(self) -> None:
        self._unsub()
        self.hass.data[_FOLLOWERS].pop(self.entry.entry_id, None)


def async_follow_sensor_renames(hass: HomeAssistant, entry: ConfigEntry) -> None:
    """Follow renames until the entry is unloaded."""
    followers = hass.data.setdefault(_FOLLOWERS, {})
    follower = followers.get(entry.entry_id)
    if follower is None:
        follower = followers[entry.entry_id] = SensorRenameFollower(hass, entry)
    entry.async_on_unload(follower.async_entry_unloaded)
