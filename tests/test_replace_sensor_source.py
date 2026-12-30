"""``replace_sensor_source`` moves everything a unit owns, and saves it."""
from __future__ import annotations

import copy
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from custom_components.heating_analytics.coordinator import HeatingDataCoordinator
from custom_components.heating_analytics.observation import WeightedSmear

OLD, OTHER, NEW = "sensor.old", "sensor.other", "sensor.new"

UNIT_LISTS = (
    "energy_sensors",
    "aux_affected_entities",
    "screen_affected_entities",
    "solar_affected_entities",
)


def _entry_data(**extra):
    return {
        "balance_point": 17.0,
        "learning_rate": 0.1,
        "solar_enabled": True,
        "energy_sensors": [OLD, OTHER],
        **extra,
    }


def _full_entry_data():
    return _entry_data(
        aux_affected_entities=[OLD],
        screen_affected_entities=[OLD, OTHER],
        solar_affected_entities=[OLD],
        heat_source_types={OLD: "direct_electric"},
        track_c_enabled=True,
        mpc_managed_sensor=OLD,
    )


async def _replace(hass, data, prepare=lambda coord: None, *, state="1.0", **kwargs):
    """Run the service; returns (coordinator, saved entry data, saved storage).

    The saved entry is ``None`` when Home Assistant would not have written
    it: like the real ``async_update_entry``, an update equal to the data
    the entry already holds is dropped.
    """
    entry = MagicMock()
    entry.data = data
    saved = {"entry": None, "store": None}

    def update_entry(target, data):
        if target.data == data:
            return False
        saved["entry"] = copy.deepcopy(data)
        target.data = data
        return True

    async def save(payload):
        saved["store"] = json.loads(json.dumps(payload, default=str))

    hass.config_entries.async_update_entry = MagicMock(side_effect=update_entry)
    with patch("custom_components.heating_analytics.storage.Store") as store:
        store.return_value.async_load = AsyncMock(return_value={})
        store.return_value.async_save = AsyncMock(side_effect=save)
        coord = HeatingDataCoordinator(hass, entry)
        coord.async_refresh = AsyncMock()
        prepare(coord)
        with patch.object(hass, "states", MagicMock(
            get=lambda eid: state and SimpleNamespace(state=state, name=eid, attributes={})
        )):
            assert await coord.async_replace_sensor_source(OLD, NEW, **kwargs) is True
    return coord, saved["entry"], saved["store"]


async def test_config_entry_is_saved_with_the_new_sensor_everywhere(hass):
    _, entry, _ = await _replace(hass, _full_entry_data())

    assert entry is not None, "Home Assistant saw no change and saved nothing"
    # In place, so positional CSV columns keep their meaning.
    assert entry["energy_sensors"] == [NEW, OTHER]
    assert entry["aux_affected_entities"] == [NEW]
    assert entry["screen_affected_entities"] == [NEW, OTHER]
    assert entry["solar_affected_entities"] == [NEW]
    assert entry["mpc_managed_sensor"] == NEW
    assert entry["heat_source_types"] == {NEW: "direct_electric"}
    assert OLD not in json.dumps(entry)


async def test_running_coordinator_follows(hass):
    coord, _, _ = await _replace(hass, _full_entry_data())

    assert coord._aux_affected_set == {NEW}
    assert coord.is_solar_affected(NEW) and not coord.is_solar_affected(OLD)
    assert coord._screen_affected_set == {NEW, OTHER}
    assert coord.mpc_managed_sensor == NEW
    assert set(coord._unit_strategies) == {NEW, OTHER}
    assert isinstance(coord._unit_strategies[NEW], WeightedSmear)


async def test_absent_and_empty_lists_keep_their_meaning(hass):
    """Absent means every sensor, empty means none."""
    coord, entry, _ = await _replace(hass, _entry_data(solar_affected_entities=[]))

    assert entry["energy_sensors"] == [NEW, OTHER]
    assert "aux_affected_entities" not in entry
    assert "screen_affected_entities" not in entry
    assert entry["solar_affected_entities"] == []
    assert coord.aux_affected_entities == [NEW, OTHER]
    assert coord._aux_affected_set == {NEW, OTHER}
    assert not coord.is_solar_affected(NEW)


@pytest.mark.parametrize("key", UNIT_LISTS)
async def test_unit_outside_a_list_is_not_added_to_it(hass, key):
    data = _full_entry_data()
    if key != "energy_sensors":
        data[key] = [OTHER]
    _, entry, _ = await _replace(hass, data)
    assert entry[key] == ([NEW, OTHER] if key == "energy_sensors" else [OTHER])


async def test_no_saved_state_is_left_on_the_old_sensor(hass):
    """Seeds every per-unit store, then looks for the old id in what is saved."""
    stores = [
        "_correlation_data_per_unit", "_observation_counts",
        "_aux_coefficients_per_unit", "_solar_coefficients_per_unit",
        "_solar_coefficients_4d_per_unit", "_critical_elev_per_facade_per_unit",
        "_per_unit_min_base_thresholds", "_last_batch_fit_per_unit",
        "_tobit_sufficient_stats", "_learning_buffer_per_unit",
        "_learning_buffer_aux_per_unit", "_learning_buffer_solar_per_unit",
        "_learning_buffer_solar_4d_per_unit", "_unit_modes",
        "_daily_individual", "_lifetime_individual", "_daily_aux_breakdown",
        "_hourly_delta_per_unit", "_hourly_expected_per_unit",
        "_hourly_expected_base_per_unit", "_last_energy_values",
    ]

    def prepare(coord):
        # A per-unit store added later must be listed here, and migrated.
        found = {k for k, v in vars(coord).items() if k.endswith("_per_unit") and isinstance(v, dict)}
        found.discard("_shadow_learning_buffer_solar_per_unit")  # memory only, gone on reload
        assert found <= set(stores)
        for name in stores:
            getattr(coord, name)[OLD] = {"seed": name}
        coord._collector.aux_breakdown[OLD] = {"allocated": 1.0}
        coord._tobit_live_entities = frozenset({OLD})
        coord._heat_source_state = {"last_run": None, "units": {OLD: {}}}
        coord.forecast._midnight_forecast_snapshot = {
            "date": "2026-01-01", "kwh": 1.0,
            "unit_estimates": {OLD: 1.0}, "unit_modes": {OLD: "cooling"},
        }

    coord, _, stored = await _replace(hass, _full_entry_data(), prepare)

    for name in stores:
        if name != "_last_energy_values":  # reset on purpose: new baseline
            assert getattr(coord, name) == {NEW: {"seed": name}}, name
    assert stored is not None
    assert OLD not in json.dumps(stored)


async def test_new_meter_starts_from_its_own_reading(hass):
    coord, _, _ = await _replace(
        hass, _entry_data(), lambda c: c._last_energy_values.update({OLD: 5000.0})
    )
    assert coord._last_energy_values == {}


async def test_renamed_entity_keeps_its_reading_and_needs_no_state(hass):
    """The same meter: energy since the last update must still be counted."""
    coord, entry, stored = await _replace(
        hass,
        _entry_data(),
        lambda c: c._last_energy_values.update({OLD: 5000.0}),
        state=None,
        same_meter=True,
    )
    assert coord._last_energy_values == {NEW: 5000.0}
    assert stored["last_energy_values"] == {NEW: 5000.0}
    assert entry["energy_sensors"] == [NEW, OTHER]


class _EntityRegistry:
    def __init__(self, unique_ids, fail=False):
        self.entities = {
            f"{'select' if uid.endswith('_mode') else 'sensor'}.own_{i}": uid
            for i, uid in enumerate(unique_ids)
        }
        self.fail = fail

    def async_entries_for_config_entry(self, registry, entry_id):
        return [
            SimpleNamespace(entity_id=eid, domain=eid.split(".")[0], unique_id=uid)
            for eid, uid in self.entities.items()
        ]

    def async_get(self, hass):
        return self

    def async_get_entity_id(self, domain, platform, unique_id):
        assert platform == "heating_analytics"
        return next(
            (e for e, u in self.entities.items() if u == unique_id and e.startswith(domain)), None
        )

    def async_update_entity(self, entity_id, *, new_unique_id):
        if self.fail:
            raise ValueError("registry")
        self.entities[entity_id] = new_unique_id


async def _replace_with_registry(hass, registry):
    data = _full_entry_data()
    with patch("custom_components.heating_analytics.coordinator.er", registry):
        def prepare(coord):
            coord.entry.entry_id = "e"
            coord._correlation_data_per_unit = {OLD: {"0": {"normal": 1.0}}}
        return await _replace(hass, data, prepare)


async def test_the_units_own_entities_move_with_it(hass):
    untouched = [
        f"e_daily_{OLD}_other",  # a sensor whose id merely starts the same
        f"e_{OTHER}_mode",
        "e_energy_today",
    ]
    registry = _EntityRegistry(
        [f"e_daily_{OLD}", f"e_lifetime_{OLD}", f"e_{OLD}_mode", *untouched]
    )
    await _replace_with_registry(hass, registry)
    assert list(registry.entities.values()) == [
        f"e_daily_{NEW}", f"e_lifetime_{NEW}", f"e_{NEW}_mode", *untouched
    ]


async def test_an_entity_left_by_an_earlier_replacement_is_not_touched(hass):
    registry = _EntityRegistry([f"e_daily_{OLD}", f"e_daily_{NEW}", f"e_{OLD}_mode"])
    await _replace_with_registry(hass, registry)
    assert list(registry.entities.values()) == [
        f"e_daily_{OLD}", f"e_daily_{NEW}", f"e_{NEW}_mode"
    ]


async def test_a_registry_failure_does_not_stop_the_migration(hass):
    registry = _EntityRegistry([f"e_daily_{OLD}"], fail=True)
    coord, entry, stored = await _replace_with_registry(hass, registry)
    assert entry["energy_sensors"] == [NEW, OTHER]
    assert stored["correlation_data_per_unit"] == {NEW: {"0": {"normal": 1.0}}}


def test_every_per_unit_entity_takes_its_unique_id_from_the_shared_map():
    from custom_components.heating_analytics.helpers import unit_unique_ids
    from custom_components.heating_analytics.select import HeatingAnalyticsModeSelect
    from custom_components.heating_analytics.sensor import (
        HeatingDeviceDailySensor,
        HeatingDeviceLifetimeSensor,
    )

    coord = MagicMock()
    coord.entry.entry_id = "e"
    built = {
        HeatingDeviceDailySensor(coord, coord.entry, OLD)._attr_unique_id,
        HeatingDeviceLifetimeSensor(coord, coord.entry, OLD)._attr_unique_id,
        HeatingAnalyticsModeSelect(coord, OLD)._attr_unique_id,
    }
    assert built == set(unit_unique_ids("e", OLD).values()) == {
        f"e_daily_{OLD}", f"e_lifetime_{OLD}", f"e_{OLD}_mode"
    }
