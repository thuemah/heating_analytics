"""The "Download diagnostics" file for a config entry.

Home Assistant looks the function up in ``diagnostics.py``, which re-exports
it from here.  The file is made to be attached to public bug reports:

* Nothing that names the home or the user is in it.  Units are numbered in
  sensor order (``unit_0``, the numbering the CSV files use); every text
  setting is redacted unless it is one of a fixed set of choices, so a
  setting added later is private until someone decides otherwise.
* It holds counts, ranges and learned coefficients, not the hourly
  consumption itself, which shows when people are at home.
* A section that fails reports its error and the rest is still produced: the
  file is needed most when something is broken.
"""
from __future__ import annotations

import logging
import math
import re
from collections import Counter
from collections.abc import Callable
from typing import Any

from .const import (
    CONF_AUX_AFFECTED_ENTITIES,
    CONF_HEAT_SOURCE_TYPES,
    CONF_MPC_MANAGED_SENSOR,
    CONF_OUTDOOR_TEMP_SOURCE,
    CONF_SCREEN_AFFECTED_ENTITIES,
    CONF_SECONDARY_WEATHER_ENTITY,
    CONF_SOLAR_AFFECTED_ENTITIES,
    CONF_WIND_GUST_SOURCE,
    CONF_WIND_SOURCE,
    CONF_WIND_UNIT,
    DOMAIN,
)
from .helpers import log_entry_instant

_LOGGER = logging.getLogger(__name__)

REDACTED = "**REDACTED**"

# Text settings that are a choice from a fixed list, never the user's own.
_CHOICE_KEYS = frozenset({
    CONF_OUTDOOR_TEMP_SOURCE,
    CONF_WIND_SOURCE,
    CONF_WIND_GUST_SOURCE,
    CONF_WIND_UNIT,
})
# Settings that hold unit ids, shown under the units' numbers.
_UNIT_KEYS = frozenset({
    "energy_sensors",
    CONF_AUX_AFFECTED_ENTITIES,
    CONF_SCREEN_AFFECTED_ENTITIES,
    CONF_SOLAR_AFFECTED_ENTITIES,
    CONF_HEAT_SOURCE_TYPES,
    CONF_MPC_MANAGED_SENSOR,
})
# What the README asks of a weather entity.
_WEATHER_ATTRIBUTES = (
    "temperature", "wind_speed", "wind_speed_unit", "wind_gust_speed",
    "wind_bearing", "cloud_coverage", "humidity",
    "direct_normal_irradiance", "diffuse_radiation",
)
_DIAGNOSE_MODEL_DAYS = 30


async def async_get_config_entry_diagnostics(hass, entry) -> dict[str, Any]:
    """Return the diagnostics for a config entry."""
    aliases = _unit_aliases(entry.data)
    result: dict[str, Any] = {"config": _config(entry.data)}
    coordinator = hass.data.get(DOMAIN, {}).get(entry.entry_id)
    result["loaded"] = coordinator is not None
    if coordinator is not None:
        sections: dict[str, Callable[[], Any]] = {
            "weather": lambda: _weather(hass, coordinator),
            "model": lambda: _model(coordinator),
            "units": lambda: {
                eid: _unit(hass, coordinator, eid) for eid in coordinator.energy_sensors
            },
            "hourly_log": lambda: _hourly_log(coordinator),
            # Not the note: free text.
            "invalid_periods": lambda: [
                {"unit": c.entity_id, "start": c.start.isoformat(),
                 "end": c.end and c.end.isoformat(), "share": c.share}
                for c in coordinator._invalid_covers
            ],
            "daily_history": lambda: _daily_history(coordinator),
            "four_d_readiness": coordinator.evaluate_4d_readiness,
            # diagnose_solar is left out: its replays take too long here.
            "diagnose_model_summary": lambda: coordinator.diagnose_model(
                _DIAGNOSE_MODEL_DAYS
            )["summary"],
        }
        for name, build in sections.items():
            try:
                result[name] = build()
            except Exception as err:  # noqa: BLE001 - see module docstring
                _LOGGER.exception("Diagnostics section '%s' failed", name)
                # The type only: the message may quote an entity id.
                result[name] = {"error": type(err).__name__}
        # Never chosen: there are no files, and nothing is looked for.
        if coordinator.hourly_archive_known:
            try:
                result["hourly_archive"] = await _hourly_archive(coordinator)
            except Exception as err:  # noqa: BLE001 - see module docstring
                _LOGGER.exception("Diagnostics section 'hourly_archive' failed")
                result["hourly_archive"] = {"error": type(err).__name__}
    return _clean(result, aliases)


def _unit_aliases(data) -> dict[str, str]:
    """Unit ids by number; ids left in a list without being a unit show as such."""
    aliases = {eid: f"unit_{i}" for i, eid in enumerate(data.get("energy_sensors") or [])}
    n_units = len(aliases)
    for key in sorted(_UNIT_KEYS):
        ids = data.get(key) or []
        for eid in [ids] if isinstance(ids, str) else ids:
            aliases.setdefault(eid, f"not_a_unit_{len(aliases) - n_units}")
    return aliases


def _config(data) -> dict:
    out = {}
    for key, value in data.items():
        if key in _UNIT_KEYS or key in _CHOICE_KEYS:
            out[key] = value
        elif value is None or isinstance(value, (bool, int, float)):
            out[key] = value
        else:
            out[key] = REDACTED if value else value
    return out


def _weather(hass, coordinator) -> dict:
    out = {}
    for name, entity_id in (
        ("primary", coordinator.weather_entity),
        ("secondary", coordinator.entry.data.get(CONF_SECONDARY_WEATHER_ENTITY)),
    ):
        if not entity_id:
            out[name] = None
            continue
        state = hass.states.get(entity_id)
        out[name] = {
            "available": state is not None and state.state not in ("unknown", "unavailable"),
            "attributes_present": {
                a: state is not None and state.attributes.get(a) is not None
                for a in _WEATHER_ATTRIBUTES
            },
        }
    return out


def _buckets(by_temp: dict) -> dict:
    """Size and temperature range of one ``{temp_key: {wind_bucket: ...}}`` map."""
    temps = [int(t) for t in by_temp]
    return {
        "count": Counter(wind for buckets in by_temp.values() for wind in buckets),
        "temp_min": min(temps, default=None),
        "temp_max": max(temps, default=None),
    }


def _model(coordinator) -> dict:
    return {
        "learning_enabled": coordinator.learning_enabled,
        "daily_learning_mode": coordinator.daily_learning_mode,
        "track_c_enabled": coordinator.track_c_enabled,
        "balance_point": coordinator.balance_point,
        "inertia_tau": coordinator.inertia_tau,
        "learned_u_coefficient": coordinator._learned_u_coefficient,
        "solar_battery_decay": coordinator.solar_battery_decay,
        "aux_cooldown_active": coordinator.aux_cooldown_active,
        "global_buckets": _buckets(coordinator._correlation_data),
        "tobit_live_learner": coordinator._experimental_tobit_live_learner,
    }


def _unit(hass, coordinator, entity_id: str) -> dict:
    state = hass.states.get(entity_id)
    counts = coordinator._observation_counts.get(entity_id) or {}
    heat_source = coordinator.heat_source_for(entity_id)
    return {
        "sensor": {
            "exists": state is not None,
            "available": state is not None and state.state not in ("unknown", "unavailable"),
            **{
                a: state.attributes.get(a) if state is not None else None
                for a in ("unit_of_measurement", "device_class", "state_class")
            },
        },
        "mode": coordinator.get_unit_mode(entity_id),
        "buckets": _buckets(coordinator._correlation_data_per_unit.get(entity_id) or {}),
        "observations": sum(n for buckets in counts.values() for n in buckets.values()),
        "aux_buckets": _buckets(coordinator._aux_coefficients_per_unit.get(entity_id) or {}),
        "solar_coefficients": coordinator._solar_coefficients_per_unit.get(entity_id),
        "solar_coefficients_4d": coordinator._solar_coefficients_4d_per_unit.get(entity_id),
        "obstruction_gates": coordinator._critical_elev_per_facade_per_unit.get(entity_id),
        "min_base_threshold": coordinator._per_unit_min_base_thresholds.get(entity_id),
        "heat_source": {
            k: heat_source.get(k) for k in ("type", "provenance", "inferred", "pending")
        },
    }


def _hourly_log(coordinator) -> dict:
    log = coordinator._hourly_log
    instants = {i for i in map(log_entry_instant, log) if i is not None}
    span = (
        int((max(instants) - min(instants)).total_seconds() // 3600) + 1 if instants else 0
    )
    unit_hours: dict[str, Counter] = {
        eid: Counter(reporting=0) for eid in coordinator.energy_sensors
    }
    for entry in log:
        for eid in entry.get("units_reporting") or ():
            if eid in unit_hours:
                unit_hours[eid]["reporting"] += 1
        for eid, mode in (entry.get("unit_modes") or {}).items():
            if eid in unit_hours:
                unit_hours[eid][mode] += 1
    return {
        "entries": len(log),
        "max_entries": coordinator._hourly_log_max_entries,
        "first": log[0].get("timestamp") if log else None,
        "last": log[-1].get("timestamp") if log else None,
        "missing_hours": span - len(instants),
        "aux_hours": sum(1 for e in log if e.get("auxiliary_active")),
        "learning_status": Counter(str(e.get("learning_status")) for e in log),
        "dni_dhi_source": Counter(str(e.get("dni_dhi_source")) for e in log),
        "wind_bucket": Counter(str(e.get("wind_bucket")) for e in log),
        "wind_bearing_hours": sum(1 for e in log if e.get("wind_bearing") is not None),
        # Heating is not logged as a mode, so only the other modes show here.
        "unit_hours": unit_hours,
    }


async def _hourly_archive(coordinator) -> dict:
    summary = await coordinator._archive.async_summary()
    if summary["write_error"]:
        # The reason is wanted, but Python quotes the file's path in it, and
        # that can hold a user name.
        summary["write_error"] = re.sub(r"['\"].*['\"]", REDACTED, summary["write_error"])
    return {"chosen": coordinator.hourly_archive_enabled, **summary}


def _daily_history(coordinator) -> dict:
    history = coordinator._daily_history
    return {
        "days": len(history),
        "first": min(history, default=None),
        "last": max(history, default=None),
        "track_used": Counter(str(d.get("track_used")) for d in history.values()),
        "balance_points": Counter(str(d.get("balance_point")) for d in history.values()),
    }


def _clean(value, aliases: dict[str, str]):
    """Plain JSON data with unit ids numbered."""
    if isinstance(value, dict):
        return {_clean(str(k), aliases): _clean(v, aliases) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v, aliases) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted((_clean(v, aliases) for v in value), key=str)
    if isinstance(value, str):
        # Longest first: one id can be the beginning of another.
        for entity_id in sorted(aliases, key=len, reverse=True):
            value = value.replace(entity_id, aliases[entity_id])
        return value
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return str(type(value).__name__)
