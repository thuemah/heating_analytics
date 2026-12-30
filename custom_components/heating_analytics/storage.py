"""Storage Manager Service."""
from __future__ import annotations

import asyncio
import csv
import heapq
import json
import logging
import math
import os
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

import orjson

from homeassistant.components import persistent_notification
from homeassistant.exceptions import HomeAssistantError
from homeassistant.util import dt as dt_util
from homeassistant.helpers.storage import Store
from homeassistant.helpers.update_coordinator import UpdateFailed

from .const import (
    STORAGE_VERSION,
    STORAGE_KEY,
    ATTR_TDD,
    ATTR_FORECAST_TODAY,
    ATTR_PREDICTED,
    ATTR_TDD_DAILY_STABLE,
    ATTR_TEMP_FORECAST_TODAY,
    ATTR_LAST_HOUR_ACTUAL,
    ATTR_LAST_HOUR_EXPECTED,
    ATTR_LAST_HOUR_DEVIATION,
    ATTR_LAST_HOUR_DEVIATION_PCT,
    ATTR_MIDNIGHT_FORECAST,
    ATTR_MIDNIGHT_UNIT_ESTIMATES,
    ATTR_MIDNIGHT_UNIT_MODES,
    DEFAULT_BALANCE_POINT,
    DEFAULT_DAILY_LEARNING_RATE,
    SOLAR_BATTERY_DECAY,
)
from .helpers import (
    coerce_config_float,
    inertia_temperatures,
    finite_float,
    hour_start_utc,
    house_marked_invalid,
    infer_tdd_balance_point,
    log_entry_instant,
    timestamp_instant,
    recorded_balance_points,
    summary_hours,
    update_day_summary,
    vector_slot_hours,
)
from .invalid_periods import periods_from, stamp_hours
from .hourly_archive import (
    ARCHIVE_FORMAT, ArchiveError, HourlyArchive, apply_edits, combine_hours, entry_month,
)

_LOGGER = logging.getLogger(__name__)


def _sanitize_solar_coeff(value: dict) -> dict:
    """Clamp solar coefficient components to >= 0.

    Each component represents solar gain through windows facing one
    cardinal direction (south, east, west).  Solar gain can only reduce
    heating demand — negative coefficients are physically impossible.
    All three components are clamped to >= 0.

    Preserves the optional ``learned`` flag (#921) when present.
    Missing flag defaults to ``False`` — read sites use
    ``.get("learned", False)`` so absence is semantically equivalent
    to omitting the key, but persisting it once a learner has set it
    keeps the round-trip stable.  No storage-version bump: the flag
    is additive within the existing dict shape.
    """
    out = {
        "s": round(max(0.0, value.get("s", 0.0)), 5),
        "e": round(max(0.0, value.get("e", 0.0)), 5),
        "w": round(max(0.0, value.get("w", 0.0)), 5),
    }
    if "learned" in value:
        out["learned"] = bool(value["learned"])
    return out


def _sanitize_stratified(value: dict) -> dict:
    """Sanitize a v4-shape mode-stratified solar coefficient entry.

    Returns ``{"heating": {s,e,w}, "cooling": {s,e,w}}`` with both regimes
    always present.  Missing regimes default to zero.  Each regime's inner
    dict is clamped via :func:`_sanitize_solar_coeff`.
    """
    if not isinstance(value, dict):
        value = {}
    heating = value.get("heating") if isinstance(value.get("heating"), dict) else {}
    cooling = value.get("cooling") if isinstance(value.get("cooling"), dict) else {}
    return {
        "heating": _sanitize_solar_coeff(heating),
        "cooling": _sanitize_solar_coeff(cooling),
    }


def _migrate_pre_v3(
    data: dict,
    *,
    solar_azimuth: float = 0.0,
    solar_battery_decay: float = SOLAR_BATTERY_DECAY,
) -> dict:
    """Bundle every pre-v3 inline migration into a single versioned step.

    Installations saved with STORAGE_VERSION <= 2 may carry any combination
    of legacy shapes accumulated across the 1.x series.  This function
    applies each transform in one pass so ``async_load_data`` can assume
    canonical v3 shape.  Idempotent: running on already-canonical data
    is a no-op (every branch guards on shape).

    NOTE: mutates ``data`` in-place and returns the same object.  Callers
    pass dicts they own (the HA Store migrate hook and restore path),
    so the in-place contract is safe in practice.

    Sources (now removed from async_load_data):
      - temp-stratified -> flat ``solar_coefficients_per_unit``
      - ``(s, e, impact)`` -> ``(s, e, w, impact)`` solar buffer tuples
      - temp-stratified dict -> flat list in ``learning_buffer_solar_per_unit``
      - legacy float -> ``{"normal": float}`` in ``aux_coefficients``
      - ``with_auxiliary_heating`` bucket removal across 4 structures
      - ``with_auxiliary_heating`` -> global ``aux_coefficients`` translation
      - ``hdd`` -> ``tdd`` rename in ``daily_history`` + ``hourly_log``
      - ``load`` -> ``actual_kwh`` rename in ``hourly_vectors``
      - leaky-integrator -> EMA ``solar_battery_state`` scaling
      - ``unknown`` -> ``primary`` rename in ``forecast_history``
    """
    # --- solar_coefficients_per_unit: temp-stratified nested dict -> flat dict.
    solar_coeffs = data.get("solar_coefficients_per_unit")
    if isinstance(solar_coeffs, dict):
        az_rad = math.radians(solar_azimuth)
        migrated_coeffs: dict = {}
        for entity_id, value in solar_coeffs.items():
            if not isinstance(value, dict):
                continue
            if "heating" in value or "cooling" in value:
                # Already v4 (restore runs the whole chain on every backup).
                migrated_coeffs[entity_id] = value
                continue
            if "s" in value or "e" in value:
                migrated_coeffs[entity_id] = _sanitize_solar_coeff(value)
                continue
            for coeff in value.values():
                if isinstance(coeff, dict) and ("s" in coeff or "e" in coeff):
                    migrated_coeffs[entity_id] = _sanitize_solar_coeff(coeff)
                    break
                if isinstance(coeff, (int, float)) and not isinstance(coeff, bool):
                    migrated_coeffs[entity_id] = _sanitize_solar_coeff({
                        "s": coeff * max(0.0, -math.cos(az_rad)),
                        "e": coeff * max(0.0, math.sin(az_rad)),
                        "w": coeff * max(0.0, -math.sin(az_rad)),
                    })
                    break
        data["solar_coefficients_per_unit"] = migrated_coeffs

    # --- learning_buffer_solar_per_unit: dict-of-lists -> flat list;
    #     3-tuple (s, e, impact) -> 4-tuple (s, e, 0.0, impact).
    solar_buffer = data.get("learning_buffer_solar_per_unit")
    if isinstance(solar_buffer, dict):
        migrated_buffer: dict = {}
        for entity_id, value in solar_buffer.items():
            if isinstance(value, list):
                samples = value
            elif isinstance(value, dict) and ("heating" in value or "cooling" in value):
                migrated_buffer[entity_id] = value
                continue
            elif isinstance(value, dict):
                samples = [s for bucket in value.values() if isinstance(bucket, list) for s in bucket]
            else:
                continue
            out: list = []
            for item in samples:
                if not isinstance(item, (list, tuple)):
                    continue
                t = tuple(item)
                if len(t) == 4:
                    out.append(t)
                elif len(t) == 3:
                    out.append((t[0], t[1], 0.0, t[2]))
            migrated_buffer[entity_id] = out
        data["learning_buffer_solar_per_unit"] = migrated_buffer

    # --- aux_coefficients: legacy float -> {"normal": float}.
    aux_coeffs = data.get("aux_coefficients")
    if isinstance(aux_coeffs, dict):
        for temp_key, val in list(aux_coeffs.items()):
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                aux_coeffs[temp_key] = {"normal": float(val)}

    # --- correlation_data: with_auxiliary_heating -> aux_coefficients (savings = base - aux).
    correlation = data.get("correlation_data")
    if isinstance(correlation, dict):
        if not isinstance(aux_coeffs, dict):
            aux_coeffs = {}
            data["aux_coefficients"] = aux_coeffs
        for temp_key, buckets in correlation.items():
            if not isinstance(buckets, dict) or "with_auxiliary_heating" not in buckets:
                continue
            aux_val = buckets.pop("with_auxiliary_heating")
            # Explicit ``is None`` check: a legitimate ``normal = 0.0``
            # baseline (mild bucket with no heating demand in calm weather)
            # must NOT fall through to ``high_wind`` — that would let a
            # windy-cold baseline mask the zero and overstate aux savings.
            # Matches pre-v3 inline semantics exactly.
            base_val = buckets.get("normal")
            if base_val is None:
                base_val = buckets.get("high_wind")
            if base_val is not None and base_val > 0:
                savings = max(0.0, base_val - aux_val)
                if savings > 0:
                    aux_coeffs[temp_key] = {"normal": round(savings, 3)}

    # --- with_auxiliary_heating removal across per-unit structures.
    for key in ("correlation_data_per_unit", "learning_buffer_per_unit", "observation_counts"):
        per_unit = data.get(key)
        if not isinstance(per_unit, dict):
            continue
        for temp_data in per_unit.values():
            if not isinstance(temp_data, dict):
                continue
            for buckets in temp_data.values():
                if isinstance(buckets, dict):
                    buckets.pop("with_auxiliary_heating", None)

    # --- daily_history: hdd -> tdd, hourly_vectors.load -> actual_kwh.
    daily_history = data.get("daily_history")
    if isinstance(daily_history, dict):
        for entry in daily_history.values():
            if not isinstance(entry, dict):
                continue
            if "hdd" in entry and "tdd" not in entry:
                entry["tdd"] = entry.pop("hdd")
            vectors = entry.get("hourly_vectors")
            if isinstance(vectors, dict) and "load" in vectors and "actual_kwh" not in vectors:
                vectors["actual_kwh"] = vectors.pop("load")

    # --- hourly_log: hdd -> tdd.
    hourly_log = data.get("hourly_log")
    if isinstance(hourly_log, list):
        for entry in hourly_log:
            if isinstance(entry, dict) and "hdd" in entry and "tdd" not in entry:
                entry["tdd"] = entry.pop("hdd")

    # --- solar_battery_state: leaky-integrator -> EMA scaling.
    if data.get("battery_model") != "ema":
        prev = data.get("solar_battery_state", 0.0)
        if isinstance(prev, (int, float)) and not isinstance(prev, bool):
            data["solar_battery_state"] = prev * (1 - solar_battery_decay)
        data["battery_model"] = "ema"

    # --- forecast_history: unknown -> primary source rename.
    forecast_history = data.get("forecast_history")
    if isinstance(forecast_history, list):
        for entry in forecast_history:
            if isinstance(entry, dict) and entry.get("source") == "unknown":
                entry["source"] = "primary"

    return data


def _migrate_v3_to_v4(data: dict) -> dict:
    """v3 -> v4: split per-unit solar coefficients by mode regime.

    Pre-v4 shape: ``solar_coefficients_per_unit[entity] = {s, e, w}`` —
    one coefficient per unit, used identically in heating and cooling.
    Cooling-active installations therefore had their cooling-mode hours
    pulling the coefficient toward ``phys × E[1/COP_cooling]`` while
    heating hours pulled it toward ``phys × E[1/COP_heating]``; on a
    heating-dominated install the cooling prediction is systematically
    off by the COP ratio (typically 1.3-1.8x).

    Post-v4 shape: ``solar_coefficients_per_unit[entity] = {
        "heating": {s, e, w}, "cooling": {s, e, w}
    }``.  Each regime absorbs its own ``E[1/COP]``.

    Migration semantics (per #868 consolidated plan, "seed cooling from
    heating"): existing flat ``{s, e, w}`` is copied to BOTH regimes so
    manually-seeded values (e.g. Toshiba 0.40, Mitsubishi 0.30) survive
    across the migration.  Cooling drifts toward its real value once
    cooling-mode hours arrive; heating-only installations leave the
    cooling seed inert.

    Cold-start buffer: ``learning_buffer_solar_per_unit[entity]`` was a
    flat ``list[(s,e,w,impact)]``.  Post-v4: ``{entity: {regime: list}}``.
    Migrated samples are routed to ``"heating"`` (Nordic-install bias —
    overwhelmingly heating samples).  Buffer is flushed on the next
    cold-start solve regardless, so any minority cooling sample is
    self-correcting within ~4 cold-start hours per regime.

    Idempotent: already-stratified entries (with ``"heating"`` or
    ``"cooling"`` keys) pass through ``_sanitize_stratified`` and are
    returned unchanged in shape.
    """
    coeffs = data.get("solar_coefficients_per_unit")
    if isinstance(coeffs, dict):
        migrated_coeffs: dict = {}
        for entity_id, value in coeffs.items():
            if not isinstance(value, dict):
                continue
            if "heating" in value or "cooling" in value:
                # Already stratified — sanitize and pass through.
                migrated_coeffs[entity_id] = _sanitize_stratified(value)
                continue
            # Pre-v4 flat shape — seed both regimes from the same value.
            seed = _sanitize_solar_coeff(value)
            migrated_coeffs[entity_id] = {
                "heating": dict(seed),
                "cooling": dict(seed),
            }
        data["solar_coefficients_per_unit"] = migrated_coeffs

    buffer = data.get("learning_buffer_solar_per_unit")
    if isinstance(buffer, dict):
        migrated_buffer: dict = {}
        for entity_id, value in buffer.items():
            if isinstance(value, list):
                # Pre-v4 flat list — route to heating regime.
                migrated_buffer[entity_id] = {"heating": list(value), "cooling": []}
            elif isinstance(value, dict):
                # Already stratified — keep, ensuring both regimes present.
                heating = value.get("heating") if isinstance(value.get("heating"), list) else []
                cooling = value.get("cooling") if isinstance(value.get("cooling"), list) else []
                migrated_buffer[entity_id] = {
                    "heating": list(heating),
                    "cooling": list(cooling),
                }
        data["learning_buffer_solar_per_unit"] = migrated_buffer

    return data


def _migrate_v4_to_v5(data: dict) -> dict:
    """Migrate storage v4 -> v5 — Tobit live-learner state.

    Additive: three new top-level keys default to "Tobit live-learner
    disabled" at the migration boundary.  The 1.3.5 default-on flip
    (``_tobit_default_applied`` marker) happens at load-time AFTER
    this migration, not here — keeping migration semantics ("seed
    safe defaults") separate from runtime promotion semantics ("apply
    1.3.5 default on first load").  See ``async_load_data`` for the
    marker logic; the user can opt out via
    ``heating_analytics.set_experimental_tobit_live_learner enabled: false``.

    - ``tobit_sufficient_stats``: per-(entity, regime) running statistic
      consumed by the live Tobit step.  Empty on first load post-upgrade
      → cold-start; NLMS fallback fires until n_eff ≥ TOBIT_MIN_NEFF.
    - ``experimental_tobit_live_learner``: the master gate.  Defaults
      False here; the load-path promotes to True on first 1.3.5+ load
      via the ``_tobit_default_applied`` marker.
    - ``tobit_live_entities``: optional scope-restriction list.  Empty
      list = auto-mode (plausibility-gate decides per entity);
      non-empty = scope-override (only listed entities try Tobit).

    This migration is idempotent: running it twice on the same input
    produces the same result, because dict.setdefault is a no-op when
    the key already exists.
    """
    data.setdefault("tobit_sufficient_stats", {})
    data.setdefault("experimental_tobit_live_learner", False)
    data.setdefault("tobit_live_entities", [])
    return data


def _migrate_v5_to_v6(data: dict) -> dict:
    """v5 -> v6: add empty 4D solar-coefficient state.

    Adds:
      * ``_solar_coefficients_4d_per_unit``: per-entity 4D coefficient dict
        (S, E, W, diffuse) split by regime (heating/cooling).
      * ``_learning_buffer_solar_4d_per_unit``: per-entity cold-start buffer
        for the 4D learner.

    Both default to empty dicts.  The 4D shadow learner (#954) writes to
    them on first qualifying hour; pre-v6 installs have no 4D history.
    """
    data = dict(data)
    data.setdefault("_solar_coefficients_4d_per_unit", {})
    data.setdefault("_learning_buffer_solar_4d_per_unit", {})
    return data


def _migrate_v6_to_v7(data: dict) -> dict:
    """v6 -> v7: add empty per-facade direct-beam obstruction state (#991).

    Adds ``_critical_elev_per_facade``: ``{"s": None, "e": None, "w": None}``.
    ``None`` = no gate applied.  The fit service
    (``heating_analytics.fit_solar_obstruction``) writes per-facade values
    after elevation-binned residual analysis finds a step-function
    signature exceeding the SSE-improvement threshold.
    """
    data = dict(data)
    data.setdefault("_critical_elev_per_facade", {"s": None, "e": None, "w": None})
    return data


def _migrate_v7_to_v8(data: dict) -> dict:
    """v7 -> v8: lift obstruction gate from building-level to per-entity (#1009).

    Drops the v7 ``_critical_elev_per_facade`` (single dict shared across
    all entities) and creates ``_critical_elev_per_facade_per_unit`` as
    an empty dict.  Per-entity gates default to all-``None`` (no gate)
    on first read via ``coordinator.critical_elev_for_entity``.

    **Migration semantic: discard, do not seed.**  Carrying the existing
    building-level value into all entities would preserve current
    behaviour on load, but for installs whose v7 fit produced a wrong-
    for-some-units gate (the empirical case motivating #1009), that
    migration silently propagates the bias until the user reruns the
    fit.  Discarding forces a refit and reverts to pre-#991 behaviour
    (unobstructed direct beam) in the interim — safe direction:
    over-applied gates are model bias, missing gates default to the
    diffuse-dominated baseline.

    Users must rerun ``heating_analytics.fit_solar_obstruction`` after
    upgrade to restore per-entity gates.  Document in upgrade notes.
    """
    data = dict(data)
    data.pop("_critical_elev_per_facade", None)
    data.setdefault("_critical_elev_per_facade_per_unit", {})
    return data


def _migrate_v8_to_v9(data: dict) -> dict:
    """v8 -> v9: solar-window low+high obstruction gate per facade.

    Wraps each entity's v8 single-float ``critical_elev`` into the v9
    ``{"low": None, "high": old_value}`` nested shape.  The v8 value was
    a pure upper-horizon gate (``sun_elev > crit``); the migration maps
    it to the ``high`` boundary and leaves ``low`` at ``None`` (no lower
    horizon).  This is bit-identical to pre-v9 behaviour: only the
    upper-horizon gate fires, and the lower-horizon gate is disabled.

    Per-entity idempotent — running twice on the same input produces
    the same result.  Already-nested values pass through unchanged.
    """
    data = dict(data)
    raw = data.get("_critical_elev_per_facade_per_unit")
    if isinstance(raw, dict):
        migrated: dict = {}
        for eid, per_facade in raw.items():
            if not isinstance(per_facade, dict):
                migrated[eid] = {
                    "s": {"low": None, "high": None},
                    "e": {"low": None, "high": None},
                    "w": {"low": None, "high": None},
                }
                continue
            entity_gates: dict[str, dict[str, float | None]] = {}
            for f in ("s", "e", "w"):
                v = per_facade.get(f)
                if isinstance(v, dict) and ("low" in v or "high" in v):
                    # Already v9 nested shape — pass through.
                    entity_gates[f] = {
                        "low": float(v["low"]) if isinstance(v.get("low"), (int, float)) else None,
                        "high": float(v["high"]) if isinstance(v.get("high"), (int, float)) else None,
                    }
                elif isinstance(v, (int, float)):
                    # Legacy v8 single float → high-only gate.
                    entity_gates[f] = {"low": None, "high": float(v)}
                else:
                    entity_gates[f] = {"low": None, "high": None}
            migrated[eid] = entity_gates
        data["_critical_elev_per_facade_per_unit"] = migrated
    else:
        data["_critical_elev_per_facade_per_unit"] = {}
    return data


def _migrate_v9_to_v10(data: dict, balance_point: float | None = None) -> dict:
    """v9 -> v10: record the balance point each day's stored ``tdd`` is at.

    ``daily_history[day]["tdd"]`` is summed from hourly ``|BP − T| / 24`` at
    the BP in force when each hour was logged, and readers must not combine
    it with a different BP.  Every day lacking ``balance_point`` is stamped
    from the best evidence available, in order:

    1. the day's hours still in ``hourly_log``: the BP they record, or None
       when they record more than one;
    2. the day's own hourly vectors, which pin the BP down to rounding
       (``helpers.infer_tdd_balance_point``) — None when no single BP
       explains them;
    3. for a day without usable vectors: the BP of the oldest hour in the
       log that records one (the BP at the start of the retention window),
       else ``balance_point`` (the current one).

    Only step 3 guesses, and it matters only on the daily-average path of
    days without vectors.  Days already carrying the key are left alone, so
    the step is idempotent.
    """
    data = dict(data)
    history = data.get("daily_history")
    if not isinstance(history, dict):
        return data
    fallback = finite_float(balance_point)
    if fallback is None:
        fallback = DEFAULT_BALANCE_POINT

    log_by_day: dict[str, list] = {}
    oldest: tuple[str, float] | None = None
    log = data.get("hourly_log")
    for e in log if isinstance(log, list) else []:
        if not isinstance(e, dict) or not isinstance(e.get("timestamp"), str):
            continue
        ts = e["timestamp"]
        log_by_day.setdefault(ts[:10], []).append(e)
        bp = finite_float(e.get("bp_at_log_time"))
        if bp is not None and (oldest is None or ts < oldest[0]):
            oldest = (ts, bp)
    legacy_bp = oldest[1] if oldest is not None else fallback

    migrated = {}
    for day, entry in history.items():
        if isinstance(entry, dict) and "balance_point" not in entry:
            entry = dict(entry)
            logged = recorded_balance_points(log_by_day.get(day, []))
            if logged:
                entry["balance_point"] = next(iter(logged)) if len(logged) == 1 else None
            else:
                decided, inferred = infer_tdd_balance_point(entry)
                entry["balance_point"] = inferred if decided else legacy_bp
        migrated[day] = entry
    data["daily_history"] = migrated
    return data


def _parse_hour_start(value) -> datetime | None:
    """``last_hour_start`` from storage as an aware UTC instant, or ``None``.

    Absent (state saved before the key existed) or unreadable yields
    ``None``, and the coordinator then falls back to the hour number.
    """
    if not isinstance(value, str):
        return None
    parsed = dt_util.parse_datetime(value)
    if not isinstance(parsed, datetime) or parsed.tzinfo is None:
        return None
    return parsed.astimezone(timezone.utc)


def _heat_source_state_from(raw) -> dict:
    """The stored heat-source state, or the empty one.

    ``{"last_run": iso | None, "units": {entity_id: {...}}}`` — see
    ``heat_source.apply_evidence``.  Anything else loads as empty.
    """
    if not isinstance(raw, dict):
        return {"last_run": None, "units": {}}
    last_run = raw.get("last_run")
    units = raw.get("units")
    return {
        "last_run": last_run if isinstance(last_run, str) else None,
        "units": {
            eid: dict(unit) for eid, unit in units.items() if isinstance(unit, dict)
        } if isinstance(units, dict) else {},
    }


# Saved, but left out of backups.  A save is loaded back into the state it
# came from; a backup is restored at some other time, often days later, into
# an installation that is in the middle of an hour of its own.  These fields
# only mean something at the moment they were written, so restore keeps the
# installation's current values instead.
_NOT_IN_BACKUP = frozenset({
    # The hour in progress and the meter readings it counts from.  Restored,
    # they would be logged and learned as part of the current hour.
    "accumulated_energy_hour", "accumulated_expected_energy_hour",
    "accumulated_aux_impact_hour", "accumulated_orphaned_aux",
    "accumulated_aux_breakdown", "hourly_delta_per_unit",
    "hourly_expected_per_unit", "hourly_aggregates", "accumulation_start_time",
    "last_energy_values", "last_minute_processed", "last_hour_processed",
    "last_hour_start",
    "current_model_rate", "current_unit_breakdown", "current_aux_impact_rate",
    "current_calc_temp",
    # Indoor temperature at the last midnight: the next midnight reads the
    # difference as heat stored in one day.
    "last_midnight_indoor_temp",
    # The weather forecast and the plan made from it.  Fetched again.
    "cached_daily_forecast", "cached_long_term_daily", "cached_forecast_date",
    "reference_forecast", "primary_reference_forecast",
    "secondary_reference_forecast", "live_forecast", "last_live_update",
    "midnight_forecast_snapshot", "predicted_kwh", "forecast_today",
    "temp_forecast_today", "tdd_daily_stable",
    # Recalibrated from the hourly log at every start; never restored.
    "per_unit_min_base_thresholds",
})


# The backup's key for the hourly archive (hourly_archive.py).  Not part of
# the saved state: the archive has files of its own.
_BACKUP_ARCHIVE = "hourly_archive"

# What a weather-only CSV import can set on an hour that is already logged.
_IMPORTED_WEATHER = (
    'temp', 'tdd', 'bp_at_log_time', 'effective_wind',
    'wind_bucket', 'solar_factor',
    'dni', 'dhi',
)


class StorageManager:
    """Manages data persistence (JSON, CSV)."""

    def __init__(self, coordinator) -> None:
        """Initialize with reference to coordinator."""
        self.coordinator = coordinator
        # Per-instance storage key avoids data collision when multiple Heating Analytics
        # instances are configured on the same HA installation.
        _instance_key = f"{STORAGE_KEY}_{coordinator.entry.entry_id}"
        self._store = Store(coordinator.hass, STORAGE_VERSION, _instance_key)
        # Legacy store used once for migration from the old shared key (< 1.2.5).
        self._legacy_store = Store(coordinator.hass, STORAGE_VERSION, STORAGE_KEY)
        # Wire the migration hook.  HA's ``Store`` does not accept a
        # ``async_migrate_func`` constructor kwarg — instead, it invokes
        # ``self._async_migrate_func`` via normal attribute lookup, which
        # respects instance-dict overrides before class-MRO.  Binding our
        # bound method as an instance attribute is valid Python and the
        # minimum-invasive wiring: no subclass, no conftest collision
        # (conftest mocks ``homeassistant.helpers.storage`` and a
        # module-level subclass resolves to a ``MagicMock`` in tests).
        self._store._async_migrate_func = self._async_migrate  # type: ignore[method-assign]
        self._legacy_store._async_migrate_func = self._async_migrate  # type: ignore[method-assign]
        self._last_save_time = None
        self._save_debounce_seconds = 60
        self._save_lock = asyncio.Lock()
        # Disallowed CSV auto-log paths already reported (warn once, not hourly).
        self._csv_paths_warned: set[str] = set()

    def _validate_external_path(self, file_path: str) -> str:
        """Validate a user-supplied file path before any file access.

        Paths inside the Home Assistant config directory are allowed
        implicitly (the integration's defaults and documented service
        examples live there), EXCEPT the internal ``.storage`` directory —
        HA's own state (auth store, registries) must never be a
        backup/CSV target.  Anything else must be covered by
        ``allowlist_external_dirs`` (``hass.config.is_allowed_path``).
        ``Path.resolve()`` collapses ``..`` traversal and symlinks first,
        so ``/config/../etc/passwd`` is judged by where it actually points.

        Returns the resolved path; raises HomeAssistantError otherwise.
        """
        hass = self.coordinator.hass
        resolved = Path(file_path).resolve()
        config_dir = Path(hass.config.path()).resolve()
        storage_dir = config_dir / ".storage"

        if resolved == storage_dir or storage_dir in resolved.parents:
            raise HomeAssistantError(
                f"Path not allowed: {file_path} — the Home Assistant .storage "
                "directory holds internal state and cannot be a file target."
            )
        if resolved == config_dir or config_dir in resolved.parents:
            return str(resolved)
        if hass.config.is_allowed_path(str(resolved)):
            return str(resolved)
        raise HomeAssistantError(
            f"Path not allowed: {file_path}. Use a path inside the Home Assistant "
            "config directory, or add the directory to allowlist_external_dirs "
            "in configuration.yaml."
        )

    async def _async_migrate(
        self,
        old_major_version: int,
        old_minor_version: int,
        old_data: dict,
    ) -> dict:
        """HA storage migration hook (HA >= 2022.11 signature).

        Dispatches to version-specific migration steps.  Future schema
        bumps add another branch here and a new ``_migrate_vN_to_vN_plus_1``
        function.
        """
        if not isinstance(old_data, dict):
            return old_data

        if old_major_version < 3:
            _LOGGER.info(
                "Heating Analytics: migrating storage v%d -> v3 (bundled pre-v3 transforms)",
                old_major_version,
            )
            old_data = _migrate_pre_v3(
                old_data,
                solar_azimuth=getattr(self.coordinator, "solar_azimuth", 0.0),
                solar_battery_decay=getattr(self.coordinator, "solar_battery_decay", SOLAR_BATTERY_DECAY),
            )

        if old_major_version < 4:
            _LOGGER.info(
                "Heating Analytics: migrating storage v%d -> v4 (mode-stratified solar coefficients)",
                old_major_version,
            )
            old_data = _migrate_v3_to_v4(old_data)

        if old_major_version < 5:
            _LOGGER.info(
                "Heating Analytics: migrating storage v%d -> v5 (Tobit live-learner state, #904 stage 3)",
                old_major_version,
            )
            old_data = _migrate_v4_to_v5(old_data)

        if old_major_version < 6:
            _LOGGER.info(
                "Heating Analytics: migrating storage v%d -> v6 (4D solar-coefficient scaffolding, #954)",
                old_major_version,
            )
            old_data = _migrate_v5_to_v6(old_data)

        if old_major_version < 7:
            _LOGGER.info(
                "Heating Analytics: migrating storage v%d -> v7 (per-facade direct-beam obstruction, #991)",
                old_major_version,
            )
            old_data = _migrate_v6_to_v7(old_data)

        if old_major_version < 8:
            _LOGGER.info(
                "Heating Analytics: migrating storage v%d -> v8 (per-entity obstruction gate, #1009 — existing gates discarded; rerun fit_solar_obstruction)",
                old_major_version,
            )
            old_data = _migrate_v7_to_v8(old_data)

        if old_major_version < 9:
            _LOGGER.info(
                "Heating Analytics: migrating storage v%d -> v9 (solar-window low+high obstruction gate — existing high-only gates preserved as high boundary; low defaults to None)",
                old_major_version,
            )
            old_data = _migrate_v8_to_v9(old_data)

        if old_major_version < 10:
            _LOGGER.info(
                "Heating Analytics: migrating storage v%d -> v10 (balance point recorded on each daily_history day)",
                old_major_version,
            )
            old_data = _migrate_v9_to_v10(
                old_data, getattr(self.coordinator, "balance_point", None),
            )

        return old_data

    def _known_sensors(self, entity_ids: list) -> frozenset[str]:
        """The ids that are configured sensors.

        An id left from a sensor that is gone would keep the Tobit list from
        being empty, and so keep every other unit out of it.
        """
        ids = {eid for eid in entity_ids if isinstance(eid, str)}
        sensors = self.coordinator.energy_sensors
        if not isinstance(sensors, list) or not sensors:
            return frozenset(ids)
        if unknown := ids.difference(sensors):
            _LOGGER.info("Tobit live-learner: removed from its list, not configured: %s", sorted(unknown))
        return frozenset(ids.intersection(sensors))

    def _cleanup_removed_sensors(self, target_dict: dict, log_context: str | None = None) -> None:
        """Removes entries for sensors that are no longer tracked."""
        if self.coordinator.energy_sensors:
            removed_sensors = [s for s in target_dict if s not in self.coordinator.energy_sensors]
            if removed_sensors:
                if log_context:
                    _LOGGER.info(f"Removing deleted sensors from {log_context}: {removed_sensors}")
                for s in removed_sensors:
                    del target_dict[s]

    def _keep_store_copy(self) -> str:
        """Copy the storage file to the config folder (executor); returns the path.

        Not beside the file: ``restore_data`` refuses ``.storage``.  One a day,
        and the first one stays: a later one can already lack data.
        """
        path = self.coordinator.hass.config.path(
            f"heating_analytics_load_error_{dt_util.now():%Y-%m-%d}_"
            f"{self.coordinator.entry.entry_id}.json"
        )
        if not os.path.exists(path):
            tmp = f"{path}.tmp"
            shutil.copy2(self._store.path, tmp)
            os.replace(tmp, path)
        return path

    async def _async_read_store(self) -> dict | None:
        """The stored state; ``None`` when there is none.  Raises when it cannot be read."""
        data = await self._store.async_load()
        if not data:
            # One-time migration from the legacy shared storage key used before 1.2.5.
            # Guard: only migrate if the stored daily_history contains at least one sensor
            # that is also configured for this instance. A mismatch means the old file
            # belongs to a different instance — start fresh instead of importing foreign data.
            legacy_data = await self._legacy_store.async_load()
            if legacy_data:
                # Use correlation_data_per_unit or observation_counts — both are keyed
                # by entity_id — to determine if this legacy file belongs to this instance.
                stored_sensors = (
                    set(legacy_data.get("correlation_data_per_unit", {}).keys())
                    or set(legacy_data.get("observation_counts", {}).keys())
                )
                instance_sensors = set(self.coordinator.energy_sensors or [])
                if not stored_sensors or stored_sensors & instance_sensors:
                    _LOGGER.info(
                        "Heating Analytics: migrating data from shared storage key to "
                        "per-instance key for entry %s. This happens once.",
                        self.coordinator.entry.entry_id,
                    )
                    await self._store.async_save(legacy_data)
                    data = legacy_data
                else:
                    _LOGGER.info(
                        "Heating Analytics: legacy storage belongs to a different instance "
                        "(sensors %s not in %s) — starting fresh for entry %s.",
                        instance_sensors,
                        stored_sensors,
                        self.coordinator.entry.entry_id,
                    )
        return data

    async def async_load_data(self):
        """Load data from storage.

        Raises :class:`UpdateFailed` when the stored state cannot be read, or
        is only partly usable and cannot be copied.  Setup then stops and Home
        Assistant tries again.  Going on would start empty, and the next save
        would replace all history with nothing.
        """
        try:
            data = await self._async_read_store()
        except Exception as err:  # noqa: BLE001 — whatever it was, the file must not be overwritten
            raise UpdateFailed(
                f"the stored data could not be read, and nothing is changed: {err!r}"
            ) from err
        try:
            if not data:
                _LOGGER.warning("No data loaded from storage. Starting with fresh state.")
                # Notify user if storage was corrupt (HA moves to .corrupt file)
                storage_path = self._store.path
                import glob
                corrupt_files = await self.coordinator.hass.async_add_executor_job(
                    glob.glob, f"{storage_path}.corrupt*"
                )
                if corrupt_files:
                    _LOGGER.error(f"Corrupt storage file detected: {corrupt_files[0]}")
                    persistent_notification.async_create(
                        self.coordinator.hass,
                        title="Heating Analytics: Storage Corruption Detected",
                        message=(
                            f"The storage file was corrupted and has been moved to:\n\n"
                            f"`{corrupt_files[0]}`\n\n"
                            f"**Heating Analytics has started with a fresh state.**\n\n"
                            f"**Possible causes:**\n"
                            f"- Manual editing of `.storage/` files (not recommended)\n"
                            f"- System crash during save operation\n\n"
                            f"**To restore data:**\n"
                            f"1. Fix the JSON syntax error in the corrupt file\n"
                            f"2. Use the `heating_analytics.restore_data` service to restore from backup\n\n"
                            f"**Prevention:** Use the provided services (import/export/backup) instead of manual editing."
                        ),
                        notification_id="heating_analytics_storage_corrupt"
                    )
                return

            # Load correlation data
            loaded_correlation = data.get("correlation_data", {})
            if isinstance(loaded_correlation, dict):
                self.coordinator._correlation_data.clear()
                self.coordinator._correlation_data.update(loaded_correlation)
            else:
                _LOGGER.warning("Loaded correlation_data is not a dictionary. Skipping update.")

            # Load correlation data per unit
            loaded_correlation_per_unit = data.get("correlation_data_per_unit", {})
            if isinstance(loaded_correlation_per_unit, dict):
                self.coordinator._correlation_data_per_unit = loaded_correlation_per_unit
                self._cleanup_removed_sensors(
                    self.coordinator._correlation_data_per_unit, "correlation data"
                )
            else:
                _LOGGER.warning("Loaded correlation_data_per_unit is not a dictionary.")

            # Load unit aux coefficients
            loaded_aux_coefficients_per_unit = data.get("aux_coefficients_per_unit", {})
            if isinstance(loaded_aux_coefficients_per_unit, dict):
                self.coordinator._aux_coefficients_per_unit = loaded_aux_coefficients_per_unit
                self._cleanup_removed_sensors(self.coordinator._aux_coefficients_per_unit)

            # Load unit solar coefficients — canonical v4 shape is
            # {entity_id: {"heating": {s,e,w}, "cooling": {s,e,w}}}.
            # Legacy flat {s,e,w} shape is wrapped by the v3->v4 migration.
            loaded_solar_coefficients_per_unit = data.get("solar_coefficients_per_unit", {})
            if isinstance(loaded_solar_coefficients_per_unit, dict):
                self.coordinator._solar_coefficients_per_unit = {
                    entity_id: _sanitize_stratified(value)
                    for entity_id, value in loaded_solar_coefficients_per_unit.items()
                    if isinstance(value, dict)
                }
                self._cleanup_removed_sensors(self.coordinator._solar_coefficients_per_unit)
            else:
                self.coordinator._solar_coefficients_per_unit = {}

            # Load last batch-fit-solar summaries (observability-only).
            # Optional top-level key — pre-existing installs without the
            # field load with an empty dict; no migration needed.
            loaded_last_batch_fit = data.get("last_batch_fit_per_unit", {})
            if isinstance(loaded_last_batch_fit, dict):
                self.coordinator._last_batch_fit_per_unit = {
                    eid: v for eid, v in loaded_last_batch_fit.items()
                    if isinstance(v, dict)
                }
                self._cleanup_removed_sensors(self.coordinator._last_batch_fit_per_unit)
            else:
                self.coordinator._last_batch_fit_per_unit = {}

            # Heat-source state per unit (heat_source.py) — additive optional
            # key (no STORAGE_VERSION bump): absent on older stores and
            # backups, where the empty state is what a migration would seed.
            self.coordinator._heat_source_state = _heat_source_state_from(
                data.get("heat_source")
            )
            self._cleanup_removed_sensors(self.coordinator._heat_source_state["units"])

            # Load Tobit live-learner state (#904 stage 3, storage v5).
            # Three fields survive a v4 → v5 migration with documented
            # defaults: sufficient_stats empty (cold-start), flag False
            # (master gate off), allow-list empty (no entity opted in).
            #
            # Model-version reset hook: each (entity, regime) sufficient-
            # stat carries a ``solar_model_version`` field at write time.
            # On load we drop any stat where stored version != current
            # SOLAR_MODEL_VERSION.  Live-learner falls back to NLMS until
            # n_eff ≥ TOBIT_MIN_NEFF rebuilds against the new model.
            from .const import SOLAR_MODEL_VERSION as _CURRENT_SOLAR_VERSION
            loaded_tobit_stats = data.get("tobit_sufficient_stats", {})
            if isinstance(loaded_tobit_stats, dict):
                kept: dict = {}
                version_drift_count = 0
                for entity_id, regimes in loaded_tobit_stats.items():
                    if not isinstance(regimes, dict):
                        continue
                    kept_regimes: dict = {}
                    for regime, stat in regimes.items():
                        if not isinstance(stat, dict):
                            continue
                        stored_version = stat.get(
                            "solar_model_version", _CURRENT_SOLAR_VERSION
                        )
                        if stored_version != _CURRENT_SOLAR_VERSION:
                            version_drift_count += 1
                            continue
                        kept_regimes[regime] = stat
                    if kept_regimes:
                        kept[entity_id] = kept_regimes
                self.coordinator._tobit_sufficient_stats = kept
                self._cleanup_removed_sensors(
                    self.coordinator._tobit_sufficient_stats
                )
                if version_drift_count > 0:
                    _LOGGER.info(
                        "Tobit live-learner: dropped %d (entity, regime) "
                        "sufficient-statistic(s) with stale "
                        "solar_model_version (current = %d).  Affected "
                        "slots will rebuild from cold-start; NLMS "
                        "fallback covers the gap until n_eff ≥ floor.",
                        version_drift_count,
                        _CURRENT_SOLAR_VERSION,
                    )
            else:
                self.coordinator._tobit_sufficient_stats = {}

            self.coordinator._experimental_tobit_live_learner = bool(
                data.get("experimental_tobit_live_learner", False)
            )
            loaded_allow_list = data.get("tobit_live_entities", [])
            if isinstance(loaded_allow_list, list):
                self.coordinator._tobit_live_entities = self._known_sensors(loaded_allow_list)
            else:
                self.coordinator._tobit_live_entities = frozenset()

            # Default-on marker (#918, 1.3.5).  Missing marker → first
            # load after upgrade from <= 1.3.4 (or fresh install).
            # Flip the flag to True and stamp the marker so subsequent
            # loads respect whatever value the user has set (including
            # an explicit disable via set_experimental_tobit_live_learner).
            # Idempotent: a second load with marker=True is a no-op.
            # Persisted via async_save_data; the next save propagates
            # the new flag value AND the marker.  No STORAGE_VERSION
            # bump because this is additive and fresh-install / upgrade
            # both converge on the same end state on first load.
            self.coordinator._tobit_default_applied = bool(
                data.get("_tobit_default_applied", False)
            )
            if not self.coordinator._tobit_default_applied:
                _LOGGER.info(
                    "Tobit live-learner: applying 1.3.5 default-on "
                    "(was %s).  Plausibility-gate v2 decides per entity; "
                    "non-empty allow-list overrides scope.  Disable via "
                    "set_experimental_tobit_live_learner enabled: false "
                    "to opt out — the marker prevents this from "
                    "re-flipping on subsequent loads.",
                    self.coordinator._experimental_tobit_live_learner,
                )
                self.coordinator._experimental_tobit_live_learner = True
                self.coordinator._tobit_default_applied = True

            # Load unit modes
            loaded_unit_modes = data.get("unit_modes", {})
            if isinstance(loaded_unit_modes, dict):
                self.coordinator._unit_modes = loaded_unit_modes
                self._cleanup_removed_sensors(self.coordinator._unit_modes)
            else:
                self.coordinator._unit_modes = {}

            # Load learning buffer per unit
            loaded_buffer = data.get("learning_buffer_per_unit", {})
            if isinstance(loaded_buffer, dict):
                self.coordinator._learning_buffer_per_unit = loaded_buffer
                self._cleanup_removed_sensors(self.coordinator._learning_buffer_per_unit)
            else:
                self.coordinator._learning_buffer_per_unit = {}

            # Load learning buffer aux per unit
            loaded_buffer_aux = data.get("learning_buffer_aux_per_unit", {})
            if isinstance(loaded_buffer_aux, dict):
                self.coordinator._learning_buffer_aux_per_unit = loaded_buffer_aux
                self._cleanup_removed_sensors(self.coordinator._learning_buffer_aux_per_unit)
            else:
                self.coordinator._learning_buffer_aux_per_unit = {}

            # Load learning buffer solar per unit — canonical v4 shape is
            # {entity_id: {"heating": [(s,e,w,impact), ...], "cooling": [...]}}.
            # Legacy flat list is wrapped by the v3->v4 migration.
            loaded_buffer_solar = data.get("learning_buffer_solar_per_unit", {})
            if isinstance(loaded_buffer_solar, dict):
                self.coordinator._learning_buffer_solar_per_unit = {}
                for entity_id, value in loaded_buffer_solar.items():
                    if not isinstance(value, dict):
                        continue
                    self.coordinator._learning_buffer_solar_per_unit[entity_id] = {
                        regime: [
                            tuple(s) if isinstance(s, list) else s for s in samples
                        ]
                        for regime, samples in value.items()
                        if isinstance(samples, list) and regime in ("heating", "cooling")
                    }
                self._cleanup_removed_sensors(self.coordinator._learning_buffer_solar_per_unit)
            else:
                self.coordinator._learning_buffer_solar_per_unit = {}

            # Load parallel 4D solar-coefficient state (#954, storage v6).
            # Canonical shape is emitted directly by ``_migrate_v5_to_v6`` —
            # this load path does not branch on legacy shapes.  Empty dict
            # on first migration; populated by the 4D shadow learner on
            # first qualifying hour.
            loaded_solar_4d = data.get("_solar_coefficients_4d_per_unit", {})
            if isinstance(loaded_solar_4d, dict):
                self.coordinator._solar_coefficients_4d_per_unit = {
                    eid: v for eid, v in loaded_solar_4d.items()
                    if isinstance(v, dict)
                }
                self._cleanup_removed_sensors(
                    self.coordinator._solar_coefficients_4d_per_unit
                )
            else:
                self.coordinator._solar_coefficients_4d_per_unit = {}

            loaded_buffer_solar_4d = data.get("_learning_buffer_solar_4d_per_unit", {})
            if isinstance(loaded_buffer_solar_4d, dict):
                self.coordinator._learning_buffer_solar_4d_per_unit = {
                    eid: v for eid, v in loaded_buffer_solar_4d.items()
                    if isinstance(v, dict)
                }
                self._cleanup_removed_sensors(
                    self.coordinator._learning_buffer_solar_4d_per_unit
                )
            else:
                self.coordinator._learning_buffer_solar_4d_per_unit = {}

            # Solar-window obstruction state (v9).  Canonical shape after
            # ``_migrate_v8_to_v9``: ``{entity_id: {s|e|w: {"low": float|None, "high": float|None}}}``.
            # Empty dict = no entity has a gate.  Refit-required after
            # v7→v8 (gates discarded); v8→v9 preserves existing high-only
            # gates as ``{"low": None, "high": old_value}``.
            loaded_crit = data.get("_critical_elev_per_facade_per_unit", {}) or {}
            if isinstance(loaded_crit, dict):
                self.coordinator._critical_elev_per_facade_per_unit = {}
                for eid, v in loaded_crit.items():
                    if not isinstance(v, dict):
                        continue
                    entity_gates: dict[str, dict[str, float | None]] = {}
                    for f in ("s", "e", "w"):
                        fv = v.get(f)
                        if isinstance(fv, dict) and ("low" in fv or "high" in fv):
                            entity_gates[f] = {
                                "low": float(fv["low"]) if isinstance(fv.get("low"), (int, float)) else None,
                                "high": float(fv["high"]) if isinstance(fv.get("high"), (int, float)) else None,
                            }
                        elif isinstance(fv, (int, float)):
                            # Legacy v8 single float → high-only gate
                            entity_gates[f] = {"low": None, "high": float(fv)}
                        else:
                            entity_gates[f] = {"low": None, "high": None}
                    self.coordinator._critical_elev_per_facade_per_unit[eid] = entity_gates
            else:
                self.coordinator._critical_elev_per_facade_per_unit = {}

            # Load per-unit min-base thresholds (#871).  Absent on legacy
            # installs → empty dict → all gate sites fall back to the
            # global SOLAR_*_MIN_BASE constants.  First-startup calibration
            # in coordinator fills this when ≥14 days of log data exist.
            loaded_thresholds = data.get("per_unit_min_base_thresholds", {})
            if isinstance(loaded_thresholds, dict):
                self.coordinator._per_unit_min_base_thresholds = {
                    eid: float(v)
                    for eid, v in loaded_thresholds.items()
                    if isinstance(v, (int, float)) and v > 0.0
                }
                self._cleanup_removed_sensors(self.coordinator._per_unit_min_base_thresholds)
            else:
                self.coordinator._per_unit_min_base_thresholds = {}

            # Load solar optimizer model
            loaded_solar_optimizer = data.get("solar_optimizer_data", {})
            if loaded_solar_optimizer:
                self.coordinator.solar_optimizer.set_data(loaded_solar_optimizer)

            # Load global learning buffer
            loaded_buffer_global = data.get("learning_buffer_global", {})
            if isinstance(loaded_buffer_global, dict):
                self.coordinator._learning_buffer_global = loaded_buffer_global
            else:
                self.coordinator._learning_buffer_global = {}

            # Load observation counts
            loaded_observation_counts = data.get("observation_counts", {})
            if isinstance(loaded_observation_counts, dict):
                self.coordinator._observation_counts = loaded_observation_counts
                self._cleanup_removed_sensors(self.coordinator._observation_counts)

            # Load aux coefficients — canonical v3 shape is
            # {temp_key: {bucket: float}}.  Legacy float-at-temp entries are
            # expanded to {"normal": float} by the v3 migration.
            loaded_aux_coeff = data.get("aux_coefficients", {})
            if isinstance(loaded_aux_coeff, dict):
                self.coordinator._aux_coefficients = {
                    temp_key: val
                    for temp_key, val in loaded_aux_coeff.items()
                    if isinstance(val, dict)
                }

            # Load daily history — v3 shape uses 'tdd' and 'actual_kwh'.
            # Legacy 'hdd' and 'load' keys are renamed by the v3 migration.
            loaded_daily_history = data.get("daily_history", {})
            if isinstance(loaded_daily_history, dict):
                for entry in loaded_daily_history.values():
                    # Defensive: corrupt hourly_vectors should be dropped rather
                    # than crash downstream stats; not a schema migration.
                    if not entry:
                        continue
                    if "hourly_vectors" in entry and not isinstance(entry["hourly_vectors"], dict):
                        _LOGGER.warning("Invalid hourly_vectors format in daily_history entry. Resetting to None.")
                        entry["hourly_vectors"] = None
                self.coordinator._daily_history = loaded_daily_history
            else:
                _LOGGER.warning("Loaded daily_history is not a dictionary.")

            self.coordinator._accumulated_energy_today = data.get("accumulated_energy_today", 0.0)
            self.coordinator._collector.expected_energy_hour = data.get("accumulated_expected_energy_hour", 0.0)

            # Load daily aux breakdown
            loaded_daily_aux_breakdown = data.get("daily_aux_breakdown", {})
            if isinstance(loaded_daily_aux_breakdown, dict):
                self.coordinator._daily_aux_breakdown = loaded_daily_aux_breakdown
            else:
                self.coordinator._daily_aux_breakdown = {}

            # Load daily individual
            loaded_daily_individual = data.get("daily_individual", {})
            if isinstance(loaded_daily_individual, dict):
                self.coordinator._daily_individual = loaded_daily_individual

                # Cleanup: Remove sensors that are no longer in configuration
                initial_count = len(self.coordinator._daily_individual)
                self._cleanup_removed_sensors(
                    self.coordinator._daily_individual, "daily tracking"
                )

                if len(self.coordinator._daily_individual) < initial_count:
                    # Recalculate accumulated energy today based on remaining valid sensors
                    self.coordinator._accumulated_energy_today = sum(self.coordinator._daily_individual.values())
                    _LOGGER.info(f"Recalculated accumulated_energy_today: {self.coordinator._accumulated_energy_today}")
            else:
                _LOGGER.warning("Loaded daily_individual is not a dictionary.")

            # Load lifetime individual
            loaded_lifetime_individual = data.get("lifetime_individual", {})
            if isinstance(loaded_lifetime_individual, dict):
                self.coordinator._lifetime_individual = loaded_lifetime_individual
                self._cleanup_removed_sensors(
                    self.coordinator._lifetime_individual, "lifetime tracking"
                )

            # Load hourly log — v3 shape uses 'tdd'.  Legacy 'hdd' is renamed
            # by the v3 migration.
            loaded_hourly_log = data.get("hourly_log", [])
            if isinstance(loaded_hourly_log, list):
                self.coordinator._hourly_log = loaded_hourly_log
            else:
                _LOGGER.warning("Loaded hourly_log is not a list.")

            # The user's marks for wrong meter readings, and what follows
            # from them on the hours and days above.
            self.coordinator._invalid_periods = periods_from(data.get("invalid_periods"))
            self.coordinator.refresh_invalid_periods()

            # Load hourly persistence (with hour validation)
            current_time = dt_util.now()
            # Hour starts compared as UTC instants: during the repeated DST
            # fall-back hour, local datetimes sharing a tzinfo compare equal
            # across both passes (fold is ignored), which would restore the
            # first pass's accumulators into the second.
            current_hour = hour_start_utc(current_time)
            stale_energy_baselines = False

            acc_start_iso = data.get("accumulation_start_time")
            if acc_start_iso:
                acc_start_time = dt_util.parse_datetime(acc_start_iso)
                # Only restore if still same hour
                if acc_start_time and hour_start_utc(acc_start_time) == current_hour:
                    self.coordinator._accumulation_start_time = acc_start_time
                    self.coordinator._collector.energy_hour = data.get("accumulated_energy_hour", 0.0)
                    self.coordinator._collector.expected_energy_hour = data.get("accumulated_expected_energy_hour", 0.0)
                    self.coordinator._collector.aux_impact_hour = data.get("accumulated_aux_impact_hour", 0.0)
                    self.coordinator._collector.orphaned_aux = data.get("accumulated_orphaned_aux", 0.0)
                    self.coordinator._collector.aux_breakdown = data.get("accumulated_aux_breakdown", {})
                    self.coordinator._collector.delta_per_unit.update(data.get("hourly_delta_per_unit", {}))
                    self.coordinator._collector.expected_per_unit.update(data.get("hourly_expected_per_unit", {}))
                    self.coordinator._collector.last_minute_processed = data.get("last_minute_processed")
                    # Restore gap filling state
                    self.coordinator.data["current_model_rate"] = data.get("current_model_rate", 0.0)
                    self.coordinator.data["current_unit_breakdown"] = data.get("current_unit_breakdown", {})
                    self.coordinator.data["current_aux_impact_rate"] = data.get("current_aux_impact_rate", 0.0)
                    self.coordinator.data["current_calc_temp"] = data.get("current_calc_temp")
                    _LOGGER.info(f"Restored hourly energy data from {acc_start_time.strftime('%H:%M')}")
                else:
                    # Different hour - start fresh (collector already initialized empty)
                    self.coordinator._accumulation_start_time = None
                    self.coordinator._collector.reset()
                    self.coordinator._collector.last_minute_processed = None
                    # Mark baselines as stale so they are discarded after the
                    # unconditional last_energy_values load below.
                    stale_energy_baselines = True

            # Restore last_hour_processed unconditionally (used to detect missed hourly finalizations)
            saved_last_hour = data.get("last_hour_processed")
            if saved_last_hour is not None:
                self.coordinator._last_hour_processed = int(saved_last_hour)
            self.coordinator._last_hour_start = _parse_hour_start(
                data.get("last_hour_start")
            )

            # Load hourly aggregates (with hour validation)
            aggregates = data.get("hourly_aggregates", {})
            if aggregates and aggregates.get("hour_start"):
                saved_hour = dt_util.parse_datetime(aggregates["hour_start"])
                if saved_hour and hour_start_utc(saved_hour) == current_hour:
                    # Same hour - restore aggregates
                    self.coordinator._collector.start_time = saved_hour
                    self.coordinator._collector.wind_sum = aggregates.get("wind_sum", 0.0)
                    self.coordinator._collector.wind_values = aggregates.get("wind_values", [])
                    for field in ("wind_dir_x_sum", "wind_dir_y_sum", "wind_dir_weight"):
                        setattr(self.coordinator._collector, field, aggregates.get(field, 0.0))
                    self.coordinator._collector.temp_sum = aggregates.get("temp_sum", 0.0)
                    self.coordinator._collector.solar_sum = aggregates.get("solar_sum", 0.0)
                    self.coordinator._collector.bucket_counts = aggregates.get("bucket_counts", {"normal": 0, "high_wind": 0, "extreme_wind": 0, "with_auxiliary_heating": 0})
                    self.coordinator._collector.aux_count = aggregates.get("aux_count", 0)
                    self.coordinator._collector.sample_count = aggregates.get("sample_count", 0)
                    _LOGGER.info(f"Restored {self.coordinator._collector.sample_count} hourly samples from {saved_hour.strftime('%H:%M')}")

            # Restore current effective wind for sensors (prevent 0.0 drop on restart)
            current_wind = 0.0
            wind_restored = False

            # Priority 1: Last sample from current partial hour (if available)
            if self.coordinator._collector.wind_values:
                current_wind = self.coordinator._collector.wind_values[-1]
                wind_restored = True

            # Priority 2: Last completed hour (if no current samples)
            elif self.coordinator._hourly_log:
                last_log = self.coordinator._hourly_log[-1]
                current_wind = last_log.get("effective_wind", 0.0)
                wind_restored = True

            if wind_restored:
                self.coordinator.data["effective_wind"] = current_wind
                _LOGGER.info(f"Restored effective wind state: {current_wind:.2f} m/s")

            # Load last energy values
            loaded_last_values = data.get("last_energy_values", {})
            if isinstance(loaded_last_values, dict):
                self.coordinator._last_energy_values = loaded_last_values
                self._cleanup_removed_sensors(self.coordinator._last_energy_values)
            # Discard stale baselines from a previous hour to prevent cross-hour
            # delta accumulation on the first post-restart reading.
            if stale_energy_baselines:
                self.coordinator._last_energy_values = {}

            # Check if "accumulated_energy_today" is from today, else reset
            last_save_date = data.get("last_save_date")
            today_str = dt_util.now().date().isoformat()

            # Load persisted daily state variables
            self.coordinator.data[ATTR_TDD] = data.get("tdd_accumulated", data.get("hdd_accumulated", 0.0))
            if "forecast_today" in data:
                self.coordinator.data[ATTR_FORECAST_TODAY] = data["forecast_today"]
            if "predicted_kwh" in data:
                self.coordinator.data[ATTR_PREDICTED] = data["predicted_kwh"]
            self.coordinator.data[ATTR_TDD_DAILY_STABLE] = data.get("tdd_daily_stable", data.get("hdd_daily_stable", 0.0))
            if "temp_forecast_today" in data:
                self.coordinator.data[ATTR_TEMP_FORECAST_TODAY] = data["temp_forecast_today"]

            self.coordinator._learned_u_coefficient = data.get("learned_u_coefficient")
            self.coordinator.data["learned_u_coefficient"] = self.coordinator._learned_u_coefficient
            self.coordinator._last_midnight_indoor_temp = data.get("last_midnight_indoor_temp")
            self.coordinator._solar_battery_state = data.get("solar_battery_state", 0.0)
            # Solar carry-over reservoir (#896 follow-up).  Default 0.0
            # on missing — pre-feature storage has no concept of this
            # state; it warms up to steady-state within a few sunny
            # hours once ``battery_thermal_feedback_k > 0`` is enabled.
            # No migration needed; the field is purely additive.
            self.coordinator._solar_carryover_state = data.get("solar_carryover_state", 0.0)
            # Per-direction potential battery (#865).  Default 0.0 on
            # missing — the EMA repopulates within a few sunny hours
            # post-upgrade.  No migration needed; pre-1.3.3 storage has
            # no concept of this state.
            self.coordinator._potential_battery_s = data.get("potential_battery_s", 0.0)
            self.coordinator._potential_battery_e = data.get("potential_battery_e", 0.0)
            self.coordinator._potential_battery_w = data.get("potential_battery_w", 0.0)

            # Load cached forecast (Restore to Long Term Cache immediately)
            cached_daily_raw = data.get("cached_daily_forecast")
            cached_long_term_daily = data.get("cached_long_term_daily")
            cached_date = data.get("cached_forecast_date")

            if cached_daily_raw:
                # Always populate long term cache with available data (even if stale, better than nothing)
                self.coordinator.forecast._cached_long_term_hourly = cached_daily_raw
                # Performance optimization: Rebuild cache index immediately
                self.coordinator.forecast._rebuild_optimized_cache(cached_daily_raw)

                if cached_date == today_str:
                    self.coordinator.forecast._cached_forecast_date = cached_date
                    _LOGGER.info(f"Restored cached hourly forecast for {cached_date}")
                else:
                    _LOGGER.info(f"Restored stale hourly forecast from {cached_date} into long-term cache.")

            if cached_long_term_daily:
                self.coordinator.forecast._cached_long_term_daily = cached_long_term_daily
                _LOGGER.info(f"Restored cached daily forecast ({len(cached_long_term_daily)} items).")

            if last_save_date != today_str:
                _LOGGER.info(f"Daily data reset detected: last_save_date={last_save_date}, today={today_str}")
                self.coordinator._accumulated_energy_today = 0.0
                self.coordinator._daily_individual = {}
                self.coordinator.data[ATTR_TDD] = 0.0
                self.coordinator.data[ATTR_FORECAST_TODAY] = 0.0
                self.coordinator.data[ATTR_PREDICTED] = 0.0
                self.coordinator.data[ATTR_TDD_DAILY_STABLE] = 0.0
                self.coordinator.data[ATTR_TEMP_FORECAST_TODAY] = None

                self.coordinator._last_energy_values = {}
                yesterday = dt_util.now().date() - timedelta(days=1)
                self.coordinator._last_day_processed = yesterday

            # Load last hour stats
            self.coordinator.data[ATTR_LAST_HOUR_ACTUAL] = data.get("last_hour_actual", 0.0)
            self.coordinator.data[ATTR_LAST_HOUR_EXPECTED] = data.get("last_hour_expected", 0.0)
            self.coordinator.data[ATTR_LAST_HOUR_DEVIATION] = data.get("last_hour_deviation", 0.0)
            self.coordinator.data[ATTR_LAST_HOUR_DEVIATION_PCT] = data.get("last_hour_deviation_pct", 0.0)

            # Load configuration values
            if "learning_enabled" in data:
                self.coordinator.learning_enabled = data["learning_enabled"]
            if "auxiliary_heating_active" in data:
                self.coordinator.auxiliary_heating_active = data["auxiliary_heating_active"]
            if "aux_cooldown_active" in data:
                self.coordinator._aux_cooldown_active = data["aux_cooldown_active"]
            if "aux_cooldown_start_time" in data:
                try:
                    self.coordinator._aux_cooldown_start_time = dt_util.parse_datetime(data["aux_cooldown_start_time"])
                except (ValueError, TypeError):
                    self.coordinator._aux_cooldown_start_time = None

            if "learning_rate" in data:
                # Same boundary as coordinator.__init__: a malformed stored
                # value keeps the already-coerced config value.
                self.coordinator.learning_rate = coerce_config_float(
                    data["learning_rate"],
                    self.coordinator.learning_rate,
                    "learning_rate (stored)",
                )

            forecast_history_loaded = False
            if "forecast_history" in data:
                self.coordinator.forecast._forecast_history = data["forecast_history"]
                forecast_history_loaded = True
                # Populate source_breakdown from hourly logs where missing.
                # Post-load enrichment (depends on loaded _hourly_log), not
                # a schema migration.
                for entry in self.coordinator.forecast._forecast_history:
                    if "source_breakdown" not in entry:
                        date_key = entry.get("date")
                        if date_key:
                            breakdown = {}
                            for log in self.coordinator._hourly_log:
                                if log["timestamp"].startswith(date_key):
                                    src = log.get("forecast_source", "unknown")
                                    if src == "unknown":
                                        src = entry.get("source", "primary") # Fallback

                                    if src not in breakdown:
                                        breakdown[src] = {
                                            "hours": 0,
                                            "forecast": 0.0,
                                            "actual": 0.0,
                                            "error": 0.0,
                                            "abs_error": 0.0
                                        }

                                    h_forecast = log.get("forecasted_kwh", 0.0)
                                    h_actual = log.get("actual_kwh", 0.0)
                                    h_error = h_actual - h_forecast

                                    breakdown[src]["hours"] += 1
                                    breakdown[src]["forecast"] += h_forecast
                                    breakdown[src]["actual"] += h_actual
                                    breakdown[src]["error"] += h_error
                                    breakdown[src]["abs_error"] += abs(h_error)

                            if breakdown:
                                # Round breakdown values
                                for src in breakdown:
                                    breakdown[src]["forecast"] = round(breakdown[src]["forecast"], 2)
                                    breakdown[src]["actual"] = round(breakdown[src]["actual"], 2)
                                    breakdown[src]["error"] = round(breakdown[src]["error"], 2)
                                    breakdown[src]["abs_error"] = round(breakdown[src]["abs_error"], 2)
                                entry["source_breakdown"] = breakdown
                            else:
                                # Fallback to legacy if no hourly logs found for that date
                                src = entry.get("source", "primary")
                                entry["source_breakdown"] = {
                                    src: {
                                        "hours": 24, # Assumption for historical entry
                                        "forecast": entry.get("forecast_kwh", 0.0),
                                        "actual": entry.get("actual_kwh", 0.0),
                                        "error": entry.get("error_kwh", 0.0),
                                        "abs_error": entry.get("abs_error_kwh", 0.0)
                                    }
                                }
            # Week-horizon plan log — additive optional key (no STORAGE_VERSION
            # bump): absent on pre-existing stores and old backups, defaulting
            # to [] is exactly what a migration would seed.
            raw_week_plans = data.get("week_plan_history", [])
            self.coordinator.forecast._week_plan_history = (
                raw_week_plans if isinstance(raw_week_plans, list) else []
            )

            if "midnight_forecast_snapshot" in data:
                self.coordinator.forecast._midnight_forecast_snapshot = data["midnight_forecast_snapshot"]
                # Publish to coordinator.data immediately so sensors have values before first update_daily_forecast
                snap = data["midnight_forecast_snapshot"]
                today_str_snap = dt_util.now().date().isoformat()
                if snap.get("date") == today_str_snap:
                    self.coordinator.data[ATTR_MIDNIGHT_FORECAST] = snap["kwh"]
                    self.coordinator.data[ATTR_MIDNIGHT_UNIT_ESTIMATES] = snap.get("unit_estimates")
                    self.coordinator.data[ATTR_MIDNIGHT_UNIT_MODES] = snap.get("unit_modes")
                    _LOGGER.info(f"Restored midnight forecast snapshot: {snap['kwh']:.2f} kWh")

            # Restore Reference and Live Forecasts (fixes persistence bug)
            ref_forecast = data.get("reference_forecast")
            if ref_forecast:
                self.coordinator.forecast._reference_forecast = ref_forecast
                # Rebuild optimized reference map immediately
                self.coordinator.forecast._build_reference_map(ref_forecast)
                _LOGGER.info(f"Restored reference forecast ({len(ref_forecast)} items)")

            p_ref_forecast = data.get("primary_reference_forecast")
            if p_ref_forecast:
                self.coordinator.forecast._primary_reference_forecast = p_ref_forecast
                _LOGGER.info(f"Restored primary reference forecast ({len(p_ref_forecast)} items)")

            s_ref_forecast = data.get("secondary_reference_forecast")
            if s_ref_forecast:
                self.coordinator.forecast._secondary_reference_forecast = s_ref_forecast
                _LOGGER.info(f"Restored secondary reference forecast ({len(s_ref_forecast)} items)")

            live_forecast = data.get("live_forecast")
            if live_forecast:
                self.coordinator.forecast._live_forecast = live_forecast
                # Update long term cache if empty
                if not self.coordinator.forecast._cached_long_term_hourly:
                    self.coordinator.forecast._cached_long_term_hourly = live_forecast
                    self.coordinator.forecast._rebuild_optimized_cache(live_forecast)

            last_live_update = data.get("last_live_update")
            if last_live_update:
                try:
                    self.coordinator.forecast._last_live_update = dt_util.parse_datetime(last_live_update)
                except (ValueError, TypeError):
                    pass

            # Option B: Backfill Forecast History from Hourly Log if empty
            # Only backfill if we didn't explicitly load an empty list (reset state).
            # If key was missing (forecast_history_loaded=False), we treat it as recovery mode.
            if not forecast_history_loaded and self.coordinator._hourly_log:
                self.coordinator.forecast.backfill_history_from_logs()

            # Initialize stats once loaded
            self.coordinator.statistics.calculate_temp_stats()
            self.coordinator.statistics.calculate_potential_savings()

            _LOGGER.info(f"Loaded correlation data: {len(self.coordinator._correlation_data)} temp points, {len(self.coordinator._daily_history)} days history")

        except Exception as e:  # noqa: BLE001 — top-level storage load boundary; surfaces via persistent_notification
            _LOGGER.error(f"Error loading data: {e}", exc_info=True)
            # Part of the state is missing now, and the next save writes what
            # there is.  Keep the file as it was first.
            try:
                copy = await self.coordinator.hass.async_add_executor_job(self._keep_store_copy)
            except OSError as err:
                raise UpdateFailed(
                    f"the stored data is only partly usable ({e!r}) and could not be copied: {err}"
                ) from e
            persistent_notification.async_create(
                self.coordinator.hass,
                title="Heating Analytics: Data Load Error",
                message=(
                    f"Part of the stored data could not be used:\n\n"
                    f"```\n{e!r}\n```\n\n"
                    f"**Heating Analytics runs without that part.** The stored data as it "
                    f"was is kept in:\n\n`{copy}`\n\n"
                    f"To go back, use the `heating_analytics.restore_data` service with a "
                    f"backup, or with this file once it is repaired. "
                    f"The Home Assistant log has the details."
                ),
                notification_id="heating_analytics_load_error"
            )
        finally:
             self.coordinator._is_loaded = True
             self.coordinator.forecast._cached_forecast_uncertainty = None
             self.coordinator.data["daily_individual"] = self.coordinator._daily_individual
             self.coordinator.data["lifetime_individual"] = self.coordinator._lifetime_individual

    def _minify_forecast_data(self, data: list[dict] | None) -> list[dict] | None:
        """Minify forecast data to reduce storage size."""
        if not data:
            return None

        # Only keep fields essential for energy calculation and display
        keep_keys = {
            "datetime", "temperature", "templow", "wind_speed", "wind_gust_speed",
            "condition", "cloud_coverage", "precipitation", "_source"
        }

        minified = []
        for item in data:
            new_item = {k: item[k] for k in keep_keys if k in item}
            minified.append(new_item)
        return minified

    def _build_payload(self) -> dict:
        """The full persisted state, shared by save and backup.

        A new field goes here once.  Backups take it too, so either restore
        it in ``async_restore_data`` or name it in ``_NOT_IN_BACKUP``.
        """
        return {
            "correlation_data": self.coordinator._correlation_data,
            "correlation_data_per_unit": self.coordinator._correlation_data_per_unit,
            "learning_buffer_per_unit": self.coordinator._learning_buffer_per_unit,
            "observation_counts": self.coordinator._observation_counts,
            # One entry per day (~200 bytes each).  Even 10 years is only
            # ~730 KB — negligible on any hardware.  No pruning; this gives
            # compare_periods unlimited range (#820).
            "daily_history": self.coordinator._daily_history,
            "hourly_log": self.coordinator._hourly_log,
            "accumulated_energy_today": self.coordinator._accumulated_energy_today,
            "daily_aux_breakdown": self.coordinator._daily_aux_breakdown,
            "daily_individual": self.coordinator._daily_individual,
            "lifetime_individual": self.coordinator._lifetime_individual,
            "accumulated_energy_hour": self.coordinator._collector.energy_hour,
            "accumulated_expected_energy_hour": self.coordinator._collector.expected_energy_hour,
            "accumulated_aux_impact_hour": self.coordinator._collector.aux_impact_hour,
            "accumulated_orphaned_aux": self.coordinator._collector.orphaned_aux,
            "accumulated_aux_breakdown": self.coordinator._collector.aux_breakdown,
            "hourly_delta_per_unit": self.coordinator._hourly_delta_per_unit,
            "hourly_expected_per_unit": self.coordinator._hourly_expected_per_unit,
            "last_minute_processed": self.coordinator._collector.last_minute_processed,
            "last_hour_processed": self.coordinator._last_hour_processed,
            # UTC start of the hour being accumulated; the hour
            # number above cannot tell a repeated DST hour apart.
            "last_hour_start": (
                self.coordinator._last_hour_start.isoformat()
                if self.coordinator._last_hour_start else None
            ),
            # Persist critical state for robust gap filling (resolves race condition)
            "current_model_rate": self.coordinator.data.get("current_model_rate", 0.0),
            "current_unit_breakdown": self.coordinator.data.get("current_unit_breakdown", {}),
            "current_aux_impact_rate": self.coordinator.data.get("current_aux_impact_rate", 0.0),
            "current_calc_temp": self.coordinator.data.get("current_calc_temp"),
            "accumulation_start_time": self.coordinator._accumulation_start_time.isoformat() if self.coordinator._accumulation_start_time else None,
            "hourly_aggregates": {
                "hour_start": self.coordinator._collector.start_time.isoformat() if self.coordinator._collector.start_time else None,
                "wind_sum": self.coordinator._collector.wind_sum,
                "wind_values": self.coordinator._collector.wind_values,
                "wind_dir_x_sum": self.coordinator._collector.wind_dir_x_sum,
                "wind_dir_y_sum": self.coordinator._collector.wind_dir_y_sum,
                "wind_dir_weight": self.coordinator._collector.wind_dir_weight,
                "temp_sum": self.coordinator._collector.temp_sum,
                "solar_sum": self.coordinator._collector.solar_sum,
                "bucket_counts": self.coordinator._collector.bucket_counts,
                "aux_count": self.coordinator._collector.aux_count,
                "sample_count": self.coordinator._collector.sample_count,
            },
            "last_energy_values": self.coordinator._last_energy_values,
            "last_save_date": dt_util.now().date().isoformat(),
            "last_updated": dt_util.now().isoformat(),
            "learned_u_coefficient": self.coordinator._learned_u_coefficient,
            "last_midnight_indoor_temp": self.coordinator._last_midnight_indoor_temp,
            "solar_battery_state": self.coordinator._solar_battery_state,
            "solar_carryover_state": self.coordinator._solar_carryover_state,
            "potential_battery_s": self.coordinator._potential_battery_s,
            "potential_battery_e": self.coordinator._potential_battery_e,
            "potential_battery_w": self.coordinator._potential_battery_w,
            "battery_model": "ema",
            "tdd_accumulated": self.coordinator.data.get(ATTR_TDD, 0.0),
            "forecast_today": self.coordinator.data.get(ATTR_FORECAST_TODAY, 0.0),
            "predicted_kwh": self.coordinator.data.get(ATTR_PREDICTED, 0.0),
            "tdd_daily_stable": self.coordinator.data.get(ATTR_TDD_DAILY_STABLE, 0.0),
            "temp_forecast_today": self.coordinator.data.get(ATTR_TEMP_FORECAST_TODAY),
            "cached_daily_forecast": self._minify_forecast_data(self.coordinator.forecast._cached_long_term_hourly),
            "cached_long_term_daily": self._minify_forecast_data(self.coordinator.forecast._cached_long_term_daily),
            "cached_forecast_date": self.coordinator.forecast._cached_forecast_date,
            "forecast_history": self.coordinator.forecast._forecast_history,
            "week_plan_history": self.coordinator.forecast._week_plan_history,
            "midnight_forecast_snapshot": self.coordinator.forecast._midnight_forecast_snapshot,
            "reference_forecast": self._minify_forecast_data(self.coordinator.forecast._reference_forecast),
            "primary_reference_forecast": self._minify_forecast_data(self.coordinator.forecast._primary_reference_forecast),
            "secondary_reference_forecast": self._minify_forecast_data(self.coordinator.forecast._secondary_reference_forecast),
            "live_forecast": self._minify_forecast_data(self.coordinator.forecast._live_forecast),
            "last_live_update": self.coordinator.forecast._last_live_update.isoformat() if self.coordinator.forecast._last_live_update else None,
            "last_hour_actual": self.coordinator.data.get(ATTR_LAST_HOUR_ACTUAL, 0.0),
            "last_hour_expected": self.coordinator.data.get(ATTR_LAST_HOUR_EXPECTED, 0.0),
            "last_hour_deviation": self.coordinator.data.get(ATTR_LAST_HOUR_DEVIATION, 0.0),
            "last_hour_deviation_pct": self.coordinator.data.get(ATTR_LAST_HOUR_DEVIATION_PCT, 0.0),
            "learning_enabled": self.coordinator.learning_enabled,
            "auxiliary_heating_active": self.coordinator.auxiliary_heating_active,
            "aux_cooldown_active": self.coordinator._aux_cooldown_active,
            "aux_cooldown_start_time": self.coordinator._aux_cooldown_start_time.isoformat() if self.coordinator._aux_cooldown_start_time else None,
            "learning_rate": self.coordinator.learning_rate,
            "solar_correction_percent": self.coordinator.solar_correction_percent,
            "aux_coefficients": self.coordinator._aux_coefficients,
            "aux_coefficients_per_unit": self.coordinator._aux_coefficients_per_unit,
            "learning_buffer_global": self.coordinator._learning_buffer_global,
            "learning_buffer_aux_per_unit": self.coordinator._learning_buffer_aux_per_unit,
            "solar_coefficients_per_unit": self.coordinator._solar_coefficients_per_unit,
            "learning_buffer_solar_per_unit": self.coordinator._learning_buffer_solar_per_unit,
            # Parallel 4D solar-coefficient state (#954, storage v6).
            "_solar_coefficients_4d_per_unit": self.coordinator._solar_coefficients_4d_per_unit,
            "_learning_buffer_solar_4d_per_unit": self.coordinator._learning_buffer_solar_4d_per_unit,
            # Per-entity direct-beam obstruction state (#1009, storage v8).
            "_critical_elev_per_facade_per_unit": self.coordinator._critical_elev_per_facade_per_unit,
            "per_unit_min_base_thresholds": self.coordinator._per_unit_min_base_thresholds,
            "unit_modes": self.coordinator._unit_modes,
            "solar_optimizer_data": self.coordinator.solar_optimizer.get_data(),
            "last_batch_fit_per_unit": self.coordinator._last_batch_fit_per_unit,
            "heat_source": self.coordinator._heat_source_state,
            "invalid_periods": self.coordinator._invalid_periods,
            # Tobit live-learner state (#904 stage 3, storage v5).
            # When the master flag is False these fields persist
            # untouched — flag-off installs save the migrated v5
            # defaults and load them back identically.
            "tobit_sufficient_stats": self.coordinator._tobit_sufficient_stats,
            "experimental_tobit_live_learner": self.coordinator._experimental_tobit_live_learner,
            "tobit_live_entities": list(self.coordinator._tobit_live_entities),
            # Default-on marker (#918, 1.3.5).  Persisted so the
            # load-time flip happens exactly once per install,
            # and so an explicit user-disable via
            # set_experimental_tobit_live_learner survives
            # restart.
            "_tobit_default_applied": bool(
                getattr(self.coordinator, "_tobit_default_applied", False)
            ),
        }

    async def async_save_data(self, force: bool = False):
        """Save data to storage with rate limiting."""
        async with self._save_lock:
            try:
                now = dt_util.now()
                if not force and self._last_save_time is not None:
                    elapsed = (now - self._last_save_time).total_seconds()
                    if elapsed < self._save_debounce_seconds:
                        _LOGGER.debug(f"Skipping save (rate limit): {elapsed:.1f}s < {self._save_debounce_seconds}s")
                        return

                await self._store.async_save(self._build_payload())
                self._last_save_time = now
                _LOGGER.debug("Data saved successfully")
            except Exception as e:  # noqa: BLE001 — periodic save; crashing coordinator on transient disk error is worse than logging
                _LOGGER.error(f"Error saving data: {e}")

    async def async_reset_learning_data(self):
        """Reset the learning data (correlation model)."""
        self.coordinator._correlation_data.clear()
        self.coordinator._correlation_data_per_unit.clear()
        self.coordinator._learning_buffer_per_unit.clear()
        self.coordinator._learning_buffer_global.clear()
        self.coordinator._observation_counts.clear()
        # Clear aux data (global + per-unit)
        self.coordinator._aux_coefficients.clear()
        self.coordinator._aux_coefficients_per_unit.clear()
        self.coordinator._learning_buffer_aux_per_unit.clear()
        # Clear unit solar data
        self.coordinator._solar_coefficients_per_unit.clear()
        self.coordinator._learning_buffer_solar_per_unit.clear()
        # Clear last-batch-fit observability dict — stale once coefficients
        # are reset (the recorded "before/after" no longer matches state).
        self.coordinator._last_batch_fit_per_unit.clear()
        # Clear daily learning U-coefficient
        self.coordinator._learned_u_coefficient = None
        await self.async_save_data(force=True)
        _LOGGER.info("Learning data reset successfully.")

    async def async_backup_data(self, file_path: str):
        """Backup full system state to JSON file."""
        file_path = self._validate_external_path(file_path)
        _LOGGER.info(f"Starting full system backup to {file_path}")

        def _write_json():
            directory = os.path.dirname(file_path)
            if directory and not os.path.exists(directory):
                os.makedirs(directory, exist_ok=True)

            with open(file_path, mode='wb') as f:
                f.write(content)

        try:
            # Serialised here, not in the job: the payload refers to the live
            # state, which the event loop goes on changing while the job runs.
            # orjson is what Home Assistant's own Store saves the same state with.
            def _serialise(extra: dict) -> bytes:
                return orjson.dumps(
                    {
                        key: value for key, value in self._build_payload().items()
                        if key not in _NOT_IN_BACKUP
                    } | extra,
                    option=orjson.OPT_INDENT_2 | orjson.OPT_NON_STR_KEYS,
                    default=str,
                )

            if self.coordinator.hourly_archive_known is True:
                # Locked, so no month moves from the log to the archive and
                # no sensor is replaced between the copies of the two.
                async with self.coordinator._archive.lock:
                    archived = await self.coordinator._archive.async_backup()
                    content = _serialise({_BACKUP_ARCHIVE: archived} if archived else {})
            else:
                content = _serialise({})
            await self.coordinator.hass.async_add_executor_job(_write_json)
            _LOGGER.info(f"Backup completed successfully to {file_path}")
        except Exception as e:  # noqa: BLE001 — service handler; re-raises after logging so HA surfaces the error
            _LOGGER.error(f"Backup failed: {e}")
            raise e

    async def async_restore_data(self, file_path: str):
        """Restore full system state from JSON file."""
        file_path = self._validate_external_path(file_path)
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        _LOGGER.info(f"Starting full system restore from {file_path}")

        def _read_json():
            with open(file_path, mode='r', encoding='utf-8') as f:
                return json.load(f)

        try:
            data = await self.coordinator.hass.async_add_executor_job(_read_json)

            if isinstance(data.get("data"), dict) and "version" in data:
                data = data["data"]  # a copy of the storage file itself

            if "correlation_data" not in data and "daily_history" not in data:
                 raise ValueError("Invalid backup file: Missing critical keys.")

            backup_archive = data.pop(_BACKUP_ARCHIVE, None)
            archive_problem = None

            # Run schema migration on the backup file so pre-v3 snapshots
            # restore cleanly.  HA Store's migrate hook does not apply to
            # ad-hoc JSON backups.
            data = _migrate_pre_v3(
                data,
                solar_azimuth=getattr(self.coordinator, "solar_azimuth", 0.0),
                solar_battery_decay=getattr(self.coordinator, "solar_battery_decay", SOLAR_BATTERY_DECAY),
            )
            data = _migrate_v3_to_v4(data)
            data = _migrate_v4_to_v5(data)
            data = _migrate_v5_to_v6(data)  # #954: 4D solar scaffolding
            data = _migrate_v6_to_v7(data)  # #991: per-facade obstruction state
            data = _migrate_v7_to_v8(data)  # #1009: per-entity obstruction state
            data = _migrate_v8_to_v9(data)  # v9: solar-window low+high gate
            data = _migrate_v9_to_v10(  # v10: BP of each day's stored tdd
                data, getattr(self.coordinator, "balance_point", None),
            )

            if backup_archive or self.coordinator.hourly_archive_known is True:
                data["hourly_log"], archive_problem = await self._async_restore_archive(
                    data, backup_archive
                )

            # Apply Data.  ``_NOT_IN_BACKUP`` fields are ignored when an older
            # backup has them; see the reasons there.  Nothing awaits until all
            # of it is in place, so no sensor is replaced and no month archived
            # between the archive step above and the log set here.
            self.coordinator._correlation_data.clear()
            self.coordinator._correlation_data.update(data.get("correlation_data", {}))

            self.coordinator._correlation_data_per_unit = data.get("correlation_data_per_unit", {})
            self.coordinator._learning_buffer_per_unit = data.get("learning_buffer_per_unit", {})
            self.coordinator._observation_counts = data.get("observation_counts", {})

            self.coordinator._daily_history = data.get("daily_history", {})
            self.coordinator._hourly_log = data.get("hourly_log", [])
            # A backup from before the marks existed says nothing about them.
            if "invalid_periods" in data:
                self.coordinator._invalid_periods = periods_from(data["invalid_periods"])
            self.coordinator.refresh_invalid_periods()

            self.coordinator._accumulated_energy_today = data.get("accumulated_energy_today", 0.0)
            self.coordinator._daily_aux_breakdown = data.get("daily_aux_breakdown", {})
            self.coordinator._daily_individual = data.get("daily_individual", {})
            self.coordinator._lifetime_individual = data.get("lifetime_individual", {})

            self.coordinator.data[ATTR_TDD] = data.get("tdd_accumulated", data.get("hdd_accumulated", 0.0))

            self.coordinator._solar_battery_state = data.get("solar_battery_state", 0.0)
            # Solar carry-over reservoir (#896 follow-up) — see async_load_data.
            self.coordinator._solar_carryover_state = data.get("solar_carryover_state", 0.0)
            # Per-direction potential battery (#865) — see async_load_data.
            self.coordinator._potential_battery_s = data.get("potential_battery_s", 0.0)
            self.coordinator._potential_battery_e = data.get("potential_battery_e", 0.0)
            self.coordinator._potential_battery_w = data.get("potential_battery_w", 0.0)

            self.coordinator.data[ATTR_LAST_HOUR_ACTUAL] = data.get("last_hour_actual", 0.0)
            self.coordinator.data[ATTR_LAST_HOUR_EXPECTED] = data.get("last_hour_expected", 0.0)
            self.coordinator.data[ATTR_LAST_HOUR_DEVIATION] = data.get("last_hour_deviation", 0.0)
            self.coordinator.data[ATTR_LAST_HOUR_DEVIATION_PCT] = data.get("last_hour_deviation_pct", 0.0)

            if "learning_enabled" in data:
                self.coordinator.learning_enabled = data["learning_enabled"]
            if "auxiliary_heating_active" in data:
                self.coordinator.auxiliary_heating_active = data["auxiliary_heating_active"]
            if "aux_cooldown_active" in data:
                self.coordinator._aux_cooldown_active = data["aux_cooldown_active"]
            if "aux_cooldown_start_time" in data:
                try:
                    self.coordinator._aux_cooldown_start_time = dt_util.parse_datetime(data["aux_cooldown_start_time"])
                except (ValueError, TypeError):
                    self.coordinator._aux_cooldown_start_time = None

            if "learning_rate" in data:
                # Same boundary as coordinator.__init__: a malformed stored
                # value keeps the already-coerced config value.
                self.coordinator.learning_rate = coerce_config_float(
                    data["learning_rate"],
                    self.coordinator.learning_rate,
                    "learning_rate (stored)",
                )
            if "solar_correction_percent" in data:
                self.coordinator.solar_correction_percent = data["solar_correction_percent"]

            # Restore Aux Data (global + per-unit)
            loaded_aux = data.get("aux_coefficients", {})
            if isinstance(loaded_aux, dict):
                self.coordinator._aux_coefficients = loaded_aux
            self.coordinator._aux_coefficients_per_unit = data.get("aux_coefficients_per_unit", {})
            self.coordinator._learning_buffer_aux_per_unit = data.get("learning_buffer_aux_per_unit", {})

            # Restore Unit Solar Data (clamp components >= 0).  Shape is
            # already canonical v4 (mode-stratified) after the migration above.
            raw_solar = data.get("solar_coefficients_per_unit", {})
            self.coordinator._solar_coefficients_per_unit = {
                eid: _sanitize_stratified(v)
                for eid, v in raw_solar.items()
                if isinstance(v, dict)
            }
            # Restore last batch-fit summaries (observability-only, optional).
            raw_last_batch_fit = data.get("last_batch_fit_per_unit", {})
            self.coordinator._last_batch_fit_per_unit = {
                eid: v for eid, v in raw_last_batch_fit.items()
                if isinstance(v, dict)
            } if isinstance(raw_last_batch_fit, dict) else {}
            self.coordinator._heat_source_state = _heat_source_state_from(
                data.get("heat_source")
            )
            raw_buffer_solar = data.get("learning_buffer_solar_per_unit", {})
            self.coordinator._learning_buffer_solar_per_unit = {}
            for eid, buf in raw_buffer_solar.items():
                if not isinstance(buf, dict):
                    continue
                self.coordinator._learning_buffer_solar_per_unit[eid] = {
                    regime: [
                        tuple(s) if isinstance(s, list) else s for s in samples
                    ]
                    for regime, samples in buf.items()
                    if isinstance(samples, list) and regime in ("heating", "cooling")
                }

            # Restore parallel 4D solar state (#954, storage v6).  Migration
            # above seeds empty dicts on pre-v6 backups.
            raw_solar_4d = data.get("_solar_coefficients_4d_per_unit", {})
            self.coordinator._solar_coefficients_4d_per_unit = {
                eid: v for eid, v in raw_solar_4d.items()
                if isinstance(v, dict)
            } if isinstance(raw_solar_4d, dict) else {}
            raw_buffer_solar_4d = data.get("_learning_buffer_solar_4d_per_unit", {})
            self.coordinator._learning_buffer_solar_4d_per_unit = {
                eid: v for eid, v in raw_buffer_solar_4d.items()
                if isinstance(v, dict)
            } if isinstance(raw_buffer_solar_4d, dict) else {}

            # Restore solar-window obstruction state (v9).
            raw_crit = data.get("_critical_elev_per_facade_per_unit", {}) or {}
            if isinstance(raw_crit, dict):
                self.coordinator._critical_elev_per_facade_per_unit = {}
                for eid, v in raw_crit.items():
                    if not isinstance(v, dict):
                        continue
                    entity_gates: dict[str, dict[str, float | None]] = {}
                    for f in ("s", "e", "w"):
                        fv = v.get(f)
                        if isinstance(fv, dict) and ("low" in fv or "high" in fv):
                            entity_gates[f] = {
                                "low": float(fv["low"]) if isinstance(fv.get("low"), (int, float)) else None,
                                "high": float(fv["high"]) if isinstance(fv.get("high"), (int, float)) else None,
                            }
                        elif isinstance(fv, (int, float)):
                            entity_gates[f] = {"low": None, "high": float(fv)}
                        else:
                            entity_gates[f] = {"low": None, "high": None}
                    self.coordinator._critical_elev_per_facade_per_unit[eid] = entity_gates
            else:
                self.coordinator._critical_elev_per_facade_per_unit = {}

            # Backups made before these fields were included say nothing about
            # them, so a missing key keeps the current value.
            forecast = self.coordinator.forecast
            for key, owner, attr in (
                ("unit_modes", self.coordinator, "_unit_modes"),
                ("learned_u_coefficient", self.coordinator, "_learned_u_coefficient"),
                ("learning_buffer_global", self.coordinator, "_learning_buffer_global"),
                ("forecast_history", forecast, "_forecast_history"),
                ("week_plan_history", forecast, "_week_plan_history"),
            ):
                if key in data:
                    setattr(owner, attr, data[key])
            self.coordinator.data["learned_u_coefficient"] = self.coordinator._learned_u_coefficient
            forecast._cached_forecast_uncertainty = None
            # Ignores empty data, so this one keeps the current value too.
            self.coordinator.solar_optimizer.set_data(data.get("solar_optimizer_data", {}))

            # Restore Tobit live-learner state — CONDITIONAL on whether
            # the backup actually contains it.  The discriminator is
            # ``_tobit_default_applied``: this marker is added in 1.3.5+
            # save paths but is NOT seeded by ``_migrate_v4_to_v5``
            # (which only seeds the three v5-introduced fields:
            # ``tobit_sufficient_stats``, ``experimental_tobit_live_learner``,
            # ``tobit_live_entities`` — all to safe defaults).  So the
            # marker's presence after migrations have run is a clean
            # signal of "this backup was taken from a marker-aware
            # install" — use it to decide whether to overwrite current-
            # session state.  For pre-1.3.5 backups: preserve current
            # session (no overwrite, no re-flip).  For 1.3.5+ backups:
            # restore all four fields verbatim from backup — including
            # an explicit user-disable.  Pre-fix this path unconditionally
            # re-flipped the marker when missing from data, which
            # clobbered every user-disable on every restore.
            from .const import SOLAR_MODEL_VERSION as _CURRENT_SOLAR_VERSION_RESTORE
            if "_tobit_default_applied" in data:
                self.coordinator._tobit_default_applied = bool(
                    data["_tobit_default_applied"]
                )
                self.coordinator._experimental_tobit_live_learner = bool(
                    data.get("experimental_tobit_live_learner", True)
                )
                loaded_allow_list = data.get("tobit_live_entities", [])
                if isinstance(loaded_allow_list, list):
                    self.coordinator._tobit_live_entities = self._known_sensors(loaded_allow_list)
                else:
                    self.coordinator._tobit_live_entities = frozenset()
                loaded_tobit_stats = data.get("tobit_sufficient_stats", {})
                if isinstance(loaded_tobit_stats, dict):
                    kept: dict = {}
                    for entity_id_t, regimes in loaded_tobit_stats.items():
                        if not isinstance(regimes, dict):
                            continue
                        kept_regimes: dict = {}
                        for regime_t, stat in regimes.items():
                            if not isinstance(stat, dict):
                                continue
                            stored_version = stat.get(
                                "solar_model_version", _CURRENT_SOLAR_VERSION_RESTORE
                            )
                            if stored_version != _CURRENT_SOLAR_VERSION_RESTORE:
                                continue
                            kept_regimes[regime_t] = stat
                        if kept_regimes:
                            kept[entity_id_t] = kept_regimes
                    self.coordinator._tobit_sufficient_stats = kept
                else:
                    self.coordinator._tobit_sufficient_stats = {}
            # else: backup is pre-1.3.5 / pre-marker.  Preserve current
            # session's Tobit state — don't touch any field.  Migration
            # has seeded data["tobit_sufficient_stats"] = {} etc. but
            # those are migration safe-defaults, not the backup's
            # intent, so we explicitly do NOT read them.

            if self.coordinator.hourly_archive_enabled is True:
                # An older backup's log starts long ago.
                await self.coordinator.async_trim_hourly_log()

            await self.async_save_data(force=True)

            self.coordinator.statistics.calculate_temp_stats()
            self.coordinator.statistics.calculate_potential_savings()

            _LOGGER.info("System restored successfully.")

        except Exception as e:  # noqa: BLE001 — service handler; re-raises after logging so HA surfaces the error
            _LOGGER.error(f"Restore failed: {e}")
            raise e
        if archive_problem is not None:
            raise HomeAssistantError(
                "The backup is restored, except the archived hours: "
                f"{archive_problem}. Restoring it again adds what is missing."
            )

    async def _async_restore_archive(
        self, data: dict, backup_archive
    ) -> tuple[list[dict], Exception | None]:
        """Restore the hourly archive; returns the live log to put in place.

        Hours the backup has become what they were, as with everything else
        that is restored, and hours imported from a CSV file since are gone.
        Hours logged here since are kept in the archive.  With a retention in
        days, the log gets the hours inside it from the
        backup's archive instead (and the archive its files, if Archive has
        been chosen before).  A problem is returned, not raised, so that the
        rest of the backup is restored.
        """
        archive = self.coordinator._archive
        known = self.coordinator.hourly_archive_known is True
        enabled = self.coordinator.hourly_archive_enabled is True
        log = data.get("hourly_log", [])
        # The backup's sensors are those of the moment it was made.
        made_at = timestamp_instant(data.get("last_updated")) or max(
            filter(None, map(log_entry_instant, log)), default=None
        )
        try:
            if backup_archive and (
                not isinstance(backup_archive, dict)
                or backup_archive.get("format") != ARCHIVE_FORMAT
            ):
                raise HomeAssistantError(
                    "the backup's hourly archive cannot be read by this version"
                )
            if not known:
                limit = self.coordinator._hourly_log_max_entries
                return await archive.async_fill_restored_log(log, backup_archive, [], limit), None
            async with archive.lock:
                later = await archive.async_later_edits(backup_archive, made_at)
                for entry in log:
                    apply_edits(entry, later)
                extra = []
                if not enabled:
                    limit = self.coordinator._hourly_log_max_entries
                    # The next trim deletes what is over the limit.
                    extra = log[:max(0, len(log) - limit)]
                    log = await archive.async_fill_restored_log(log, backup_archive, later, limit)
                # The backup's own hours, before they are brought up to date.
                restored = {log_entry_instant(e) for e in data.get("hourly_log", [])}
                await archive.async_add_backup(backup_archive, later, extra, restored)
        except Exception as err:  # noqa: BLE001 — returned, and raised when the rest is restored
            _LOGGER.error("Restore: the hourly archive was not (all) restored: %s", err)
            return log, err
        finally:
            if known:
                self.coordinator._archive_state_changed()
        return log, None

    def _append_to_csv_with_schema_evolution(self, file_path: str, row: dict):
        """Append a row to CSV with schema evolution and safe writing."""
        # Auto-log paths come from the config entry, not a service call, but
        # they are the same validation class.  Skip-and-report instead of
        # raise — this runs from the hourly/daily loop, and a bad configured
        # path must not break processing.  Warn once per path, not hourly.
        try:
            file_path = self._validate_external_path(file_path)
        except HomeAssistantError as err:
            if file_path not in self._csv_paths_warned:
                self._csv_paths_warned.add(file_path)
                _LOGGER.error("CSV auto-logging skipped: %s", err)
            return
        # Defensive check: filter out None keys to prevent CSV writer errors
        invalid_keys = [k for k in row.keys() if k is None or not isinstance(k, str)]
        if invalid_keys:
            _LOGGER.warning(f"CSV row contains invalid keys (None or non-string): {invalid_keys}. Filtering them out.")
            row = {k: v for k, v in row.items() if k is not None and isinstance(k, str)}

        if not row:
            _LOGGER.error(f"CSV row is empty after filtering invalid keys. Skipping write to {file_path}")
            return

        current_keys = list(row.keys())
        existing_header = None
        rows_to_rewrite = None
        file_exists = os.path.isfile(file_path)

        if file_exists:
            try:
                with open(file_path, 'r', newline='', encoding='utf-8') as f:
                    reader = csv.reader(f)
                    try:
                        existing_header = next(reader)
                    except StopIteration:
                        pass # Empty file
            except (OSError, UnicodeDecodeError, csv.Error) as e:
                _LOGGER.error(f"Error reading CSV header from {file_path}: {e}")
                return

        if existing_header:
            # Check for new columns
            new_columns = [k for k in current_keys if k not in existing_header]

            if new_columns:
                _LOGGER.info(f"CSV Schema change detected for {file_path}. Adding columns: {new_columns}")

                # Read full file to rewrite
                try:
                    with open(file_path, 'r', newline='', encoding='utf-8') as f:
                        reader = csv.DictReader(f)
                        rows_to_rewrite = list(reader)
                except (OSError, UnicodeDecodeError, csv.Error) as e:
                     _LOGGER.error(f"Error reading full CSV for migration {file_path}: {e}")
                     return

                target_header = existing_header + new_columns

                # Atomic Write: Write to temp file then rename
                temp_path = file_path + ".tmp"
                try:
                    with open(temp_path, 'w', newline='', encoding='utf-8') as f:
                        writer = csv.DictWriter(f, fieldnames=target_header)
                        writer.writeheader()
                        if rows_to_rewrite:
                            writer.writerows(rows_to_rewrite)
                        writer.writerow(row)

                    # Atomic replacement
                    os.replace(temp_path, file_path)

                except (OSError, csv.Error) as e:
                    _LOGGER.error(f"Error rewriting CSV {file_path}: {e}")
                    if os.path.exists(temp_path):
                        os.remove(temp_path)

            else:
                # APPEND SAFE (Use existing header order)
                try:
                    with open(file_path, 'a', newline='', encoding='utf-8') as f:
                        writer = csv.DictWriter(f, fieldnames=existing_header)
                        writer.writerow(row)
                except (OSError, csv.Error) as e:
                    _LOGGER.error(f"Error appending to CSV {file_path}: {e}")
        else:
            # NEW FILE
            try:
                directory = os.path.dirname(file_path)
                if directory and not os.path.exists(directory):
                    os.makedirs(directory, exist_ok=True)

                with open(file_path, 'w', newline='', encoding='utf-8') as f:
                    writer = csv.DictWriter(f, fieldnames=current_keys)
                    writer.writeheader()
                    writer.writerow(row)
            except (OSError, csv.Error) as e:
                _LOGGER.error(f"Error creating CSV {file_path}: {e}")

    async def append_hourly_log_csv(self, log_entry: dict):
        """Append a log entry to the hourly CSV file if enabled."""
        if not self.coordinator.csv_auto_logging:
            return

        file_path = self.coordinator.csv_hourly_path
        if not file_path:
            return

        # Built here, not in the job: a unit renamed meanwhile would be read
        # under its old id and logged as 0.
        # Flatten log entry (expand unit breakdown if needed)
        # We need to flatten unit_breakdown and unit_expected_breakdown
        row = {
            "timestamp": log_entry["timestamp"],
            "hour": log_entry["hour"],
            "temp": log_entry["temp"],
            "inertia_temp": log_entry["inertia_temp"],
            "effective_wind": log_entry["effective_wind"],
            "wind_bucket": log_entry["wind_bucket"],
            "wind_bearing": log_entry.get("wind_bearing"),
            "wind_steadiness": log_entry.get("wind_steadiness"),
            "actual_kwh": log_entry["actual_kwh"],
            "expected_kwh": log_entry["expected_kwh"],
            "forecasted_kwh": log_entry.get("forecasted_kwh", 0.0),
            "deviation": log_entry["deviation"],
            "auxiliary_active": log_entry["auxiliary_active"],
            "solar_factor": log_entry.get("solar_factor", 0.0),
            "solar_impact_kwh": self.coordinator.hourly_solar_impact_kwh(log_entry),
            "model_updated": log_entry.get("model_updated", False),
        }

        # Add columns for each configured sensor.
        for i, entity_id in enumerate(self.coordinator.energy_sensors):
             # Actual
             act = log_entry.get("unit_breakdown", {}).get(entity_id, 0.0)
             row[f"unit_{i}_actual"] = act
             # Expected
             exp = log_entry.get("unit_expected_breakdown", {}).get(entity_id, 0.0)
             row[f"unit_{i}_expected"] = exp

        def _write_row():
            self._append_to_csv_with_schema_evolution(file_path, row)

        try:
             await self.coordinator.hass.async_add_executor_job(_write_row)
        except (OSError, csv.Error) as e:
             _LOGGER.warning(f"Failed to write to hourly CSV: {e}")

    async def append_daily_log_csv(self, log_entry: dict):
        """Append a log entry to the daily CSV file if enabled."""
        if not self.coordinator.csv_auto_logging:
            return

        file_path = self.coordinator.csv_daily_path
        if not file_path:
            return

        def _write_row():
            self._append_to_csv_with_schema_evolution(file_path, log_entry)

        try:
             await self.coordinator.hass.async_add_executor_job(_write_row)
        except (OSError, csv.Error) as e:
             _LOGGER.warning(f"Failed to write to daily CSV: {e}")

    async def export_csv_data(self, file_path: str, export_type: str):
        """Export data to CSV."""
        file_path = self._validate_external_path(file_path)
        if export_type == "daily" or self.coordinator.hourly_archive_enabled is not True:
            await self._async_export_csv(file_path, export_type)
            return
        # Locked: the months are read one by one, twice, and a sensor that is
        # replaced meanwhile would get two names.
        try:
            async with self.coordinator._archive.lock:
                await self._async_export_csv(file_path, export_type, self.coordinator._archive)
        finally:
            self.coordinator._archive_state_changed()

    async def _async_export_csv(
        self, file_path: str, export_type: str, archive: HourlyArchive | None = None
    ):
        """Write the CSV; an hourly one with the hours of ``archive`` first."""
        _LOGGER.info(f"Exporting {export_type} data to {file_path}")

        # Copied here, not in the job: the event loop goes on changing the
        # live objects while the job runs.  Only what the CSV reads is copied
        # in depth; other nested fields are left out of the file.
        units = list(self.coordinator.energy_sensors)
        if export_type == "daily":
            data = {day: dict(stats) for day, stats in self.coordinator._daily_history.items()}
            for stats in data.values():
                if isinstance(vectors := stats.get("hourly_vectors"), dict):
                    stats["hourly_vectors"] = {
                        k: list(v) if isinstance(v, list) else v for k, v in vectors.items()
                    }
        else:
            data = [dict(entry) for entry in self.coordinator._hourly_log]
            for entry in data:
                for field in ("unit_breakdown", "unit_expected_breakdown"):
                    if field in entry:
                        entry[field] = dict(entry[field])

        def _hours():
            """Every hour once, in time order, one archived month in memory."""
            if archive is None:
                return iter(data)
            epoch = datetime.min.replace(tzinfo=timezone.utc)
            live = [(log_entry_instant(entry) or epoch, entry) for entry in data]
            in_live = {instant for instant, _entry in live}
            archived = (hour for hour in archive.iter_sync() if hour[0] not in in_live)
            return (entry for _i, entry in heapq.merge(live, archived, key=lambda hour: hour[0]))

        def _write_csv():
            directory = os.path.dirname(file_path)
            if directory and not os.path.exists(directory):
                os.makedirs(directory, exist_ok=True)

            if export_type == "daily":
                if not data:
                    return
                # Get superset of all keys to handle mixed legacy/new entries safely
                all_keys = set()
                has_vectors = False
                for day_data in data.values():
                    all_keys.update(day_data.keys())
                    if "hourly_vectors" in day_data and day_data["hourly_vectors"]:
                        has_vectors = True

                # Filter out complex fields (arrays/dicts) like hourly_vectors for CSV
                valid_fieldnames = ["date"]
                for key in sorted(list(all_keys)):
                    # Check if this key corresponds to a complex type in any of the entries
                    is_complex = False
                    for day_data in data.values():
                        val = day_data.get(key)
                        if val is not None:
                            if isinstance(val, (list, dict)):
                                is_complex = True
                            break # Optimization: check the first non-null occurrence to decide type

                    if not is_complex:
                        valid_fieldnames.append(key)
                    else:
                        _LOGGER.debug(f"Excluding complex field '{key}' from CSV export.")

                # Flatten Vectors if available
                vector_fields = []
                if has_vectors:
                    for h in range(24):
                        vector_fields.append(f"vec_temp_{h:02d}")
                        vector_fields.append(f"vec_wind_{h:02d}")
                        vector_fields.append(f"vec_wind_bearing_{h:02d}")
                        vector_fields.append(f"vec_actual_{h:02d}")
                    valid_fieldnames.extend(vector_fields)

                with open(file_path, mode='w', newline='', encoding='utf-8') as f:
                    writer = csv.DictWriter(f, fieldnames=valid_fieldnames)
                    writer.writeheader()
                    for date_str, stats in sorted(data.items()):
                        # Construct row with only valid fields
                        row = {"date": date_str}
                        for k in valid_fieldnames:
                            if k == "date" or k in vector_fields:
                                continue
                            val = stats.get(k)
                            # Double check safety
                            if not isinstance(val, (list, dict)):
                                row[k] = val

                        # Populate flattened vectors
                        vectors = stats.get("hourly_vectors")
                        if vectors and isinstance(vectors, dict):
                            v_temp = vectors.get("temp", [])
                            v_wind = vectors.get("wind", [])
                            v_bearing = vectors.get("wind_bearing", [])
                            # Handle both legacy 'load' and new 'actual_kwh'
                            v_actual = vectors.get("actual_kwh", vectors.get("load", []))

                            for h in range(24):
                                if h < len(v_temp): row[f"vec_temp_{h:02d}"] = v_temp[h]
                                if h < len(v_wind): row[f"vec_wind_{h:02d}"] = v_wind[h]
                                if h < len(v_bearing): row[f"vec_wind_bearing_{h:02d}"] = v_bearing[h]
                                if h < len(v_actual): row[f"vec_actual_{h:02d}"] = v_actual[h]

                        writer.writerow(row)

            elif export_type == "hourly":
                # Use keys from first item
                # Need to handle nested dicts (unit_breakdown) if we want them in CSV
                # For simple export, we might skip nested or JSON dump them.
                # Let's flatten unit breakdown similar to append_hourly_log_csv

                # Determine columns dynamically
                # Base columns
                # From every entry, not the first: optional fields (wind
                # bearing, dni, ...) and fields added by an update are missing
                # from some hours, and the oldest hour must not decide.
                nested: set[str] = set()
                fields: dict[str, None] = {}
                for entry in _hours():
                    fields.update(dict.fromkeys(entry))
                    nested.update(k for k, v in entry.items() if isinstance(v, dict))
                if not fields:
                    return
                fieldnames = [k for k in fields if k not in nested]

                # Add unit columns
                for i, eid in enumerate(units):
                    fieldnames.append(f"unit_{i}_actual")
                    fieldnames.append(f"unit_{i}_expected")

                with open(file_path, mode='w', newline='', encoding='utf-8') as f:
                    writer = csv.DictWriter(f, fieldnames=fieldnames)
                    writer.writeheader()
                    for entry in _hours():
                        row = {k: v for k, v in entry.items() if k in fieldnames}
                        # Populate unit data
                        ub = entry.get("unit_breakdown", {})
                        ueb = entry.get("unit_expected_breakdown", {})
                        for i, eid in enumerate(units):
                            row[f"unit_{i}_actual"] = ub.get(eid, 0.0)
                            row[f"unit_{i}_expected"] = ueb.get(eid, 0.0)
                        writer.writerow(row)

        try:
            await self.coordinator.hass.async_add_executor_job(_write_csv)
            _LOGGER.info("CSV Export completed.")
        except Exception as e:  # noqa: BLE001 — service handler; re-raises after logging so HA surfaces the error
             _LOGGER.error(f"CSV Export failed: {e}")
             raise e

    async def _async_merge_with_archive(
        self, entries: list[dict], is_weather_only: bool
    ) -> tuple[int, list[dict]]:
        """:meth:`_merge_imported` when some of the hours are archived.

        Locked: no month moves between looking an hour up and adding it.
        """
        archive = self.coordinator._archive
        imported = {instant: e for e in entries if (instant := log_entry_instant(e))}
        updated = 0
        rebuild: set[str] = set()
        archived: set[datetime] = set()
        try:
            async with archive.lock:
                if is_weather_only:
                    updated = await archive.async_update_hours({
                        instant: {k: e[k] for k in _IMPORTED_WEATHER if k in e}
                        for e in entries if (instant := log_entry_instant(e))
                    })
                    days = {e["timestamp"][:10] for e in entries} & {
                        e["timestamp"][:10] for e in self.coordinator._hourly_log
                    }
                else:
                    archived, per_day = await archive.async_compare(imported)
                    # Archived by an import that was cut off before the
                    # summaries were saved.
                    rebuild = {
                        day for day, hours in per_day.items()
                        if day in {e["timestamp"][:10] for e in entries}
                        and self._summary_lacks_hours(day, hours)
                    }
                    days = rebuild | {
                        e["timestamp"][:10] for instant, e in imported.items()
                        if instant not in archived
                    }
                merged = self._merge_imported(
                    entries, is_weather_only, archived, await archive.async_days(days), rebuild
                )
        except ArchiveError as err:
            raise HomeAssistantError(
                f"The archived hours could not be updated: {err}. "
                "The hours in the log are unchanged; import the file again."
            ) from err
        finally:
            self.coordinator._archive_state_changed()
        return updated + merged[0], merged[1]

    def _summary_lacks_hours(self, day: str, hours: int) -> bool:
        """Was a day summarised from fewer than ``hours`` hours, or never?"""
        summary = self.coordinator._daily_history.get(day)
        return summary is None or 0 < summary_hours(day, summary) < hours

    def _merge_imported(
        self,
        entries: list[dict],
        is_weather_only: bool,
        archived: set[datetime] | None = None,
        archived_days: dict[str, dict[datetime, dict]] | None = None,
        rebuild: set[str] | None = None,
    ) -> tuple[int, list[dict]]:
        """Put imported hours into the log and the daily history.

        Synchronous: the event loop goes on changing the log otherwise.
        ``archived`` are the imported hours the archive has already, and
        ``archived_days`` what it holds of the days in question: a day that
        is partly archived is rebuilt from all of its hours.  ``rebuild`` are
        days to summarise again even without a new hour.  Returns the
        number of hours updated and the hours added.
        """
        updated_count = 0
        if is_weather_only:
            # Weather-only mode: Update existing entries with weather data
            #
            # Timestamp comparison must be timezone-aware: live log
            # entries are written in HA-local time with offset (Oslo
            # ≈ "+02:00" in CEST), while imports may carry UTC,
            # local-with-offset, or naive timestamps depending on
            # the source (ERA5 archive defaults to UTC).  String
            # equality on the raw ISO form would fail across these
            # representations even when they point to the same
            # physical moment, and would mis-handle DST boundaries.
            # JOIN key is normalised to UTC ISO; date key (used for
            # orphan-day classification and daily_history lookup)
            # stays in local time because that is how users — and
            # _daily_history — refer to calendar days.
            def _utc_key(ts_str):
                dt = dt_util.parse_datetime(ts_str)
                if dt is None:
                    return None
                if dt.tzinfo is None:
                    dt = dt_util.as_local(dt)
                return dt_util.as_utc(dt).isoformat()

            def _local_date(ts_str):
                dt = dt_util.parse_datetime(ts_str)
                if dt is None:
                    return None
                if dt.tzinfo is None:
                    dt = dt_util.as_local(dt)
                return dt_util.as_local(dt).date().isoformat()

            timestamp_to_entry = {}
            for e in entries:
                k = _utc_key(e['timestamp'])
                if k is not None:
                    timestamp_to_entry[k] = e

            # Identify all days currently present in hourly_log to avoid conflict with backfill
            existing_log_days = set()
            for e in self.coordinator._hourly_log:
                d = _local_date(e['timestamp'])
                if d is not None:
                    existing_log_days.add(d)

            for log_entry in self.coordinator._hourly_log:
                k = _utc_key(log_entry['timestamp'])
                if k is None or k not in timestamp_to_entry:
                    continue
                weather_data = timestamp_to_entry[k]
                # Field-conditional merge: only mapped fields
                # land on the existing entry, so a pure DNI/DHI
                # enrichment pass leaves temp / wind / cloud
                # values from live observations untouched.
                for field in _IMPORTED_WEATHER:
                    if field in weather_data:
                        log_entry[field] = weather_data[field]
                updated_count += 1

            # ROTATED DATA HANDLING: Update daily_history for days NOT in hourly_log
            # Group orphan entries by date
            rotated_updates_count = 0
            orphan_updates_by_date = {}

            for entry in entries:
                date_str = _local_date(entry['timestamp'])
                if date_str is None:
                    continue
                # Only process if this day is completely missing from hourly_log
                # (If it's present, _backfill will handle/overwrite it, so we skip)
                if date_str not in existing_log_days:
                    orphan_updates_by_date.setdefault(date_str, []).append(entry)

            # Apply updates to daily_history
            for date_str, daily_entries in orphan_updates_by_date.items():
                # GUARD: Ensure we have enough hourly data to form valid vectors
                if len(daily_entries) < 20:
                    _LOGGER.warning(
                        f"Weather-only import for {date_str}: Incomplete data ({len(daily_entries)}/24 hours). Skipping vector update to prevent skew."
                    )
                    continue

                if date_str in self.coordinator._daily_history:
                    history_entry = self.coordinator._daily_history[date_str]
                    vectors = history_entry.get("hourly_vectors")

                    # Initialize vectors if missing (Legacy data support)
                    if not vectors or not isinstance(vectors, dict):
                        vectors = {
                            "temp": [None] * 24,
                            "wind": [None] * 24,
                            "tdd": [None] * 24,
                            "actual_kwh": [None] * 24,
                        }
                        if self.coordinator.solar_enabled:
                            vectors["solar_rad"] = [None] * 24
                        history_entry["hourly_vectors"] = vectors

                    updated_day = False
                    tdd_patched_hours: set[int] = set()

                    # Rows of one local hour are folded into its
                    # slot as aggregate_logs folds log entries: the
                    # mean of temp / wind / sun, the sum of tdd.  On
                    # the DST fall-back day slot 2 has two rows.
                    rows_by_hour: dict[int, list[dict]] = {}
                    for entry in daily_entries:
                        hour = entry["hour"]
                        if 0 <= hour <= 23:
                            rows_by_hour.setdefault(hour, []).append(entry)

                    def _mean(rows, field):
                        vals = [r[field] for r in rows if field in r]
                        return sum(vals) / len(vals) if vals else None

                    for hour, rows in rows_by_hour.items():
                        # Field-conditional vector update —
                        # entries from a partial-field
                        # enrichment pass may not carry every
                        # weather field.
                        temp_mean = _mean(rows, "temp")
                        if temp_mean is not None:
                            vectors["temp"][hour] = temp_mean
                        wind_mean = _mean(rows, "effective_wind")
                        if wind_mean is not None:
                            vectors["wind"][hour] = wind_mean
                        tdd_rows = [r["tdd"] for r in rows if "tdd" in r]
                        if tdd_rows:
                            vectors["tdd"][hour] = sum(tdd_rows)
                            tdd_patched_hours.add(hour)
                        solar_mean = _mean(rows, "solar_factor")
                        if (self.coordinator.solar_enabled
                                and "solar_rad" in vectors
                                and solar_mean is not None):
                            vectors["solar_rad"][hour] = solar_mean
                        if len(rows) > 1 or isinstance(vectors.get("hours"), list):
                            slot_hours = vectors.get("hours")
                            if not isinstance(slot_hours, list) or len(slot_hours) != 24:
                                slot_hours = [
                                    1 if v is not None else None
                                    for v in vectors["temp"]
                                ]
                                vectors["hours"] = slot_hours
                            slot_hours[hour] = len(rows)
                        updated_day = True

                    if updated_day:
                        # Re-calculate daily aggregates from updated vectors
                        # We use the vectors as source of truth now
                        # Means per clock hour, so a two-hour slot
                        # counts twice.
                        slot_hours = vector_slot_hours(vectors)

                        def _hour_mean(values):
                            pairs = [
                                (v, slot_hours[i])
                                for i, v in enumerate(values[:24])
                                if v is not None
                            ]
                            if not pairs:
                                return None
                            return sum(v * n for v, n in pairs) / sum(n for _, n in pairs)

                        valid_tdds = [v for v in vectors["tdd"] if v is not None]
                        mean_temp = _hour_mean(vectors["temp"])
                        mean_wind = _hour_mean(vectors["wind"])
                        mean_solar = _hour_mean(vectors.get("solar_rad", []))

                        if mean_temp is not None:
                            history_entry["temp"] = round(mean_temp, 1)
                        if mean_wind is not None:
                            history_entry["wind"] = round(mean_wind, 1)
                        if valid_tdds:
                            history_entry["tdd"] = round(sum(valid_tdds), 1)
                        if tdd_patched_hours:
                            # The patched hours carry the current BP,
                            # the rest the one they were stored at.
                            # The sum keeps a single BP only when
                            # those agree or every logged slot was
                            # patched.
                            bp_now = self.coordinator.balance_point
                            stored_bp = finite_float(history_entry.get("balance_point"))
                            logged_hours = {
                                h for h, v in enumerate(vectors["tdd"]) if v is not None
                            }
                            if logged_hours <= tdd_patched_hours or (
                                stored_bp is not None and abs(stored_bp - bp_now) < 1e-6
                            ):
                                history_entry["balance_point"] = bp_now
                            else:
                                history_entry["balance_point"] = None
                        if mean_solar is not None:
                            history_entry["solar_factor"] = round(mean_solar, 3)

                        rotated_updates_count += 1

            unique_entries = []  # No new entries in weather-only mode
            _LOGGER.info(f"Weather-Only: Updated {updated_count} hourly logs. Patched {rotated_updates_count} daily history entries (rotated data).")
        else:
            # Full mode: add the hours the log does not have.  Joined
            # on instants: the same hour can be written with another
            # UTC offset, for example after a move to another time zone.
            logged = {log_entry_instant(log) for log in self.coordinator._hourly_log}
            if archived is not None:
                logged |= archived
            unique_entries = [e for e in entries if log_entry_instant(e) not in logged]
            if archived is not None:
                # The archive holds an hour once; so must the log.
                unique_entries = list({log_entry_instant(e): e for e in unique_entries}.values())

            self.coordinator._hourly_log.extend(unique_entries)
            # By instant, not by string: on the DST fall-back day
            # "02:00+01:00" sorts before "02:00+02:00" as text.
            _epoch = datetime.min.replace(tzinfo=timezone.utc)
            self.coordinator._hourly_log.sort(
                key=lambda x: (log_entry_instant(x) or _epoch, x["timestamp"])
            )

        # Determine which days need daily history updates
        if is_weather_only:
            # For weather-only, rebuild daily history for all affected days
            days_to_update = set(e["timestamp"][:10] for e in entries)
        else:
            # For full mode, only rebuild for days with new entries
            days_to_update = set(e["timestamp"][:10] for e in unique_entries) | (rebuild or set())

        if days_to_update:
            _LOGGER.info(f"Updating daily history for {len(days_to_update)} days.")
            by_day: dict[str, list[dict]] = {}
            for e in self.coordinator._hourly_log:
                by_day.setdefault(e["timestamp"][:10], []).append(e)
            for day_str in sorted(days_to_update):
                day_entries = by_day.get(day_str, [])
                if rest := (archived_days or {}).get(day_str):
                    day_entries = combine_hours(rest, day_entries)
                # Not from fewer hours than the summary has: a file can begin
                # in the middle of a day whose hours have left the log.
                covered = summary_hours(day_str, self.coordinator._daily_history.get(day_str))
                if len(day_entries) < covered:
                    _LOGGER.info(
                        "Daily history: %s keeps its summary of %d hours; the file and the "
                        "log have %d.", day_str, covered, len(day_entries),
                    )
                elif day_entries:
                    day = self.coordinator._daily_history.get(day_str)
                    day = dict(day) if isinstance(day, dict) else {}
                    update_day_summary(day, self.coordinator._aggregate_daily_logs(day_entries))
                    # Spread from the metered total, which may be another one
                    # now.  A retrain makes it again.
                    day.pop("track_b_cop_distribution", None)
                    self.coordinator._daily_history[day_str] = day

            # Backfill to ensure consistency and enrich any other potential partial days
            self.coordinator._backfill_daily_from_hourly()
        return updated_count, unique_entries

    async def import_csv_data(self, file_path: str, mapping: dict, update_model: bool = True):
        """Import historical data from CSV."""
        file_path = self._validate_external_path(file_path)
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"CSV file not found: {file_path}")

        _LOGGER.info(f"Starting CSV import from {file_path}. Update model: {update_model}")
        # The hours live logging has yet to add: the current one and, until the
        # first update after it began, the one the last update was in.  Hours
        # between the two had no updates and are never logged live.
        current_hour = hour_start_utc(dt_util.now())
        pending_hour = self.coordinator._last_hour_start
        archive = (
            self.coordinator._archive
            if self.coordinator.hourly_archive_enabled is True else None
        )

        def _process_csv():
            """Process the CSV file in a background thread."""
            import csv

            col_ts = mapping.get("timestamp")
            col_temp = mapping.get("temperature")
            col_energy = mapping.get("energy")
            col_wind_speed = mapping.get("wind_speed")
            col_wind_gust = mapping.get("wind_gust")
            col_is_aux = mapping.get("is_auxiliary")
            col_cloud = mapping.get("cloud_coverage")
            col_dni = mapping.get("direct_normal_irradiance")
            col_dhi = mapping.get("diffuse_radiation")

            # Weather-only mode if energy column is missing.
            # In weather-only mode, only timestamp is strictly required —
            # other fields are merged onto matching log entries only when
            # mapped, so a pure DNI/DHI enrichment pass does not clobber
            # existing temp/wind/cloud values from live observations.
            # Full mode (with energy) still requires timestamp + temperature
            # because the entry needs to be constructed from scratch.
            weather_only_mode = col_energy is None
            if weather_only_mode:
                if not col_ts:
                    _LOGGER.error("CSV import (weather-only) requires 'timestamp' mapping")
                    return None, 0
                _LOGGER.info("CSV import in weather-only mode (no energy column). Will enrich existing data with mapped fields only.")
            else:
                if not all([col_ts, col_temp]):
                    _LOGGER.error("CSV import (full mode) requires 'timestamp' and 'temperature' mapping")
                    return None, 0

            all_rows = []
            # 'utf-8-sig' transparently strips a leading byte-order mark.
            # Open-meteo's web-UI CSV exports include a UTF-8 BOM, which
            # makes csv.DictReader read the first column header as
            # '﻿time' under plain 'utf-8' and KeyError on lookups.
            with open(file_path, mode='r', encoding='utf-8-sig') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    all_rows.append(row)

            try:
                all_rows.sort(key=lambda r: dt_util.parse_datetime(r[col_ts]))
            except (KeyError, TypeError, ValueError) as e:
                _LOGGER.error(f"Failed to sort CSV data by timestamp using column '{col_ts}'. Check mapping and data format. Error: {e}")
                return None, 0

            new_log_entries = []
            learning_count = 0
            unfinished_count = 0

            for row in all_rows:
                try:
                    ts = dt_util.parse_datetime(row[col_ts])
                    if not ts:
                        continue

                    # Local time like the live log, whose days and hours are
                    # read off the timestamp (a naive one is taken as local).
                    ts = dt_util.as_local(ts)

                    # Live logging adds this hour when it ends; a row for it
                    # here would count the hour twice.
                    row_hour = hour_start_utc(ts)
                    if row_hour >= current_hour or row_hour == pending_hour:
                        unfinished_count += 1
                        continue

                    # In weather-only mode each field is optional and only
                    # gets included when the source column was mapped AND
                    # the row has a value.  Tracking presence here so the
                    # downstream merge can be field-conditional and a pure
                    # DNI/DHI enrichment pass does not clobber temp/wind/
                    # cloud values from live observations.
                    temp = None
                    if col_temp and row.get(col_temp):
                        try:
                            temp = float(row[col_temp])
                        except (ValueError, TypeError):
                            pass

                    kwh = None
                    if col_energy and row.get(col_energy):
                        kwh = float(row[col_energy])

                    wind_speed_present = col_wind_speed and row.get(col_wind_speed)
                    wind_speed = float(row[col_wind_speed]) if wind_speed_present else 0.0
                    wind_gust = float(row[col_wind_gust]) if col_wind_gust and row.get(col_wind_gust) else None
                    is_aux = str(row.get(col_is_aux, '0')).lower() in ['1', 'true', 'yes', 'on'] if col_is_aux else False

                    effective_wind = self.coordinator._calculate_effective_wind(wind_speed, wind_gust)
                    wind_bucket = self.coordinator._get_wind_bucket(effective_wind)

                    # Solar Factor Calculation — only computed if cloud_coverage
                    # was supplied.  In weather-only mode, an enrichment pass
                    # without cloud_coverage must not synthesise a default-50%
                    # solar_factor that overwrites the live observation.
                    solar_factor = None
                    solar_impact_kwh = 0.0
                    cloud_coverage = None
                    if col_cloud and row.get(col_cloud):
                        try:
                            cloud_coverage = float(row[col_cloud])
                        except (ValueError, TypeError):
                            pass

                    if self.coordinator.solar_enabled and cloud_coverage is not None:
                        elev, azim = self.coordinator.solar.get_approx_sun_pos(ts)
                        solar_factor = self.coordinator.solar.calculate_solar_factor(elev, azim, cloud_coverage)

                    # Optional irradiance fields (#933 research enrichment).
                    # Stored raw alongside the existing cloud_factor-derived
                    # solar_factor so research scripts can compare both
                    # signals on the same timestamps without recomputing.
                    dni = None
                    dhi = None
                    if col_dni and row.get(col_dni):
                        try:
                            dni = float(row[col_dni])
                        except (ValueError, TypeError):
                            pass
                    if col_dhi and row.get(col_dhi):
                        try:
                            dhi = float(row[col_dhi])
                        except (ValueError, TypeError):
                            pass

                    if weather_only_mode:
                        # Build entry with only mapped fields so the merge
                        # below can clobber-only-what-was-supplied.  An
                        # enrichment pass with just timestamp + dni + dhi
                        # leaves temp / wind / solar_factor untouched on
                        # existing log entries.
                        entry = {"timestamp": ts.isoformat(), "hour": ts.hour}
                        if temp is not None:
                            entry["temp"] = temp
                            entry["tdd"] = round(abs(self.coordinator.balance_point - temp) / 24.0, 3)
                            entry["bp_at_log_time"] = self.coordinator.balance_point
                        if wind_speed_present:
                            entry["effective_wind"] = effective_wind
                            entry["wind_bucket"] = wind_bucket
                        if solar_factor is not None:
                            entry["solar_factor"] = round(solar_factor, 3)
                        if dni is not None:
                            entry["dni"] = round(dni, 2)
                        if dhi is not None:
                            entry["dhi"] = round(dhi, 2)
                        new_log_entries.append(entry)
                    else:
                        # Full mode: Create complete entry with energy data.
                        # temp is required (validated above).  If
                        # cloud_coverage was not supplied, fall back to 50 %
                        # so solar_factor is still computed — preserves the
                        # pre-enrichment-aware import semantic for cold-start
                        # imports that omit cloud data.
                        if kwh is None or temp is None:
                            continue

                        full_solar_factor = solar_factor if solar_factor is not None else (
                            self.coordinator.solar.calculate_solar_factor(
                                *self.coordinator.solar.get_approx_sun_pos(ts), 50.0,
                            ) if self.coordinator.solar_enabled else 0.0
                        )

                        entry = {
                            "timestamp": ts.isoformat(),
                            "hour": ts.hour,
                            "temp": temp,
                            "tdd": round(abs(self.coordinator.balance_point - temp) / 24.0, 3),
                            "bp_at_log_time": self.coordinator.balance_point,
                            "effective_wind": effective_wind,
                            "wind_bucket": wind_bucket,
                            "actual_kwh": kwh,
                            "expected_kwh": 0.0,
                            "auxiliary_active": is_aux,
                            "solar_factor": round(full_solar_factor, 3),
                            "solar_impact_kwh": round(solar_impact_kwh, 3),
                        }
                        if dni is not None:
                            entry["dni"] = round(dni, 2)
                        if dhi is not None:
                            entry["dhi"] = round(dhi, 2)
                        new_log_entries.append(entry)

                except (ValueError, KeyError) as e:
                    _LOGGER.warning(f"Skipping row in CSV due to processing error: {e}. Row: {row}")
                    continue

            if unfinished_count:
                _LOGGER.warning(
                    "CSV import: skipped %d row(s) for hours that have not ended; "
                    "the integration logs them itself", unfinished_count,
                )

            # Inertia temperature on the axis every other path uses ("One
            # inertia axis"): the whole kernel over the hourly history, cut
            # at a gap > tau.  The logged hours count as history, so an
            # import that ends where live logging starts is warmed up by
            # it and vice versa.  Both learning passes below key on it.
            if not weather_only_mode and new_log_entries:
                existing = list(self.coordinator._hourly_log or [])
                if archive is not None:
                    # After the copy above: a month that is archived just now
                    # is then in both, which does no harm, never in neither.
                    # The longest kernel is a week.
                    start, end = (log_entry_instant(new_log_entries[i]) for i in (0, -1))
                    existing = [
                        {"timestamp": e["timestamp"], "temp": e.get("temp")}
                        for _i, e in archive.iter_sync(start - timedelta(days=8), end)
                    ] + existing
                    # Before anything is learned.  A bare imported hour would
                    # win over the archived one when its file is put back.
                    months = {entry_month(e) for e in new_log_entries}
                    if bad := sorted(n for n in archive.unreadable if n[:7] in months):
                        raise HomeAssistantError(
                            "Nothing is imported, because the file has hours in months "
                            f"with an archive file that cannot be read: {', '.join(bad)}. "
                            "Put the archive file back from a backup, or delete it."
                        )
                inertia = inertia_temperatures(
                    existing + new_log_entries,
                    self.coordinator.inertia_weights,
                    self.coordinator.inertia_tau,
                )[len(existing):]
                for entry, value in zip(new_log_entries, inertia):
                    if value is not None:
                        entry["inertia_temp"] = round(value, 2)
                        entry["temp_key"] = str(int(round(value)))

            # The file's readings for a period the user has marked as wrong
            # are the same wrong readings: imported, but not learned.
            stamp_hours(self.coordinator, new_log_entries)
            learnable = [e for e in new_log_entries if not house_marked_invalid(e)]

            # Track A: per-hour learning (only when daily_learning_mode is off)
            if update_model and not weather_only_mode and not self.coordinator.daily_learning_mode:
                for entry in learnable:
                    temp_key = entry.get("temp_key", str(int(round(entry["temp"]))))
                    status = self.coordinator.learning.learn_from_historical_import(
                        temp_key=temp_key,
                        wind_bucket=entry["wind_bucket"],
                        actual_kwh=entry["actual_kwh"],
                        is_aux_active=entry["auxiliary_active"],
                        correlation_data=self.coordinator._correlation_data,
                        aux_coefficients=self.coordinator._aux_coefficients,
                        learning_rate=self.coordinator.learning_rate,
                        get_predicted_kwh_fn=self.coordinator._get_predicted_kwh,
                        actual_temp=entry["temp"],
                    )
                    if "skipped" not in status:
                        learning_count += 1

            # Daily learning: batch per day using strategy dispatch (#776).
            # CSV imports don't have Track C distribution, so all sensors are
            # effectively DirectMeter (actual kWh from the CSV).
            if update_model and self.coordinator.daily_learning_mode and new_log_entries:
                daily_batches: dict[str, list] = {}
                invalid_days = {
                    e["timestamp"][:10] for e in new_log_entries if house_marked_invalid(e)
                }
                for entry in learnable:
                    date_str = entry["timestamp"][:10]
                    if date_str in invalid_days:
                        continue
                    daily_batches.setdefault(date_str, []).append(entry)

                for date_str, day_entries in sorted(daily_batches.items()):
                    if len(day_entries) < 22:
                        _LOGGER.debug(f"CSV import: Skipping {date_str} — only {len(day_entries)}/24 hours")
                        continue

                    total_kwh = sum(e["actual_kwh"] for e in day_entries)
                    daily_tdd = sum(e["tdd"] for e in day_entries)

                    if daily_tdd < 0.5 or total_kwh <= 0:
                        continue

                    observed_u = total_kwh / daily_tdd
                    if self.coordinator._learned_u_coefficient is None:
                        self.coordinator._learned_u_coefficient = observed_u
                    else:
                        self.coordinator._learned_u_coefficient += DEFAULT_DAILY_LEARNING_RATE * (
                            observed_u - self.coordinator._learned_u_coefficient
                        )

                    # Strategy-based per-hour learning (no Track C dist for CSV).
                    self.coordinator._apply_strategies_to_global_model(
                        day_entries, track_c_distribution=None,
                    )
                    learning_count += 1

                _LOGGER.info(f"CSV import: Learned from {learning_count} days (strategy dispatch).")

            return new_log_entries, learning_count

        try:
            entries, learned_count = await self.coordinator.hass.async_add_executor_job(_process_csv)

            if entries is None:
                return

            if entries:
                # Check if we're in weather-only mode by looking at first entry
                is_weather_only = "actual_kwh" not in entries[0]

                if archive is None:
                    updated_count, unique_entries = self._merge_imported(entries, is_weather_only)
                else:
                    updated_count, unique_entries = await self._async_merge_with_archive(
                        entries, is_weather_only
                    )

                # Trim hourly log AFTER daily history rebuild so that imported
                # days beyond the retention window are still aggregated into
                # daily_history before being dropped (#820) or archived.
                if archive is not None or not is_weather_only:
                    await self.coordinator.async_trim_hourly_log()

                await self.async_save_data(force=True)

                if is_weather_only:
                    summary = f"Weather-only import completed. Updated {updated_count} hourly entries with weather data."
                else:
                    summary = f"Imported {len(unique_entries)} new hourly entries."
                    if update_model:
                        summary += f" Model update will be based on {learned_count} valid entries in the next step."
                _LOGGER.info(summary)
            else:
                _LOGGER.info("No new entries to import from CSV.")

        except Exception as e:  # noqa: BLE001 — service handler; re-raises after logging so HA surfaces the error
            _LOGGER.error(f"CSV Import failed: {e}", exc_info=True)
            raise e
