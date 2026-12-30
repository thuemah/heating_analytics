"""Home Assistant repair issues for Heating Analytics.

The 4D solar model has lost its irradiance input (#1070, below), a configured
energy sensor has gone away (#1101, see ``async_check_lost_sensors``), a unit
set to Off keeps using electricity (see ``async_check_off_units``), a mark for
wrong readings may have been forgotten (#1166, see ``async_check_open_marks``),
and the hourly archive cannot be written or read (#1167, see
``async_check_archive``).

**Irradiance outage.**  The 4D solar model is routed live while its
irradiance input has gone away.

Why this one earns a repair issue when other misconfigurations do not:
the failure is **silent and self-inflicted by the weather provider**, not
by the user.  An install can be correctly configured for 4D on Monday and
be running the worse model on Tuesday because the provider stopped
publishing ``direct_normal_irradiance`` / ``diffuse_radiation``.  The
input then falls through to the Kasten branch, where 4D is actively worse
than 3D (see .claude/rules/solar-model.md > 4D shadow learner), and nothing
surfaces it unless the user happens to run ``diagnose_solar`` and read
``dni_dhi_source.verdict``.

**Demotion only.**  3D works everywhere, so switching back has no cliff.
The promotion direction is deliberately absent: an untrained 4D regime
returns the zero-vector, so wrongly routing *to* 4D silently removes
solar from predictions entirely.  That asymmetry is why routing stays a
human decision made in the reconfigure flow, where #1062 surfaces
readiness.

**The repair asks; it does not act.**  Consistent with the #1020
precedent of surfacing suggestions rather than auto-applying them, and
with #1062's decision to warn rather than refuse.

**It must auto-resolve.**  When the provider recovers, the issue is
deleted.  Without that it becomes an absorbing state with no exit —
exactly the problem ``ready_to_enable`` carries in #1062's summary
verdict, and not one to repeat here.  Hysteresis lives in the verdict
(see ``diagnostics._compute_dni_dhi_outage``): the raise and clear bars
differ, so an intermittent provider cannot flap the issue on alternating
days.
"""
from __future__ import annotations

from datetime import timedelta
import logging
import os
import time
from typing import Any

import voluptuous as vol
from homeassistant.components.repairs import RepairsFlow
from homeassistant.core import HomeAssistant
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers import issue_registry as ir
from homeassistant.helpers import selector
from homeassistant.util import dt as dt_util

from .const import (
    CONF_EXPERIMENTAL_4D_PRIMARY,
    DOMAIN,
    MODE_COOLING,
    MODE_DHW,
    MODE_HEATING,
    MODE_OFF,
    REPAIR_ARCHIVE_WRITE_SECONDS,
    REPAIR_ISSUE_ARCHIVE_UNREADABLE,
    REPAIR_ISSUE_ARCHIVE_WRITE,
    REPAIR_ISSUE_DNI_DHI_OUTAGE,
    REPAIR_ISSUE_OFF_UNIT,
    REPAIR_ISSUE_OPEN_MARK,
    REPAIR_ISSUE_SENSOR_LOST,
    REPAIR_OFF_UNIT_DAY_KWH,
    REPAIR_OFF_UNIT_DAYS,
    REPAIR_OFF_UNIT_HOUR_KWH,
    REPAIR_OFF_UNIT_MIN_HOURS,
    REPAIR_OPEN_MARK_DAYS,
    REPAIR_SENSOR_MISSING_HOURS,
    REPAIR_SENSOR_UNAVAILABLE_HOURS,
)
from .helpers import hour_start_utc, log_entry_instant, timestamp_instant

_LOGGER = logging.getLogger(__name__)


def _issue_id(entry_id: str) -> str:
    """Per-entry issue ID.

    Scoped to the config entry so a multi-instance install raises (and
    fixes) one issue per instance rather than one shared issue whose fix
    flow would not know which entry to demote.
    """
    return f"{REPAIR_ISSUE_DNI_DHI_OUTAGE}_{entry_id}"


def async_check_dni_dhi_outage(hass: HomeAssistant, coordinator) -> None:
    """Create or delete the outage repair to match the current verdict.

    Called at the hour boundary.  Idempotent in both directions — HA's
    issue registry tolerates re-registering an existing issue and
    deleting a non-existent one — which matters because this verdict is
    recomputed from scratch every hour and re-asserted each time.

    The issue is deliberately NOT ``is_persistent``: it is a statement
    about a trailing window of recent hours, so it should be re-derived
    from evidence after a restart rather than restored from disk.  The
    cost is that a restart clears the card until the next hour boundary
    re-raises it; the benefit is that a stale warning cannot outlive the
    condition it describes.

    Never raises: a repair-registry failure must not take down hourly
    processing, which owns learning and persistence.
    """
    try:
        result = coordinator.evaluate_dni_dhi_outage()
        verdict = result.get("verdict")
        issue_id = _issue_id(coordinator.entry.entry_id)

        if verdict == "raise":
            ir.async_create_issue(
                hass,
                DOMAIN,
                issue_id,
                is_fixable=True,
                # Warning, not error: predictions still run.  They run on
                # the worse model, which is a degradation, not an outage.
                severity=ir.IssueSeverity.WARNING,
                translation_key="dni_dhi_outage",
                translation_placeholders={
                    "name": getattr(coordinator.entry, "title", None) or DOMAIN,
                    "hours": str(result.get("daylight_hours_examined", 0)),
                    "real_hours": str(result.get("real_source_hours", 0)),
                },
                data={"entry_id": coordinator.entry.entry_id},
            )
        elif verdict in ("clear", "not_applicable"):
            # ``hold`` and ``insufficient_data`` deliberately do nothing:
            # the first is the hysteresis band, where the existing state
            # must persist, and the second means we have no evidence
            # either way.  Only a definitive recovery — or 4D no longer
            # being routed at all — removes the issue.
            ir.async_delete_issue(hass, DOMAIN, issue_id)
    except Exception:  # noqa: BLE001 — never break the hour boundary
        _LOGGER.debug("DNI/DHI outage repair check failed", exc_info=True)


def _sensor_issue_id(kind: str, entry_id: str, entity_id: str) -> str:
    return f"{kind}_{entry_id}_{entity_id}"


def _sensor_label(hass: HomeAssistant, entity_id: str) -> str:
    """``Friendly name (entity_id)``, or just the id when no name is known."""
    state = hass.states.get(entity_id)
    registered = er.async_get(hass).async_get(entity_id)
    name = state.name if state else None
    if not name and registered:
        name = registered.name or registered.original_name
    return f"{name} ({entity_id})" if name else entity_id


def silent_hours(entries: list[dict], entity_id: str, configured_at) -> tuple[int, Any]:
    """Logged hours in a row without a report, and since when (UTC instant).

    Walks back from the newest entry to the unit's last report.  An hour in
    DHW mode is skipped: a DHW unit is never in ``units_reporting``, even
    while its meter works.  An entry without ``units_reporting`` is unknown
    and ends the walk.

    Only hours that started after ``configured_at`` (the config entry's last
    change) are counted.  The log says nothing about which sensors were
    configured, so older hours may predate the sensor.  This also lets a
    sensor that never worked be reported, without storing when it was added.

    "Since" is the end of the last reporting hour, or the oldest counted hour
    when the log holds no report.
    """
    count, since = 0, None
    for entry in reversed(entries):
        reporting = entry.get("units_reporting")
        instant = log_entry_instant(entry)
        if reporting is None or instant is None:
            break
        if entity_id in reporting:
            hour_start = hour_start_utc(dt_util.parse_datetime(entry["timestamp"]))
            return count, hour_start + timedelta(hours=1)
        if (entry.get("unit_modes") or {}).get(entity_id, MODE_HEATING) == MODE_DHW:
            continue
        if instant >= configured_at:
            count, since = count + 1, instant
    return count, since


def _check_lost_sensor(hass: HomeAssistant, coordinator, entity_id: str) -> None:
    entry = coordinator.entry
    issue_id = _sensor_issue_id(REPAIR_ISSUE_SENSOR_LOST, entry.entry_id, entity_id)
    mode = coordinator.get_unit_mode(entity_id)
    has_value = coordinator._get_float_state(entity_id) is not None
    # A DHW unit's reports are not accumulated; a readable meter is its report.
    reported = entity_id in coordinator._hourly_delta_per_unit or (
        mode == MODE_DHW and has_value
    )
    if mode == MODE_OFF or reported:
        ir.async_delete_issue(hass, DOMAIN, issue_id)
        return
    if has_value:
        return

    unknown_entity = (
        hass.states.get(entity_id) is None
        and er.async_get(hass).async_get(entity_id) is None
    )
    hours, since = silent_hours(coordinator._hourly_log, entity_id, entry.modified_at)
    if hours < (
        REPAIR_SENSOR_MISSING_HOURS if unknown_entity else REPAIR_SENSOR_UNAVAILABLE_HOURS
    ):
        return
    ir.async_create_issue(
        hass,
        DOMAIN,
        issue_id,
        is_fixable=True,
        severity=ir.IssueSeverity.WARNING,
        translation_key=(
            "energy_sensor_missing" if unknown_entity else "energy_sensor_unavailable"
        ),
        translation_placeholders={
            "name": entry.title,
            "sensor": _sensor_label(hass, entity_id),
            "since": dt_util.as_local(since).strftime("%Y-%m-%d %H:%M"),
        },
        data={"entry_id": entry.entry_id, "entity_id": entity_id},
    )


def async_check_lost_sensors(hass: HomeAssistant, coordinator) -> None:
    """Raise or clear the repair issue of every configured energy sensor.

    Called at the hour boundary, after the log append and before the hour's
    accumulators are reset.  Everything is derived from the hourly log, so it
    survives a restart.  In-between states leave an issue as it is.

    **Delete only on recovery, mode Off, or a sensor / entry that is gone —
    never on unload.**  Home Assistant keeps the user's "ignore" on the issue
    itself: it survives re-registration and restarts, and is lost on delete.
    """
    if not hass.is_running:
        return
    for entity_id in coordinator.energy_sensors:
        try:
            _check_lost_sensor(hass, coordinator, entity_id)
        except Exception:  # noqa: BLE001 — never break the hour boundary
            _LOGGER.debug("Energy sensor repair check failed for %s", entity_id, exc_info=True)


def _recent_days(entries: list[dict], today) -> dict[str, list[dict]]:
    """The logged hours of each of the last completed local days, oldest first."""
    days = {
        (today - timedelta(days=ago)).isoformat(): []
        for ago in range(REPAIR_OFF_UNIT_DAYS, 0, -1)
    }
    first = min(days)
    for entry in reversed(entries):
        day = entry["timestamp"][:10]
        if day < first:
            break
        if day in days:
            days[day].append(entry)
    return days


def _check_off_unit(
    hass: HomeAssistant, coordinator, entity_id: str, days: dict[str, list[dict]]
) -> None:
    kwh_per_day = []
    for hours in days.values():
        if len(hours) < REPAIR_OFF_UNIT_MIN_HOURS or any(
            (hour.get("unit_modes") or {}).get(entity_id, MODE_HEATING) != MODE_OFF
            for hour in hours
        ):
            return
        kwh_per_day.append(
            [(hour.get("unit_breakdown") or {}).get(entity_id, 0.0) for hour in hours]
        )
    in_use = [
        # Rounded like the logged values, so a sum on the limit counts.
        round(sum(kwh for kwh in day if kwh >= REPAIR_OFF_UNIT_HOUR_KWH), 3)
        >= REPAIR_OFF_UNIT_DAY_KWH
        for day in kwh_per_day
    ]
    entry = coordinator.entry
    issue_id = _sensor_issue_id(REPAIR_ISSUE_OFF_UNIT, entry.entry_id, entity_id)
    if not any(in_use):
        ir.async_delete_issue(hass, DOMAIN, issue_id)
    if not all(in_use):
        return
    ir.async_create_issue(
        hass,
        DOMAIN,
        issue_id,
        is_fixable=True,
        severity=ir.IssueSeverity.WARNING,
        translation_key="off_unit_in_use",
        translation_placeholders={
            "name": entry.title,
            "sensor": _sensor_label(hass, entity_id),
            "kwh": f"{sum(map(sum, kwh_per_day)) / len(kwh_per_day):.1f}",
            # Dates, not "the last days": the notice may be read much later.
            "first_day": min(days),
            "last_day": max(days),
        },
        data={"entry_id": entry.entry_id, "entity_id": entity_id},
    )


def async_check_off_units(hass: HomeAssistant, coordinator) -> None:
    """Raise or clear the notice of every unit that is Off but in use.

    An Off unit is neither learned nor expected, so a mode left on Off by
    mistake shows only as an unexplained deviation.  Called at the hour
    boundary, after the log append, and derived from the hourly log.  A day
    that is not wholly logged in Off is no evidence and leaves the issue as
    it is.  When an issue may be deleted: see ``async_check_lost_sensors``.
    """
    if not hass.is_running:
        return
    days = None
    for entity_id in coordinator.energy_sensors:
        try:
            if coordinator.get_unit_mode(entity_id) != MODE_OFF:
                ir.async_delete_issue(hass, DOMAIN, _sensor_issue_id(
                    REPAIR_ISSUE_OFF_UNIT, coordinator.entry.entry_id, entity_id
                ))
                continue
            if days is None:
                days = _recent_days(coordinator._hourly_log, dt_util.now().date())
            _check_off_unit(hass, coordinator, entity_id, days)
        except Exception:  # noqa: BLE001 — never break the hour boundary
            _LOGGER.debug("Off unit repair check failed for %s", entity_id, exc_info=True)


def _check_open_marks(hass: HomeAssistant, coordinator) -> None:
    entry = coordinator.entry
    prefix = _sensor_issue_id(REPAIR_ISSUE_OPEN_MARK, entry.entry_id, "")
    limit = dt_util.utcnow() - timedelta(days=REPAIR_OPEN_MARK_DAYS)
    due = {
        prefix + mark["entity_id"]: mark
        for mark in coordinator._invalid_periods
        # A mark made before ``marked_at`` was recorded has only its start.
        if mark["end"] is None
        and timestamp_instant(mark["marked_at"] or mark["start"]) <= limit
    }
    for domain, issue_id in list(ir.async_get(hass).issues):
        if domain == DOMAIN and issue_id.startswith(prefix) and issue_id not in due:
            ir.async_delete_issue(hass, DOMAIN, issue_id)
    for issue_id, mark in due.items():
        ir.async_create_issue(
            hass,
            DOMAIN,
            issue_id,
            is_fixable=False,
            severity=ir.IssueSeverity.WARNING,
            translation_key="invalid_mark_open",
            translation_placeholders={
                "name": entry.title,
                "sensor": _sensor_label(hass, mark["entity_id"]),
                "since": mark["start"][:16].replace("T", " "),
            },
        )


def async_check_open_marks(hass: HomeAssistant, coordinator) -> None:
    """Raise or clear the notice of every mark for wrong readings left open.

    Nothing is learned from the unit while its mark has no end, and nothing
    else shows it.  Counted from when the mark was made, not from its start:
    marking the last two months is not forgetting it.  Follows the marks and
    not the configured sensors: an open mark on a sensor since removed still
    pauses the house.  Called at the hour boundary, after setup and when a
    mark changes, so an "ignore" does not pass from one mark to the next.
    Not fixable: only the user knows when the meter was right again, and
    Home Assistant then shows its own Ignore button.
    """
    if not hass.is_running:
        return
    try:
        _check_open_marks(hass, coordinator)
    except Exception:  # noqa: BLE001 — never break the hour boundary
        _LOGGER.debug("Open mark check failed", exc_info=True)


def _check_archive_writing(hass: HomeAssistant, coordinator, placeholders: dict) -> None:
    archive = coordinator._archive
    issue_id = f"{REPAIR_ISSUE_ARCHIVE_WRITE}_{coordinator.entry.entry_id}"
    if archive.write_error is None:
        ir.async_delete_issue(hass, DOMAIN, issue_id)
    elif time.monotonic() - archive.write_failing_since >= REPAIR_ARCHIVE_WRITE_SECONDS:
        ir.async_create_issue(
            hass,
            DOMAIN,
            issue_id,
            is_fixable=False,
            severity=ir.IssueSeverity.WARNING,
            translation_key="archive_write_failed",
            translation_placeholders={**placeholders, "error": archive.write_error},
        )


def archive_files_in_notice(hass: HomeAssistant, coordinator) -> set[str]:
    """The files the notice from before a reload or restart names."""
    try:
        issue = ir.async_get(hass).async_get_issue(
            DOMAIN, f"{REPAIR_ISSUE_ARCHIVE_UNREADABLE}_{coordinator.entry.entry_id}"
        )
        return set(((issue and issue.data) or {}).get("files", "").split())
    except Exception:  # noqa: BLE001 — a notice must not stop the startup
        _LOGGER.debug("Reading the hourly archive's notice failed", exc_info=True)
        return set()


def _check_archive_reading(hass: HomeAssistant, coordinator, placeholders: dict) -> None:
    issue_id = f"{REPAIR_ISSUE_ARCHIVE_UNREADABLE}_{coordinator.entry.entry_id}"
    files = sorted(coordinator._archive.unreadable)
    if not files:
        ir.async_delete_issue(hass, DOMAIN, issue_id)
        return
    ir.async_create_issue(
        hass,
        DOMAIN,
        issue_id,
        is_fixable=False,
        # Keeps the names, and with them an "ignore", across a restart; they
        # are looked at again at startup (``archive_files_in_notice``).
        is_persistent=True,
        severity=ir.IssueSeverity.WARNING,
        translation_key="archive_unreadable",
        translation_placeholders={
            **placeholders, "files": "\n".join(f"- `{name}`" for name in files),
        },
        data={"files": " ".join(files)},
    )


def async_check_archive(hass: HomeAssistant, coordinator) -> None:
    """Raise or clear the notices about the hourly archive's files.

    Called when the archive has been read or written, and after setup.  Not
    fixable: what is needed is done outside Home Assistant's dialogs, and
    only then does the notice get Home Assistant's own Ignore button.  When
    an issue may be deleted: see ``async_check_lost_sensors``.
    """
    if not coordinator.hourly_archive_known:
        return
    for check in (_check_archive_writing, _check_archive_reading):
        try:
            check(hass, coordinator, {
                "name": coordinator.entry.title,
                "folder": f".storage/{os.path.basename(coordinator._archive.directory)}",
            })
        except Exception:  # noqa: BLE001 — never break the hour boundary
            _LOGGER.debug("Hourly archive repair check failed", exc_info=True)


def async_delete_sensor_issues(hass: HomeAssistant, entry_id: str, keep=None) -> None:
    """Delete the entry's sensor issues, except those of the sensors in ``keep``.

    Without ``keep`` the entry is gone, and all its other notices go too.
    With it the entry has just been set up; see ``async_check_archive`` and
    ``async_check_open_marks``.
    """
    kinds = [REPAIR_ISSUE_SENSOR_LOST, REPAIR_ISSUE_OFF_UNIT]
    if keep is None:
        for kind in (REPAIR_ISSUE_ARCHIVE_WRITE, REPAIR_ISSUE_ARCHIVE_UNREADABLE):
            ir.async_delete_issue(hass, DOMAIN, f"{kind}_{entry_id}")
        kinds.append(REPAIR_ISSUE_OPEN_MARK)
        keep = ()
    elif coordinator := hass.data.get(DOMAIN, {}).get(entry_id):
        async_check_archive(hass, coordinator)
        async_check_open_marks(hass, coordinator)
    prefixes = tuple(_sensor_issue_id(kind, entry_id, "") for kind in kinds)
    kept = {prefix + entity_id for prefix in prefixes for entity_id in keep}
    for domain, issue_id in list(ir.async_get(hass).issues):
        if domain == DOMAIN and issue_id.startswith(prefixes) and issue_id not in kept:
            ir.async_delete_issue(hass, DOMAIN, issue_id)


class DniDhiOutageRepairFlow(RepairsFlow):
    """Confirm-only fix flow: switch this entry back to the 3D model.

    Subclasses ``RepairsFlow`` rather than ``ConfirmRepairFlow``: the
    latter only dismisses the issue, and this flow has to write the
    config entry and reload it.  ``self.hass``, ``async_show_form`` and
    ``async_create_entry`` all come from the base class.
    """

    def __init__(self, entry_id: str) -> None:
        super().__init__()
        self._entry_id = entry_id

    async def async_step_init(self, user_input: dict[str, Any] | None = None):
        return await self.async_step_confirm()

    async def async_step_confirm(self, user_input: dict[str, Any] | None = None):
        if user_input is None:
            # ``vol.Schema({})``, not ``None``.  An empty schema renders a
            # confirm dialog with a submit button and no fields, which is
            # what HA core's own ``ConfirmRepairFlow`` passes; ``None``
            # means "no schema" and leaves the frontend with nothing to
            # submit.  Not caught by the suite — ``conftest.py`` stubs the
            # whole repairs module, so the form is never rendered.
            # The step carries the whole explanation, since Home Assistant
            # never shows the ``description`` of a fixable issue.
            issue = ir.async_get(self.hass).async_get_issue(DOMAIN, self.issue_id)
            return self.async_show_form(
                step_id="confirm",
                data_schema=vol.Schema({}),
                description_placeholders=issue.translation_placeholders if issue else None,
            )

        # Abort rather than report success when there is nothing to
        # demote.  Both of these used to fall through to
        # ``async_create_entry``, and HA's RepairsFlowManager deletes the
        # issue on any non-ABORT result — so the user watched the repair
        # disappear while the flag stayed on.  A silent no-op that reads
        # as a successful fix is worse than a visible failure.
        if not self._entry_id:
            # No ``entry_id`` in the issue's stored data.  Should not
            # happen — ``async_check_dni_dhi_outage`` always writes it —
            # but a registry entry written by an older version, or a
            # hand-edited one, would land here.
            _LOGGER.warning(
                "DNI/DHI outage repair confirmed with no entry_id; "
                "cannot switch back to the 3D solar model"
            )
            return self.async_abort(reason="entry_not_found")

        entry = self.hass.config_entries.async_get_entry(self._entry_id)
        if entry is None:
            # Entry removed between the issue firing and the user acting.
            # Nothing to demote, and the issue is stale — drop it, but
            # abort so the result is not reported as a fix.
            ir.async_delete_issue(
                self.hass, DOMAIN, _issue_id(self._entry_id)
            )
            return self.async_abort(reason="entry_not_found")

        new_data = {**entry.data, CONF_EXPERIMENTAL_4D_PRIMARY: False}
        self.hass.config_entries.async_update_entry(entry, data=new_data)
        _LOGGER.info(
            "Repair applied: switched entry %s back to the 3D solar model "
            "after irradiance input became unavailable",
            self._entry_id,
        )
        await self.hass.config_entries.async_reload(self._entry_id)
        # HA's RepairsFlowManager deletes the issue itself on flow
        # completion, so no explicit ``async_delete_issue`` is needed on
        # this path — an earlier revision had one, justified by a
        # "resolved issue stays on screen for up to an hour" concern that
        # does not apply.  The next hour boundary would also clear it via
        # ``not_applicable``; both are belt-and-braces, neither is load-
        # bearing.
        return self.async_create_entry(title="", data={})


class SensorRepairFlow(RepairsFlow):
    """What the fix flows of the per-sensor issues share.

    Home Assistant offers "Ignore" only on issues without a fix flow, so the
    flow has a step for it, like Home Assistant's own repairs.  It shows only
    a step's text, never the ``description`` of a fixable issue, so the menu
    carries the whole explanation.
    """

    def __init__(self, entry_id: str, entity_id: str) -> None:
        super().__init__()
        self._entry_id = entry_id
        self._entity_id = entity_id

    def _issue(self):
        return ir.async_get(self.hass).async_get_issue(DOMAIN, self.issue_id)

    def _placeholders(self):
        issue = self._issue()
        return issue.translation_placeholders if issue else None

    def _coordinator(self):
        return self.hass.data.get(DOMAIN, {}).get(self._entry_id)

    def _abort_if_gone(self):
        """An abort when there is no configured sensor to act on, else ``None``."""
        if self.hass.config_entries.async_get_entry(self._entry_id) is None:
            return self.async_abort(reason="entry_not_found")
        coordinator = self._coordinator()
        if coordinator is None:
            return self.async_abort(reason="not_loaded")
        if self._entity_id not in coordinator.energy_sensors:
            return self.async_abort(reason="already_resolved")
        return None

    async def async_step_ignore(self, user_input: dict[str, Any] | None = None):
        # Gone if the problem went away while the dialog was open.
        if self._issue() is None:
            return self.async_abort(reason="already_resolved")
        ir.async_ignore_issue(self.hass, DOMAIN, self.issue_id, True)
        # An abort, because any other result deletes the issue.
        return self.async_abort(reason="issue_ignored")


class LostSensorRepairFlow(SensorRepairFlow):
    """Replace an energy sensor that has gone away, or ignore the notice."""

    async def async_step_init(self, user_input: dict[str, Any] | None = None):
        return self.async_show_menu(
            step_id="init",
            menu_options=["replace", "ignore"],
            description_placeholders=self._placeholders(),
        )

    async def async_step_replace(self, user_input: dict[str, Any] | None = None):
        if gone := self._abort_if_gone():
            return gone
        coordinator = self._coordinator()

        errors = {}
        if user_input is not None:
            new_id = user_input["new_entity_id"]
            if new_id in coordinator.energy_sensors:
                errors["new_entity_id"] = "already_configured"
            elif self.hass.states.get(new_id) is None:
                errors["new_entity_id"] = "entity_not_found"
            elif await coordinator.async_replace_sensor_and_reload(self._entity_id, new_id):
                return self.async_create_entry(title="", data={})
            else:
                errors["base"] = "replace_failed"

        return self.async_show_form(
            step_id="replace",
            data_schema=vol.Schema({
                vol.Required("new_entity_id"): selector.EntitySelector(
                    selector.EntitySelectorConfig(
                        domain="sensor",
                        device_class="energy",
                        exclude_entities=list(coordinator.energy_sensors),
                    )
                ),
            }),
            errors=errors,
            description_placeholders=self._placeholders(),
        )


class OffUnitRepairFlow(SensorRepairFlow):
    """Set the mode of a unit that is Off but in use, or ignore the notice."""

    async def async_step_init(self, user_input: dict[str, Any] | None = None):
        return self.async_show_menu(
            step_id="init",
            menu_options=["set_heating", "set_cooling", "ignore"],
            description_placeholders=self._placeholders(),
        )

    async def async_step_set_heating(self, user_input: dict[str, Any] | None = None):
        return await self._set_mode(MODE_HEATING)

    async def async_step_set_cooling(self, user_input: dict[str, Any] | None = None):
        return await self._set_mode(MODE_COOLING)

    async def _set_mode(self, mode: str):
        if gone := self._abort_if_gone():
            return gone
        coordinator = self._coordinator()
        # Do not overwrite a mode set while the dialog was open.
        if coordinator.get_unit_mode(self._entity_id) != MODE_OFF:
            return self.async_abort(reason="already_resolved")
        await coordinator.async_set_unit_mode(self._entity_id, mode)
        return self.async_create_entry(title="", data={})


async def async_create_fix_flow(
    hass: HomeAssistant,
    issue_id: str,
    data: dict[str, str | int | float | None] | None,
):
    """HA repairs platform entry point.

    A missing ``entry_id`` yields a flow that aborts on confirm rather
    than one that silently succeeds; see ``async_step_confirm``.
    """
    entry_id = (data or {}).get("entry_id")
    for kind, flow in (
        (REPAIR_ISSUE_SENSOR_LOST, LostSensorRepairFlow),
        (REPAIR_ISSUE_OFF_UNIT, OffUnitRepairFlow),
    ):
        if issue_id.startswith(kind):
            return flow(str(entry_id or ""), str((data or {}).get("entity_id") or ""))
    return DniDhiOutageRepairFlow(str(entry_id) if entry_id else "")
