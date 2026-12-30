"""Periods in which one unit's meter readings are known to be wrong (#1166).

A meter that goes silent is recorded by ``units_reporting``.  This is for
readings that arrive but are wrong: only the user knows, and marks them.

``coordinator._invalid_periods`` is the one truth: a list of
``{"entity_id", "start", "end", "note", "marked_at"}``, whole hours, ``end``
exclusive and ``None`` for "until it is removed".  ``marked_at`` is when the
user made the mark, for the notice about a forgotten one (``repairs.py``).
Metered values are never changed, so removing a mark undoes it completely.

From the list, :func:`refresh` sets ``invalid`` = ``{entity_id: share}`` on
the hourly-log entries and ``daily_history`` days the marks cover.  It is
derived: worked out again whenever the marks or the history change, set on
archived hours when they are read, and never written to the archive.
Readers go through ``helpers.unit_marked_invalid`` (the unit) and
``helpers.house_marked_invalid`` / ``global_learning_paused`` (the house).

``share`` is how much of the house the unit is, in metered energy.  It is
decided per unit and not per hour: a faulty meter teaches the model a wrong
expected base, and hours logged before May 2026 have none.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import NamedTuple

from homeassistant.util import dt as dt_util

from .helpers import (
    INVALID_KEY,
    as_utc_instant,
    daily_energy_is_unit_attributed,
    finite_float,
    hour_start_utc,
    log_entry_instant,
    timestamp_instant,
)

# Fewer unmarked days than this at the period's temperatures: use them all.
_MIN_COMPARABLE_DAYS = 14


class Cover(NamedTuple):
    """One mark, ready to be looked up."""

    entity_id: str
    start: datetime          # UTC
    end: datetime | None     # UTC, exclusive
    first_day: str           # local days touched, both included
    last_day: str | None
    share: float

    def has_instant(self, instant: datetime) -> bool:
        return self.start <= instant and (self.end is None or instant < self.end)

    def has_day(self, day: str) -> bool:
        return self.first_day <= day and (self.last_day is None or day <= self.last_day)


# --- The list ---------------------------------------------------------------


def hour_floor(moment: datetime) -> datetime:
    """Start of the hour ``moment`` is in, as a UTC instant."""
    return hour_start_utc(dt_util.as_local(moment))


def hour_ceil(moment: datetime) -> datetime:
    """End of the last hour that has begun before ``moment``."""
    return hour_floor(moment - timedelta(microseconds=1)) + timedelta(hours=1)


def whole_hours(
    start: datetime | None, end: datetime | None
) -> tuple[datetime | None, datetime | None]:
    """The hours a period touches; raises ``ValueError`` when it ends first.

    Compared as given: two times within one hour round to a whole hour
    whichever comes first.
    """
    if start is not None and end is not None and as_utc_instant(end) <= as_utc_instant(start):
        raise ValueError("The period must end after it starts")
    return (
        None if start is None else hour_floor(start), None if end is None else hour_ceil(end)
    )


def _text(instant: datetime | None) -> str | None:
    return None if instant is None else dt_util.as_local(instant).isoformat()


def _mark(
    entity_id: str, start: datetime, end: datetime | None, note: str | None, marked_at: str | None
) -> dict:
    return {
        "entity_id": entity_id, "start": _text(start), "end": _text(end), "note": note,
        "marked_at": marked_at,
    }


def periods_from(raw) -> list[dict]:
    """The stored list, without anything that is not a usable mark."""
    periods = []
    for item in raw if isinstance(raw, list) else ():
        if not isinstance(item, dict) or not isinstance(item.get("entity_id"), str):
            continue
        start = timestamp_instant(item.get("start"))
        end = timestamp_instant(item.get("end"))
        if start is None or (end is None and item.get("end") is not None):
            continue
        note = item.get("note")
        periods.append(_mark(
            item["entity_id"], start, end, note if isinstance(note, str) else None,
            _text(timestamp_instant(item.get("marked_at"))),
        ))
    return periods


def without(
    periods: list[dict], entity_id: str, start: datetime | None, end: datetime | None
) -> list[dict]:
    """The marks with ``[start, end)`` taken out for one unit.

    ``None`` is no limit on that side.  A mark that reaches beyond the range
    keeps the rest.
    """
    kept = []
    for period in periods:
        first, last = timestamp_instant(period["start"]), timestamp_instant(period["end"])
        if (
            period["entity_id"] != entity_id
            or (end is not None and end <= first)
            or (start is not None and last is not None and last <= start)
        ):
            kept.append(period)
            continue
        if start is not None and first < start:
            kept.append(_mark(entity_id, first, start, period["note"], period["marked_at"]))
        if end is not None and (last is None or end < last):
            kept.append(_mark(entity_id, end, last, period["note"], period["marked_at"]))
    return kept


def with_mark(
    periods: list[dict], entity_id: str, start: datetime, end: datetime | None, note: str | None
) -> list[dict]:
    """The marks with one more; it replaces what it overlaps for the unit."""
    mark = _mark(entity_id, start, end, note, _text(dt_util.utcnow()))
    return sorted(
        [*without(periods, entity_id, start, end), mark],
        key=lambda p: (timestamp_instant(p["start"]), p["entity_id"]),
    )


def renamed(
    periods: list[dict], old: str, new: str, new_meter_from: datetime | None
) -> list[dict]:
    """The marks after a unit's sensor was replaced.

    ``new_meter_from``: another meter from then on, so an open mark ends
    there.  ``None`` when the same meter only got a new id.
    """
    if new_meter_from is not None:
        periods = without(periods, old, new_meter_from, None)
    return [
        {**period, "entity_id": new} if period["entity_id"] == old else period
        for period in periods
    ]


# --- What the marks cover ---------------------------------------------------


def _unit_share(entity_id: str, spans: list[Cover], daily_history: dict, log: list) -> float:
    """The unit's share of the house: the larger of marked and unmarked.

    Marked, because a meter can read far too high.  Unmarked, because it can
    read far too low, or nothing: there on days as cold as the marked ones,
    since a unit's share follows the season.
    """
    def ratio(pairs) -> float:
        pairs = list(pairs)
        house = sum(kwh for _unit, kwh in pairs)
        return sum(unit for unit, _kwh in pairs) / house if house > 0.0 else 0.0

    days = []
    for day, entry in daily_history.items():
        if not isinstance(entry, dict) or not daily_energy_is_unit_attributed(entry):
            continue
        kwh = finite_float(entry.get("kwh"))
        unit = finite_float((entry.get("unit_breakdown") or {}).get(entity_id)) or 0.0
        if kwh is not None and kwh > 0.0:
            days.append((day, unit, kwh, finite_float(entry.get("temp"))))
    days.sort(key=lambda d: d[0])
    # Before its first energy and after its last the unit was not there.
    seen = [i for i, d in enumerate(days) if d[1] > 0.0]
    in_use = days[seen[0] : seen[-1] + 1] if seen else []
    unmarked = [d for d in in_use if not any(s.has_day(d[0]) for s in spans)]
    temps = [d[3] for d in days if d[3] is not None and any(s.has_day(d[0]) for s in spans)]
    if temps:
        alike = [d for d in unmarked if d[3] is not None and min(temps) <= d[3] <= max(temps)]
        if len(alike) >= _MIN_COMPARABLE_DAYS:
            unmarked = alike
    shares = [ratio((d[1], d[2]) for d in unmarked)]
    shares += [ratio((d[1], d[2]) for d in days if s.has_day(d[0])) for s in spans]

    # By the hour too: a few wrong hours disappear in a whole day.
    marked_hours: list[list] = [[] for _ in spans]
    unmarked_hours = []
    for entry in log:
        breakdown = entry.get("unit_breakdown") if isinstance(entry, dict) else None
        instant = log_entry_instant(entry) if isinstance(breakdown, dict) else None
        if instant is None:
            continue
        pair = (
            finite_float(breakdown.get(entity_id)) or 0.0,
            finite_float(entry.get("actual_kwh")) or 0.0,
        )
        inside = [i for i, s in enumerate(spans) if s.has_instant(instant)]
        for i in inside:
            marked_hours[i].append(pair)
        if not inside and not unmarked:
            unmarked_hours.append(pair)
    shares += [ratio(pairs) for pairs in (*marked_hours, unmarked_hours)]
    return round(min(1.0, max(shares)), 4)


def covers_of(periods: list[dict], daily_history: dict, log: list) -> list[Cover]:
    """The marks with each unit's share of the house."""
    spans: dict[str, list[Cover]] = {}
    for period in periods:
        start, end = timestamp_instant(period["start"]), timestamp_instant(period["end"])
        spans.setdefault(period["entity_id"], []).append(Cover(
            period["entity_id"], start, end,
            dt_util.as_local(start).date().isoformat(),
            end and dt_util.as_local(end - timedelta(microseconds=1)).date().isoformat(),
            0.0,
        ))
    return [
        cover._replace(share=share)
        for entity_id, unit_spans in spans.items()
        for share in [_unit_share(entity_id, unit_spans, daily_history, log)]
        for cover in unit_spans
    ]


def invalid_units_at(coordinator, instant: datetime | None) -> dict[str, float]:
    """``{entity_id: share}`` of the units marked in the hour at ``instant``."""
    covers = getattr(coordinator, "_invalid_covers", None)
    if not isinstance(covers, list) or not covers or instant is None:
        return {}
    return {c.entity_id: c.share for c in covers if c.has_instant(instant)}


def _set(entry: dict, units: dict[str, float]) -> None:
    if units:
        entry[INVALID_KEY] = units
    else:
        entry.pop(INVALID_KEY, None)


def stamp_hours(coordinator, entries) -> None:
    """Set or clear ``invalid`` on hourly-log entries."""
    marked = bool(getattr(coordinator, "_invalid_covers", None))
    for entry in entries:
        if isinstance(entry, dict) and (marked or INVALID_KEY in entry):
            _set(entry, invalid_units_at(coordinator, log_entry_instant(entry) if marked else None))


def refresh(coordinator) -> None:
    """Work out everything that follows from the marks again."""
    history, log = coordinator._daily_history, coordinator._hourly_log
    covers = coordinator._invalid_covers = covers_of(coordinator._invalid_periods, history, log)
    stamp_hours(coordinator, log)
    for day, entry in history.items():
        if isinstance(entry, dict):
            _set(entry, {c.entity_id: c.share for c in covers if c.has_day(day)})
