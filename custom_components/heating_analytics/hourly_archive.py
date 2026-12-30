"""Hourly log archive: hours too old for the live log, in compressed files.

With the Archive choice the live ``_hourly_log`` holds 90-121 days, and every
month that is wholly older than ``ARCHIVE_LIVE_DAYS`` is moved here instead of
being deleted (#1167).  The entries repeat the same keys and entity ids, so
they shrink to about 1/17 as gzip: a year is 1-2 MB, against ~35 MB in the
main storage file, which is rewritten every hour.

Files, in ``.storage/heating_analytics_archive_<entry id>/``:

* ``2026-01.1.jsonl.gz`` - one month (in UTC), one entry per line after a header line
  ``{"format", "month", "hours", "edits"}``.  **Never rewritten.**  Hours the
  month lacks, or holds in another form (a restored backup, a CSV import),
  become ``2026-01.2.jsonl.gz``; the highest number wins.
* ``edit.1.json``, ``edit.2.json`` ... - changes to archived hours (a replaced
  sensor, or a restore that undoes CSV imports), applied
  in order when the hours are read.  A header's ``edits`` is the number of
  edits that existed when the file was written, so an edit applies only to
  files older than itself: an id that is taken into use again later is not
  renamed by an old edit.  They lie here and not in the main storage because
  restoring an older backup must not undo them: the configuration, which names
  the sensors, is not restored either.

No file is ever changed, so any copy of one, however old, is a right one.

Everything named ``*_sync`` does file work and runs in an executor.  The
``lock`` covers a whole move, from the copy taken to the hours removed, and a
sensor replacement, from the edit written to the live entries renamed.  A
month is thereby archived either wholly before a replacement (and the edit
applies to it) or wholly after.
"""
from __future__ import annotations

import asyncio
import base64
import gzip
import itertools
import logging
import os
import re
import time
import zlib
from collections.abc import Iterator
from datetime import date, datetime, timedelta

import orjson

from .helpers import (
    INVALID_KEY,
    log_entry_instant,
    rename_unit_in_log_entry,
    timestamp_instant,
)

_LOGGER = logging.getLogger(__name__)

ARCHIVE_FORMAT = 1
_FILE_RE = re.compile(r"(\d{4}-\d{2})\.(\d+)\.jsonl\.gz")
_EDIT_RE = re.compile(r"edit\.(\d+)\.json")
EDIT_RENAME_UNIT = "rename_unit"
EDIT_FORGET_IMPORTED = "forget_imported"


def _is_known_edit(edit: dict) -> bool:
    kind = edit.get("kind")
    return kind == EDIT_FORGET_IMPORTED or (
        kind == EDIT_RENAME_UNIT
        and isinstance(edit.get("old"), str) and isinstance(edit.get("new"), str)
    )


def _edit_name(number: int) -> str:
    return f"edit.{number}.json"


class ArchiveError(Exception):
    """An archive file that cannot be used: damaged, or of a newer format."""


def dump_entry(entry: dict) -> bytes:
    """One hourly entry as an archive line.

    Without the user's marks for wrong readings: they can change, and are
    set again when the hours are read (invalid_periods.py).
    """
    if INVALID_KEY in entry:
        entry = {k: v for k, v in entry.items() if k != INVALID_KEY}
    return orjson.dumps(entry, option=orjson.OPT_NON_STR_KEYS, default=str)


def entry_month(entry: dict) -> str | None:
    """The month (``YYYY-MM``, in UTC) an hourly entry is filed under.

    Not the local month: an hour must belong to the same file whatever time
    zone it is written in, or a replaced copy could live on in another month.
    """
    instant = log_entry_instant(entry) if isinstance(entry, dict) else None
    return None if instant is None else f"{instant:%Y-%m}"


def next_month_start(month: str) -> date:
    year, number = int(month[:4]), int(month[5:7])
    return date(year + number // 12, number % 12 + 1, 1)


def apply_edits(entry: dict, edits: list[dict | None]) -> None:
    """Make later changes to an archived hour, in the order they were made.

    ``None`` holds the place of an edit that cannot be read.
    """
    for edit in edits:
        if edit and edit.get("kind") == EDIT_RENAME_UNIT:
            rename_unit_in_log_entry(entry, edit["old"], edit["new"])


def _parse_month_file(content: bytes) -> tuple[dict, list[bytes]]:
    """A month file's header and entry lines, checked."""
    try:
        lines = gzip.decompress(content).split(b"\n")
        header = orjson.loads(lines[0])
        version = header["format"]
        hours, edits = int(header["hours"]), int(header["edits"])
    except (OSError, EOFError, ValueError, KeyError, TypeError, zlib.error) as err:
        raise ArchiveError(f"cannot be read: {err}") from err
    if version != ARCHIVE_FORMAT:
        raise ArchiveError(f"has format {version}, written by a newer version")
    if len(lines) - 1 != hours:
        raise ArchiveError(f"holds {len(lines) - 1} of {hours} hours")
    return {"edits": edits}, lines[1:]


def is_forgotten(entry: dict, edits: list[dict | None]) -> bool:
    """Is this an hour from a CSV file that a later restore has undone?"""
    return "unit_breakdown" not in entry and any(
        edit and edit.get("kind") == EDIT_FORGET_IMPORTED for edit in edits
    )


def replaces(new: dict, old: dict | None) -> bool:
    """Does ``new`` take the place of ``old`` for the same hour?

    The later one does, except that an hour from a CSV file, which has no
    units, never hides one the integration logged itself.
    """
    return old is None or "unit_breakdown" in new or "unit_breakdown" not in old


def combine_hours(archived: dict[datetime, dict], log: list[dict]) -> list[dict]:
    """``log`` with archived hours added, each hour once, in time order.

    An hour in both is taken from ``log`` (see :func:`replaces`).  It happens
    after a crash between storing and removing, and after a restored backup.
    """
    if not archived:
        return list(log)
    combined = dict(archived)
    unplaced = []
    for entry in log:
        instant = log_entry_instant(entry)
        if instant is None:
            unplaced.append(entry)
        elif replaces(entry, combined.get(instant)):
            combined[instant] = entry
    return unplaced + [combined[instant] for instant in sorted(combined)]


def _backup_part(backup, key: str, kind: type):
    """One part of a backup's archive; empty when the backup has none."""
    part = backup.get(key) if isinstance(backup, dict) else None
    return part if isinstance(part, kind) else kind()


class HourlyArchive:
    """The archive files of one configuration entry."""

    def __init__(self, hass, entry_id: str) -> None:
        self._hass = hass
        self._entry_id = entry_id
        self.lock = asyncio.Lock()
        # Unloaded: a new coordinator, with a lock of its own, has taken over.
        self.closed = False
        # State for the repair notices and the diagnostics file.
        self.write_error: str | None = None
        self.write_failing_since: float | None = None  # time.monotonic()
        self.unreadable: set[str] = set()
        self._edits_seen = 0  # the highest number of edits a file refers to

    @property
    def directory(self) -> str:
        return self._hass.config.path(
            ".storage", f"heating_analytics_archive_{self._entry_id}"
        )

    async def _job(self, func, *args):
        job = asyncio.ensure_future(self._hass.async_add_executor_job(func, *args))
        try:
            return await asyncio.shield(job)
        except asyncio.CancelledError:
            # A cancelled service call does not stop the thread, and the
            # caller must not let go of the lock before the thread is done.
            while not job.done():
                try:
                    await asyncio.wait([job])
                except asyncio.CancelledError:
                    continue
            raise

    # --- Files (executor) -------------------------------------------------

    def _files_sync(self) -> list[tuple[str, int, str]]:
        """``(month, number, path)`` of every month file, in reading order."""
        directory = self.directory
        try:
            names = os.listdir(directory)
        except FileNotFoundError:
            names = []
        found = []
        for name in names:
            match = _FILE_RE.fullmatch(name)
            if match:
                found.append((match[1], int(match[2]), os.path.join(directory, name)))
        # A month file the user has taken away is no longer a problem.
        self.unreadable = {n for n in self.unreadable if _EDIT_RE.fullmatch(n) or n in names}
        return sorted(found)

    def _write_file_sync(self, name: str, content: bytes) -> str:
        """Put a file in place whole or not at all, also across a power cut."""
        directory = self.directory
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, name)
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        try:
            fd = os.open(directory, os.O_RDONLY)
        except OSError:  # a directory cannot be opened on every platform
            return path
        try:
            os.fsync(fd)
        except OSError:
            pass
        finally:
            os.close(fd)
        return path

    def _read_lines_sync(self, path: str) -> tuple[dict, list[bytes]]:
        """:func:`_parse_month_file` of a file on disk."""
        try:
            with open(path, "rb") as f:
                content = f.read()
        except OSError as err:
            raise ArchiveError(f"cannot be read: {err}") from err
        return _parse_month_file(content)

    def _edits_sync(self) -> tuple[list[dict | None], dict[str, str]]:
        """All edits in order, and the ones that cannot be read, with why.

        A missing or damaged edit keeps its place as ``None``: the numbers in
        the month files count it.
        """
        try:
            matches = [_EDIT_RE.fullmatch(name) for name in os.listdir(self.directory)]
        except FileNotFoundError:
            matches = []
        count = max([self._edits_seen, *(int(m[1]) for m in matches if m)])
        edits: list[dict | None] = []
        failed: dict[str, str] = {}
        for number in range(1, count + 1):
            name = _edit_name(number)
            try:
                with open(os.path.join(self.directory, name), "rb") as f:
                    edit = orjson.loads(f.read())
                if edit["format"] != ARCHIVE_FORMAT:
                    raise ArchiveError(f"has format {edit['format']}, written by a newer version")
                if not _is_known_edit(edit):
                    raise ArchiveError("does not say what to change")
            except ArchiveError as err:
                edit, failed[name] = None, str(err)
            except FileNotFoundError:
                edit, failed[name] = None, "is missing"
            except (OSError, ValueError, KeyError, TypeError) as err:
                edit, failed[name] = None, f"cannot be read: {err}"
            edits.append(edit)
        return edits, failed

    def _read_sync(
        self, first_month: str | None = None, last_month: str | None = None
    ) -> dict[datetime, dict]:
        """Archived hours by instant, edits applied, the newest file winning.

        A file that cannot be used is left out and named in ``unreadable``;
        the rest is still read.  ``first_month`` / ``last_month`` limit the months.
        """
        contents: list[tuple[dict, list[dict]]] = []
        failed: dict[str, str] = {}
        checked: set[str] = set()
        for month, _number, path in self._files_sync():
            if (first_month and month < first_month) or (last_month and month > last_month):
                continue
            name = os.path.basename(path)
            checked.add(name)
            try:
                header, lines = self._read_lines_sync(path)
                contents.append((header, [orjson.loads(line) for line in lines]))
            except (ArchiveError, ValueError) as err:
                failed[name] = str(err)
                continue
            self._edits_seen = max(self._edits_seen, header["edits"])
        # After the month files, which say how many edits there must be.
        edits, failed_edits = self._edits_sync()
        checked.update(_edit_name(n) for n in range(1, len(edits) + 1))
        failed.update(failed_edits)
        hours: dict[datetime, dict] = {}
        for header, entries in contents:
            pending = edits[header["edits"]:]
            for entry in entries:
                if is_forgotten(entry, pending):
                    continue
                apply_edits(entry, pending)
                instant = log_entry_instant(entry)
                if instant is not None and replaces(entry, hours.get(instant)):
                    hours[instant] = entry
        for name, reason in failed.items():
            if name not in self.unreadable:
                _LOGGER.error("Hourly archive: %s %s. It is left as it is.", name, reason)
        self.unreadable = (self.unreadable - checked) | set(failed)
        return dict(sorted(hours.items()))

    def _recheck_sync(self, names: set[str]) -> None:
        """Look again at files a notice from before a restart names."""
        for name in names:
            if match := _EDIT_RE.fullmatch(name):
                # The last one can be missing altogether.
                self._edits_seen = max(self._edits_seen, int(match[1]))
        self._read_sync("9999-99")  # the edits
        for month in {name[:7] for name in names if _FILE_RE.fullmatch(name)}:
            self._read_sync(month, month)

    @property
    def names_uncertain(self) -> bool:
        """Is a sensor replacement unreadable?  Old hours then have old ids."""
        return any(_EDIT_RE.fullmatch(name) for name in self.unreadable)

    def iter_sync(
        self, start: datetime | None = None, end: datetime | None = None
    ) -> Iterator[tuple[datetime, dict]]:
        """Archived hours in time order, one month in memory at a time.

        For all hours of the archive, or at least those between two UTC
        instants: whole months are read.
        """
        first = f"{start:%Y-%m}" if start else ""
        last = f"{end:%Y-%m}" if end else "9999-12"
        for month in sorted({m for m, _n, _p in self._files_sync() if first <= m <= last}):
            yield from self._read_sync(month, month).items()

    def _compare_sync(self, imported: dict[datetime, dict]) -> tuple[set[datetime], dict[str, int]]:
        """Which imported hours the archive has already, and its hours per day.

        An archived hour that itself came from a CSV file is not counted as
        there when the new row says something else: a wrong import can be
        put right by importing the right file.
        """
        there: set[datetime] = set()
        per_day: dict[str, int] = {}
        for instant, entry in self.iter_sync(min(imported), max(imported)):
            day = entry["timestamp"][:10]
            per_day[day] = per_day.get(day, 0) + 1
            row = imported.get(instant)
            if row is not None and (
                not replaces(row, entry) or all(entry.get(k) == v for k, v in row.items())
            ):
                there.add(instant)
        return there, per_day

    def _days_sync(self, days: set[str]) -> dict[str, dict[datetime, dict]]:
        """Archived hours of these local days (``YYYY-MM-DD``), by day."""
        found: dict[str, dict[datetime, dict]] = {}
        # A local day can reach into the next or previous month in UTC.
        dates = [date.fromisoformat(day) for day in days]
        nearby = (d + timedelta(days=n) for d in dates for n in (-1, 0, 1))
        for month in sorted({f"{d:%Y-%m}" for d in nearby}):
            for instant, entry in self._read_sync(month, month).items():
                day = entry["timestamp"][:10]
                if day in days:
                    found.setdefault(day, {})[instant] = entry
        return found

    def _store_month_sync(self, month: str, lines: list[bytes]) -> None:
        """Make sure the archive holds these hours of ``month``, as they are.

        Returns only when every line can be read back from the archive;
        raises otherwise.  Nothing is written when it already does.  An hour
        without units is not stored over a logged one (:func:`replaces`).
        """
        if self.closed:
            raise ArchiveError("the integration has been loaded again meanwhile")
        archived = self._read_sync(month, month)

        def is_missing(line: bytes) -> bool:
            entry = orjson.loads(line)
            there = archived.get(log_entry_instant(entry))
            return there != entry and replaces(entry, there)

        lines = [line for line in lines if is_missing(line)]
        if not lines:
            return
        header = {
            "format": ARCHIVE_FORMAT, "month": month,
            "hours": len(lines), "edits": len(self._edits_sync()[0]),
        }
        content = gzip.compress(b"\n".join([orjson.dumps(header), *lines]), 6)
        number = 1 + max((n for m, n, _p in self._files_sync() if m == month), default=0)
        path = self._write_file_sync(f"{month}.{number}.jsonl.gz", content)
        _header, stored = self._read_lines_sync(path)
        if stored != lines:
            raise ArchiveError(f"{os.path.basename(path)} does not hold what was written")

    def _update_hours_sync(self, changes: dict[datetime, dict]) -> int:
        """Give archived hours new values, in additional files.

        ``changes`` holds the fields to set per instant.  Returns the number
        of archived hours that were changed.

        Refused while a file is damaged.  An hour is written whole, so what
        the damaged file says about it would be lost when that is put back.
        """
        changed = 0
        first, last = f"{min(changes):%Y-%m}", f"{max(changes):%Y-%m}"
        archived = self._read_sync(first, last)
        damaged = sorted(
            n for n in self.unreadable
            if first <= n[:7] <= last or (_EDIT_RE.fullmatch(n) and archived.keys() & changes.keys())
        )
        if damaged:
            raise ArchiveError(f"{', '.join(damaged)} cannot be read")
        for month in sorted({m for m, _n, _p in self._files_sync() if first <= m <= last}):
            lines = [
                dump_entry({**entry, **changes[instant]})
                for instant, entry in self._read_sync(month, month).items()
                if any(entry.get(k) != v for k, v in changes.get(instant, {}).items())
            ]
            if lines:
                self._store_month_sync(month, lines)
                changed += len(lines)
        return changed

    def _add_edit_sync(self, edit: dict) -> None:
        # Also without any files: a backup from before this change can be
        # restored later, and its hours are then archived under the old id.
        # Every month file is asked how many edits it counts: the new one must
        # not take the number of one that is missing.
        for _month, _number, path in self._files_sync():
            try:
                self._edits_seen = max(self._edits_seen, self._read_lines_sync(path)[0]["edits"])
            except ArchiveError:
                continue
        number = len(self._edits_sync()[0]) + 1
        content = orjson.dumps({"format": ARCHIVE_FORMAT, **edit}, option=orjson.OPT_INDENT_2)
        self._write_file_sync(_edit_name(number), content)

    # --- Backup and restore (executor) ------------------------------------

    def _backup_sync(self) -> dict | None:
        """The whole archive for a backup file, or ``None`` when it is empty."""
        edits, failed = self._edits_sync()
        for name, reason in failed.items():
            _LOGGER.error("Hourly archive: %s %s. The backup is made without it.", name, reason)
        files = {}
        for _month, _number, path in self._files_sync():
            name = os.path.basename(path)
            try:
                with open(path, "rb") as f:
                    files[name] = base64.b64encode(f.read()).decode()
            except OSError as err:
                _LOGGER.error(
                    "Hourly archive: %s cannot be read: %s. The backup is made without it.",
                    name, err,
                )
        if not files and not edits:
            return None
        return {"format": ARCHIVE_FORMAT, "edits": edits, "files": files}

    def _later_edits_sync(self, backup, made_at: datetime | None) -> list[dict]:
        """Changes made here after a backup, which its hours do not have yet.

        A change the backup lists is left to the backup: its live log has it
        already, and its files get it from the backup's own edits.  Raises
        when one made here cannot be read: hours stored without it would keep
        the wrong sensor for good.
        """
        edits, failed = self._edits_sync()
        if failed:
            raise ArchiveError(f"{', '.join(sorted(failed))} cannot be read")
        if made_at is None:
            return []
        known = _backup_part(backup, "edits", list)
        return [
            edit for edit in edits
            if edit.get("kind") == EDIT_RENAME_UNIT and edit not in known and (at := timestamp_instant(edit.get("at"))) and at > made_at
        ]

    @staticmethod
    def _backup_months(backup, later: list[dict]) -> Iterator[tuple[str, dict[datetime, dict]]]:
        """The hours in a backup's month files, with today's entity ids.

        The number in a file's header counts the changes in the backup's own
        list, so that list is applied, and then the ``later`` ones made here.
        A damaged file is reported and left out.
        """
        edits = _backup_part(backup, "edits", list)
        files = _backup_part(backup, "files", dict)
        matches = sorted(
            (match[1], int(match[2]), name) for name in files
            if (match := _FILE_RE.fullmatch(name))
        )
        for month, names in itertools.groupby(matches, key=lambda m: m[0]):
            hours: dict[datetime, dict] = {}
            for _month, _number, name in names:
                try:
                    content = base64.b64decode(files[name], validate=True)
                    header, lines = _parse_month_file(content)
                    pending = [*edits[header["edits"]:], *later]
                    entries = [
                        entry for line in lines
                        if not is_forgotten(entry := orjson.loads(line), pending)
                    ]
                    for entry in entries:
                        apply_edits(entry, pending)
                except (ArchiveError, ValueError, TypeError, KeyError, AttributeError) as err:
                    _LOGGER.error(
                        "Restore: %s in the backup cannot be used: %s. "
                        "The other months are restored.", name, err,
                    )
                    continue
                for entry in entries:
                    instant = log_entry_instant(entry)
                    if instant is not None and replaces(entry, hours.get(instant)):
                        hours[instant] = entry
            yield month, hours

    def _fill_log_sync(self, log: list[dict], backup, later: list[dict], limit: int) -> list[dict]:
        """A restored log with the newest hours of the backup's archive.

        For a retention in days, whose log holds ``limit`` hours.  Nothing
        that is in the log is taken out here.
        """
        room = limit - len(log)
        if room <= 0:
            return log
        have = {log_entry_instant(entry) for entry in log}
        added: dict[datetime, dict] = {}
        for _month, hours in self._backup_months(backup, later):
            added.update((i, entry) for i, entry in hours.items() if i not in have)
            added = dict(sorted(added.items(), key=lambda item: item[0])[-room:])
        return combine_hours(added, log)

    def _add_backup_sync(
        self, backup, later: list[dict], extra: list[dict], restored: set[datetime]
    ) -> None:
        """Put the hours of a backup's archive back as they were.

        Hours imported from a CSV file that the backup lacks are forgotten:
        a wrong import is a common reason to restore.  Logged ones are kept.
        ``extra`` are hours of its live log to be stored too, ``restored``
        all of that log's instants; as when reading, the log comes before the
        files.  Nothing is written for hours that are archived just like
        that, so restoring the same backup again stores nothing.
        """
        had = set(restored)
        for _month, hours in self._backup_months(backup, later):
            had |= hours.keys()
        if any("unit_breakdown" not in e and i not in had for i, e in self.iter_sync()):
            self._add_edit_sync({"kind": EDIT_FORGET_IMPORTED})
        by_month: dict[str, list[dict]] = {}
        for entry in extra:
            if month := entry_month(entry):
                by_month.setdefault(month, []).append(entry)
        for month, hours in self._backup_months(backup, later):
            entries = combine_hours(hours, by_month.pop(month, []))
            self._store_month_sync(month, [dump_entry(entry) for entry in entries])
        for month, entries in sorted(by_month.items()):
            self._store_month_sync(month, [dump_entry(entry) for entry in entries])

    def _summary_sync(self) -> dict:
        files = self._files_sync()
        hours = 0
        for _month, _number, path in files:
            try:
                hours += len(self._read_lines_sync(path)[1])
            except ArchiveError:
                continue
        return {
            "files": len(files),
            "first_month": files[0][0] if files else None,
            "last_month": files[-1][0] if files else None,
            "hours_in_files": hours,
            "bytes": sum(os.path.getsize(path) for _m, _n, path in files),
        }

    # --- Event loop -------------------------------------------------------

    async def async_read(self, first_month: str | None = None) -> dict[datetime, dict]:
        """Archived hours by instant, oldest first, from ``first_month`` on."""
        return await self._job(self._read_sync, first_month)

    async def async_store(self, month: str, lines: list[bytes]) -> None:
        """Archive hours of one month (:func:`dump_entry` of each entry).

        Raises :class:`ArchiveError` unless they are safely stored.

        The caller holds ``lock`` and removes the hours from the live log
        only after this returns.
        """
        try:
            await self._job(self._store_month_sync, month, lines)
        except Exception as err:  # noqa: BLE001 - whatever it was, the hours must stay
            if self.write_error is None:
                _LOGGER.error(
                    "Hourly archive: could not store %s: %s", month, err,
                    exc_info=not isinstance(err, (ArchiveError, OSError)),
                )
                self.write_failing_since = time.monotonic()
            self.write_error = f"{month}: {err}"
            raise ArchiveError(self.write_error) from err
        self.clear_write_error()

    def clear_write_error(self) -> None:
        self.write_error = self.write_failing_since = None

    async def _store_for_user(self, func, *args):
        """Run a job that stores hours for a service the user called.

        The service reports the failure.  ``write_error`` is about hours that
        wait in the live log, and is tried again every hour; this is not.
        """
        try:
            return await self._job(func, *args)
        except OSError as err:
            raise ArchiveError(f"could not be stored: {err}") from err

    async def async_compare(
        self, imported: dict[datetime, dict]
    ) -> tuple[set[datetime], dict[str, int]]:
        """Imported hours that are archived already, and archived hours per day."""
        return await self._job(self._compare_sync, imported)

    async def async_days(self, days: set[str]) -> dict[str, dict[datetime, dict]]:
        """Archived hours of these local days, by day and instant."""
        return await self._job(self._days_sync, days) if days else {}

    async def async_update_hours(self, changes: dict[datetime, dict]) -> int:
        """Set fields on archived hours; returns how many were changed.

        The caller holds ``lock``.  Raises :class:`ArchiveError` when the
        changes could not be stored.
        """
        if not changes:
            return 0
        return await self._store_for_user(self._update_hours_sync, changes)

    async def async_backup(self) -> dict | None:
        """The archive for a backup file.  The caller holds ``lock``."""
        return await self._job(self._backup_sync)

    async def async_later_edits(self, backup, made_at: datetime | None) -> list[dict]:
        """Changes made here after a backup that it does not know."""
        return await self._job(self._later_edits_sync, backup, made_at)

    async def async_fill_restored_log(
        self, log: list[dict], backup, later: list[dict], limit: int
    ) -> list[dict]:
        """A restored log with hours from the backup's archive, up to ``limit``."""
        return await self._job(self._fill_log_sync, log, backup, later, limit)

    async def async_add_backup(
        self, backup, later: list[dict], extra: list[dict], restored: set[datetime]
    ) -> None:
        """Put the hours of a backup back in the archive.

        The caller holds ``lock``.  Raises :class:`ArchiveError` when it
        could not all be stored.
        """
        await self._store_for_user(self._add_backup_sync, backup, later, extra, restored)

    async def async_recheck(self, names: set[str]) -> None:
        """Look again at these files; the result is in ``unreadable``."""
        await self._job(self._recheck_sync, names)

    async def async_last_edit(self) -> dict | None:
        """The newest change to archived hours; ``None`` if none can be read."""
        edits, _failed = await self._job(self._edits_sync)
        return edits[-1] if edits else None

    async def async_add_rename(self, old: str, new: str, at: str) -> None:
        """Note that a unit's sensor was replaced.  The caller holds ``lock``."""
        if self.closed:
            raise OSError("the integration has been loaded again meanwhile")
        await self._job(
            self._add_edit_sync,
            {"kind": EDIT_RENAME_UNIT, "old": old, "new": new, "at": at},
        )

    async def async_summary(self) -> dict:
        """What the archive holds, for the diagnostics file."""
        return {
            **await self._job(self._summary_sync),
            "write_error": self.write_error,
            "unreadable": sorted(self.unreadable),
        }
