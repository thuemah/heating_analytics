"""Periods the user has marked as wrong for one unit's meter (#1166).

The central test changes what the marked meter said and requires every
service to answer the same: whatever reads those hours for learning or
calibration, today or in a later change, shows up there.
"""
# ruff: noqa: F811 - the fixtures are imported
from __future__ import annotations

import json
import random
from datetime import date, datetime, timedelta, timezone
from unittest.mock import patch

import pytest

import custom_components.heating_analytics as integration
from custom_components.heating_analytics import invalid_periods as ip
from custom_components.heating_analytics.helpers import (
    INVALID_KEY,
    global_learning_paused,
    house_marked_invalid,
    log_entry_instant,
    unit_day_energy,
    unit_hour_reported_kwh,
)
from tests.archive_helpers import NOW, OSLO, file_lines, month_files
from tests.test_archive_services import (  # noqa: F401
    SERVICES,
    _call,
    _clock,
    _json,
    _state,
    house,
    installs,
)
from tests.test_storage_backup_round_trip import AC, HEATER

START, END = datetime(2026, 10, 15, tzinfo=OSLO), datetime(2026, 11, 20, tzinfo=OSLO)
SWAP = datetime(2026, 9, 10, tzinfo=OSLO)


def _utc(*args) -> datetime:
    return datetime(*args, tzinfo=timezone.utc)


# --- The list ---------------------------------------------------------------


def _spans(periods, unit=HEATER):
    return [
        (p["start"][:13], p["end"] and p["end"][:13]) for p in periods if p["entity_id"] == unit
    ]


@pytest.fixture(autouse=True)
def local_time():
    """The real conversions, in Oslo."""
    from homeassistant.util import dt as dt_util
    with patch.object(dt_util, "as_local", lambda d: d.astimezone(OSLO)), \
            patch.object(dt_util, "parse_datetime", datetime.fromisoformat):
        yield


def test_marks_are_added_cut_and_removed():
    marks = ip.with_mark([], HEATER, _utc(2026, 1, 1), _utc(2026, 1, 10), "a")
    marks = ip.with_mark(marks, AC, _utc(2026, 1, 1), None, None)
    # An overlap is replaced, so no hour is marked twice.
    marks = ip.with_mark(marks, HEATER, _utc(2026, 1, 5), None, "b")
    assert _spans(marks) == [("2026-01-01T01", "2026-01-05T01"), ("2026-01-05T01", None)]
    # A piece out of the middle.
    marks = ip.without(marks, HEATER, _utc(2026, 1, 3), _utc(2026, 1, 7))
    assert _spans(marks) == [("2026-01-01T01", "2026-01-03T01"), ("2026-01-07T01", None)]
    # An open mark is ended by removing the rest of it.
    marks = ip.without(marks, HEATER, _utc(2026, 1, 9), None)
    assert _spans(marks)[-1] == ("2026-01-07T01", "2026-01-09T01")
    assert ip.without(marks, HEATER, _utc(2026, 2, 1), None) == marks
    assert _spans(ip.without(marks, HEATER, None, None)) == []
    assert _spans(ip.without(marks, HEATER, None, None), AC) == [("2026-01-01T01", None)]


def test_hours_are_whole_and_the_repeated_hour_is_two():
    assert ip.hour_floor(_utc(2026, 1, 1, 12, 30)) == _utc(2026, 1, 1, 12)
    assert ip.hour_ceil(_utc(2026, 1, 1, 12, 30)) == _utc(2026, 1, 1, 13)
    assert ip.hour_ceil(_utc(2026, 1, 1, 12)) == _utc(2026, 1, 1, 12)
    # The first 02:00-03:00 on the day the clocks go back.
    marks = ip.with_mark([], HEATER, _utc(2026, 10, 25, 0), _utc(2026, 10, 25, 1), None)
    cover = ip.covers_of(marks, {}, [])[0]
    assert cover.has_instant(_utc(2026, 10, 25, 0)) and not cover.has_instant(_utc(2026, 10, 25, 1))
    assert (cover.first_day, cover.last_day) == ("2026-10-25", "2026-10-25")


def test_a_period_to_midnight_does_not_touch_the_next_day():
    marks = ip.with_mark([], HEATER, _utc(2026, 1, 1, 23), _utc(2026, 1, 3, 23), None)
    cover = ip.covers_of(marks, {}, [])[0]
    assert (cover.first_day, cover.last_day) == ("2026-01-02", "2026-01-03")


def test_stored_rubbish_is_dropped():
    good = {
        "entity_id": HEATER, "start": "2026-01-01T00:00:00+01:00", "end": None, "note": None,
        "marked_at": "2026-01-03T10:00:00+01:00",
    }
    assert ip.periods_from([
        good, None, {}, {**good, "start": "x"}, {**good, "end": "x"}, {**good, "entity_id": 3},
    ]) == [good]
    # Only the time it was made is unusable: the mark still counts.
    assert ip.periods_from([{**good, "marked_at": "x"}]) == [{**good, "marked_at": None}]
    assert ip.periods_from({"a": 1}) == ip.periods_from(None) == []


# --- How much of the house the unit is --------------------------------------


def _days(share_of, temp_of=lambda i: 5.0, n=60):
    first = date(2026, 1, 1)
    return {
        (first + timedelta(days=i)).isoformat(): {
            "kwh": 50.0, "temp": temp_of(i),
            "unit_breakdown": {HEATER: 50.0 * share_of(i), AC: 50.0 * (1 - share_of(i))},
        }
        for i in range(n)
    }


@pytest.mark.parametrize(("inside", "outside", "expected"), [
    (0.0, 0.3, 0.3),    # reads nothing, or far too little
    (0.6, 0.04, 0.6),   # reads far too much
    (0.03, 0.05, 0.05),
])
def test_share_is_the_larger_of_marked_and_unmarked(inside, outside, expected):
    history = _days(lambda i: inside if 20 <= i < 40 else outside)
    marks = ip.with_mark([], HEATER, _utc(2026, 1, 20, 23), _utc(2026, 2, 9, 23), None)
    assert ip.covers_of(marks, history, [])[0].share == pytest.approx(expected)


def test_share_is_compared_at_the_same_temperatures():
    """A unit that heats in the cold only is not judged by its summer."""
    history = _days(
        lambda i: 0.0 if 20 <= i < 40 else (0.2 if i < 20 else 0.01),
        lambda i: 0.0 if i < 40 else 18.0, n=200,
    )
    marks = ip.with_mark([], HEATER, _utc(2026, 1, 20, 23), _utc(2026, 2, 9, 23), None)
    assert ip.covers_of(marks, history, [])[0].share == pytest.approx(0.2)


def test_days_before_the_unit_existed_do_not_dilute_it():
    history = _days(lambda i: 0.0 if i < 40 or i >= 55 else 0.25)
    marks = ip.with_mark([], HEATER, _utc(2026, 2, 23, 23), None, None)
    assert ip.covers_of(marks, history, [])[0].share == pytest.approx(0.25)


def test_a_few_wrong_hours_are_seen_by_the_hour():
    history = _days(lambda i: 0.03)
    log = [{
        "timestamp": f"2026-01-10T{h:02d}:00:00+01:00", "actual_kwh": 3.0,
        "unit_breakdown": {HEATER: 1.2 if h == 5 else 0.05},
    } for h in range(24)]
    marks = ip.with_mark([], HEATER, _utc(2026, 1, 10, 4), _utc(2026, 1, 10, 5), None)
    assert ip.covers_of(marks, history, log)[0].share == pytest.approx(0.4)


# --- What the readers are told ----------------------------------------------


def _entry(**fields):
    return {
        "timestamp": "2026-01-10T05:00:00+01:00", "actual_kwh": 3.0,
        "unit_breakdown": {HEATER: 0.3, AC: 2.7}, "units_reporting": [AC, HEATER], **fields,
    }


def test_the_unit_reads_as_not_reported_and_the_others_do_not():
    marked = _entry(**{INVALID_KEY: {HEATER: 0.05}})
    assert unit_hour_reported_kwh(marked, HEATER) is None
    assert unit_hour_reported_kwh(marked, AC) == 2.7
    day = {"kwh": 3.0, "unit_breakdown": {HEATER: 0.3, AC: 2.7},
           "unit_heating_kwh": {HEATER: 0.3, AC: 2.7}, "unit_cooling_kwh": {},
           INVALID_KEY: {HEATER: 0.05}}
    assert unit_day_energy(day, HEATER) is None
    assert unit_day_energy(day, AC) == (2.7, 0.0)


def test_the_house_pauses_on_the_share_not_on_the_expected_base():
    units = [HEATER, AC]
    # Hours from before the expected base was logged have none.
    assert global_learning_paused(_entry(**{INVALID_KEY: {HEATER: 0.10}}), units)
    assert not global_learning_paused(_entry(**{INVALID_KEY: {HEATER: 0.09}}), units)
    # Two small units together are a large one.
    assert global_learning_paused(_entry(**{INVALID_KEY: {HEATER: 0.05, AC: 0.05}}), units)
    # The hour's own expected base can still pause a unit that is small on average.
    base = {"unit_expected_base": {HEATER: 1.0, AC: 2.0}}
    assert global_learning_paused(_entry(**base, **{INVALID_KEY: {HEATER: 0.02}}), units)
    # Energy the global model never sees cannot spoil it...
    marked = {INVALID_KEY: {HEATER: 0.3}}
    assert not global_learning_paused(_entry(unit_modes={HEATER: "guest_heating"}, **marked), units)
    assert not global_learning_paused(_entry(**marked), units, unmetered={HEATER})
    # ...but it is in the metered total.
    assert house_marked_invalid(_entry(unit_modes={HEATER: "guest_heating"}, **marked))
    assert not house_marked_invalid(_entry())


# --- Every service ----------------------------------------------------------


def _change_readings(coord, seed: int) -> None:
    """Let the heater's meter say something else in the marked period."""
    rng = random.Random(seed)
    days = {}
    for entry in coord._hourly_log:
        if START <= datetime.fromisoformat(entry["timestamp"]) < END:
            units = entry["unit_breakdown"]
            old = units.get(HEATER, 0.0)
            new = round(old * rng.uniform(0.0, 0.4) + 0.001, 3)
            units[HEATER] = new
            entry["actual_kwh"] = round(entry["actual_kwh"] + new - old, 3)
        days.setdefault(entry["timestamp"][:10], []).append(entry)
    for day, entries in days.items():
        if day in coord._daily_history and START.date().isoformat() <= day < END.date().isoformat():
            coord._daily_history[day].update(coord._aggregate_daily_logs(entries))
    coord.refresh_invalid_periods()


ALSO = {
    "second memory": ("handle_calibrate_inertia", {"days": 112, "centered_energy_average": True}),
    "balance point": ("handle_calibrate_balance_point", {}),
    "heat source": ("handle_classify_heat_sources", {}),
}
CALLS = {name: call[:2] for name, call in SERVICES.items()} | ALSO


def _without_metered_totals(name: str, answer: dict) -> dict:
    """What a service reports of the metered energy itself stays as metered."""
    answer = dict(answer)
    if name == "retrain dry run":
        def model_only(part):
            return {k: v for k, v in part.items() if k not in ("actual_kwh", "excluded_mode_kwh")}
        effect = model_only(answer["prediction_effect"])
        effect["by_band"] = {k: model_only(v) for k, v in effect["by_band"].items()}
        effect["by_day"] = [model_only(d) for d in effect["by_day"]]
        answer["prediction_effect"] = effect
    return answer


@pytest.mark.parametrize("name", [n for n in CALLS if n != "compare periods"])
async def test_wrong_readings_make_no_difference_once_marked(hass, installs, name):
    handler, data = CALLS[name]
    coord = installs.long
    if name == "retrain, daily learning":
        coord.daily_learning_mode = True
    if name == "balance point":
        coord.wind_threshold = 99.0  # it leaves windy days out
    learned = {
        attr: _json(getattr(coord, attr)) for attr in (
            "_correlation_data", "_correlation_data_per_unit", "_observation_counts",
            "_aux_coefficients", "_aux_coefficients_per_unit", "_learning_buffer_global",
            "_learning_buffer_per_unit", "_learning_buffer_aux_per_unit",
            "_solar_coefficients_per_unit", "_solar_coefficients_4d_per_unit",
            "_learning_buffer_solar_per_unit", "_learning_buffer_solar_4d_per_unit",
            "_last_batch_fit_per_unit", "_per_unit_min_base_thresholds",
        )
    }
    u_coefficient, decay = coord._learned_u_coefficient, coord.solar_battery_decay
    results = {}
    for marked in (True, False):
        coord._invalid_periods = ip.with_mark([], HEATER, START, END, None) if marked else []
        for seed in (1, 2):
            for attr, value in learned.items():
                setattr(coord, attr, _json(value))
            coord._learned_u_coefficient, coord.solar_battery_decay = u_coefficient, decay
            coord._heat_source_state = {"last_run": None, "units": {}}
            _change_readings(coord, seed)
            answer = _json(await _call(hass, coord, handler, data))
            state = {
                k: v for k, v in _state(coord).items()
                if k not in ("daily_history", "last_updated", "heat_source")
            }
            results[marked, seed] = (_without_metered_totals(name, answer), state)
    if name in SERVICES:  # it computed something, and not of nothing
        assert SERVICES[name][2](results[False, 1][0] | (
            {"prediction_effect": {}} if name == "retrain dry run" else {}
        ))
    assert results[True, 1] == results[True, 2]
    # Otherwise the service does not read them and the test shows nothing.
    assert results[False, 1] != results[False, 2]


async def test_the_comparison_says_what_is_marked_and_keeps_the_totals(hass, installs):
    handler, data = CALLS["compare periods"]
    before = _json(await _call(hass, installs.long, handler, data))
    await installs.long.async_mark_invalid_period(HEATER, START, END, None)
    after = _json(await _call(hass, installs.long, handler, data))
    assert after["period_2"].pop("invalid_days") == 18
    assert "invalid_days" not in after["period_1"]
    note = ". Meter readings are marked as invalid on 18 days in the reference"
    assert after.pop("summary").endswith(note) and note not in before.pop("summary")
    assert after == before


@pytest.mark.parametrize("name", CALLS)
async def test_the_archive_gives_the_same_answer_with_a_mark(hass, installs, name):
    """The mark reaches the archived hours, and only when they are read."""
    handler, data = CALLS[name]
    answers = []
    for coord in (installs.long, installs.archive):
        if name == "retrain, daily learning":
            coord.daily_learning_mode = True
        files = {n: file_lines(p) for n, p in month_files(coord).items()}
        marked = await coord.async_mark_invalid_period(HEATER, SWAP, END, None)
        answers.append((marked, _json(await _call(hass, coord, handler, data)), _state(coord)))
        assert {n: file_lines(p) for n, p in month_files(coord).items()} == files
    assert answers[0][0]["marked_hours"] == 71 * 24 + 1  # the clocks go back
    assert answers[0] == answers[1]


async def test_the_mark_is_never_written_to_the_archive(hass, installs):
    coord = installs.archive
    await coord.async_mark_invalid_period(HEATER, SWAP, None, None)
    assert all(INVALID_KEY in e for e in coord._hourly_log if e["timestamp"] >= "2026-10-02")
    with _clock(NOW + timedelta(days=70)):
        await coord.async_trim_hourly_log()
    files = month_files(coord)
    assert len(files) > 2
    assert not any(INVALID_KEY in line for p in files.values() for line in file_lines(p))
    # Nothing has changed for the archive, so nothing is written again.
    await coord.async_remove_invalid_period(HEATER, None, None)
    with _clock(NOW + timedelta(days=70)):
        await coord.async_trim_hourly_log()
    assert month_files(coord) == files


async def test_mark_and_remove_leaves_nothing_behind(hass, installs):
    coord = installs.long
    before, log = _state(coord), _json(coord._hourly_log)
    for _ in range(2):
        answer = await coord.async_mark_invalid_period(HEATER, START, END, "loose clamp")
        assert answer["marked_hours"] == 36 * 24 + 1  # the clocks go back
        assert answer["marked_days"] == 36
        assert answer["house_model_leaves_period_out"] is True
        assert [p["note"] for p in answer["periods"]] == ["loose clamp"]
        marked = [e for e in coord._hourly_log if INVALID_KEY in e]
        assert len(marked) == 36 * 24 + 1
        assert marked[0]["timestamp"][:13] == "2026-10-15T00"
        assert marked[-1]["timestamp"][:13] == "2026-11-19T23"
        answer = await coord.async_remove_invalid_period(HEATER, None, None)
        assert (answer["marked_hours"], answer["periods"]) == (0, [])
        assert _json(coord._hourly_log) == log
        after = _state(coord)
        assert {k: v for k, v in after.items() if k != "last_updated"} == {
            k: v for k, v in before.items() if k != "last_updated"
        }


async def test_what_the_user_can_get_wrong(hass, installs, monkeypatch):
    monkeypatch.setattr(integration, "ServiceValidationError", LookupError)  # a mock here
    coord = installs.long

    async def call(handler, **data):
        return await _call(hass, coord, handler, {"unit_entity_id": HEATER, **data})

    for handler, data in (
        ("handle_mark_invalid_period", {"unit_entity_id": "sensor.unknown", "start": START}),
        ("handle_mark_invalid_period", {"start": END, "end": START}),
        ("handle_mark_invalid_period", {
            "start": START + timedelta(minutes=50), "end": START + timedelta(minutes=10),
        }),
        ("handle_remove_invalid_period", {}),
        ("handle_remove_invalid_period", {"start": END, "end": START}),
    ):
        with pytest.raises(LookupError):
            await call(handler, **data)
    assert coord._invalid_periods == []
    assert (await call("handle_mark_invalid_period", start=START, end=END, note="x"))["periods"]
    with pytest.raises(LookupError):  # reversed within one hour
        await call("handle_remove_invalid_period",
                   start=START + timedelta(minutes=50), end=START + timedelta(minutes=10))
    ended = await call("handle_remove_invalid_period", start=START + timedelta(days=1))
    assert ended["marked_hours"] == 24


async def test_a_marked_day_is_neither_the_record_nor_typical(hass, installs):
    coord = installs.long
    record = coord.statistics.get_max_historical_daily_kwh()
    temps = sorted(d["temp"] for d in coord._daily_history.values())

    def typical(temp):
        return coord.statistics.get_typical_day_consumption(temp)[0]

    before = {t: kwh for t in range(int(temps[0]), int(temps[-1])) if (kwh := typical(t))}
    for day, entry in coord._daily_history.items():
        if START.date().isoformat() <= day < END.date().isoformat():
            entry["kwh"] += 900.0
            entry["unit_breakdown"][HEATER] += 900.0
    assert coord.statistics.get_max_historical_daily_kwh() > 900.0
    assert any(typical(t) > 400.0 for t in before)
    await coord.async_mark_invalid_period(HEATER, START, END, None)
    assert coord.statistics.get_max_historical_daily_kwh() <= record
    after = [kwh for t in before if (kwh := typical(t))]
    assert after and max(after) <= record


# --- While the mark is open -------------------------------------------------


@pytest.mark.parametrize(("small_base", "house_learns"), [(1.0, False), (0.5, True)])
async def test_live_learning_leaves_a_marked_unit_out(hass, small_base, house_learns):
    import tests.test_missing_sensor_pause as pause

    coord = pause._coordinator(hass, small_base=small_base)
    coord._invalid_periods = ip.periods_from([
        {"entity_id": pause.SMALL, "start": pause.MIDNIGHT.isoformat(), "end": None},
    ])
    coord.refresh_invalid_periods()
    small = pause._per_unit_state(coord)[0][pause.SMALL]
    entry = await pause._hour(coord, 0, {pause.BIG: 8.0, pause.SMALL: 0.1})
    # Logged as it was metered; the record of who reported is not touched.
    assert entry["actual_kwh"] == 8.1
    assert entry["unit_breakdown"][pause.SMALL] == 0.1
    assert pause.SMALL in entry["units_reporting"]
    assert set(entry[INVALID_KEY]) == {pause.SMALL}
    assert coord._correlation_data_per_unit[pause.SMALL] == small
    assert coord._correlation_data_per_unit[pause.BIG]["0"]["normal"] != 10.0 - small_base
    assert entry["model_updated"] is house_learns

    # From the hour the mark ends, everything is learned again.
    coord._invalid_periods = ip.without(
        coord._invalid_periods, pause.SMALL, log_entry_instant(entry) + timedelta(hours=1), None
    )
    coord.refresh_invalid_periods()
    entry = await pause._hour(coord, 1, {pause.BIG: 8.0, pause.SMALL: 0.1})
    assert INVALID_KEY not in entry and entry["model_updated"] is True
    assert coord._correlation_data_per_unit[pause.SMALL] != small


@pytest.mark.parametrize("track_c", [False, True])
async def test_midnight_leaves_out_a_day_with_one_marked_hour(hass, monkeypatch, track_c):
    """Unlike a silent meter, a wrong one never delivers what it missed."""
    import tests.test_missing_sensor_pause as pause

    make = pause._coordinator

    def marked(*args, **kwargs):
        coord = make(*args, **kwargs)
        coord._invalid_periods = ip.periods_from([{
            "entity_id": pause.SMALL,
            "start": (pause.MIDNIGHT + timedelta(hours=8)).isoformat(),
            "end": (pause.MIDNIGHT + timedelta(hours=9)).isoformat(),
        }])
        coord.refresh_invalid_periods()
        return coord

    monkeypatch.setattr(pause, "_coordinator", marked)
    coord, seed = await pause._day(hass, set(), track_c=track_c)
    assert pause._learned(coord) == (10.0, 10.0)
    assert set(coord._daily_history[pause.DAY.isoformat()][INVALID_KEY]) == {pause.SMALL}
    result, retrained = await pause._retrained(coord, seed)
    assert retrained == (10.0, 10.0) and result["days_processed"] == 0
    assert result["marked_invalid"]["hours"] == 1


# --- Beside the other things that move hours and units -----------------------


@pytest.mark.parametrize("same_meter", [False, True])
async def test_a_new_meter_ends_an_open_mark_and_a_new_name_does_not(hass, installs, same_meter):
    coord, new = installs.long, "sensor.new_heater"
    coord.hass.config_entries.async_update_entry = lambda entry, data: None
    await coord.async_mark_invalid_period(HEATER, START, END, "first")
    await coord.async_mark_invalid_period(HEATER, NOW - timedelta(days=2), None, "second")
    coord._replace_sensor_in_state(HEATER, new, same_meter)
    assert [(p["entity_id"], p["note"]) for p in coord._invalid_periods] == [
        (new, "first"), (new, "second"),
    ]
    end = coord._invalid_periods[1]["end"]
    assert end is None if same_meter else end[:16] == "2026-12-30T09:00"
    marks = [e[INVALID_KEY] for e in coord._hourly_log if INVALID_KEY in e]
    marks += [d[INVALID_KEY] for d in coord._daily_history.values() if INVALID_KEY in d]
    assert marks and all(set(mark) == {new} for mark in marks)


async def test_saved_and_loaded(hass, installs):
    coord = installs.long
    await coord.async_mark_invalid_period(HEATER, START, None, "still wrong")
    log, history = _json(coord._hourly_log), _json(coord._daily_history)
    stored = coord.saved[-1]
    # What follows from the marks is worked out again, not believed.
    for entry in (*stored["hourly_log"], *stored["daily_history"].values()):
        entry.pop(INVALID_KEY, None)
    stored["hourly_log"][0][INVALID_KEY] = {"sensor.stale": 1.0}

    async def load():
        return stored

    coord._invalid_periods = []
    coord.storage._store.async_load = load
    await coord.storage.async_load_data()
    assert [p["note"] for p in coord._invalid_periods] == ["still wrong"]
    assert _json(coord._hourly_log) == log
    assert {d: e.get(INVALID_KEY) for d, e in coord._daily_history.items()} == {
        d: e.get(INVALID_KEY) for d, e in history.items()
    }


async def test_diagnostics_name_no_unit_and_leave_the_note_out(hass, installs):
    from custom_components.heating_analytics.config_entry_diagnostics import (
        async_get_config_entry_diagnostics,
    )
    from custom_components.heating_analytics.const import DOMAIN

    coord = installs.long
    await coord.async_mark_invalid_period(HEATER, START, None, "at Grandma's")
    hass.data = {DOMAIN: {coord.entry.entry_id: coord}}
    result = await async_get_config_entry_diagnostics(hass, coord.entry)
    assert [(p["unit"], p["end"]) for p in result["invalid_periods"]] == [("unit_0", None)]
    assert "Grandma" not in str(result)


IMPORTED = [
    (datetime(2026, 10, 14, tzinfo=OSLO), 2.0), (datetime(2026, 10, 16, tzinfo=OSLO), 99.0),
]


@pytest.mark.parametrize("daily", [False, True])
async def test_an_import_does_not_teach_the_house_the_marked_hours(hass, installs, tmp_path, daily):
    """The file holds the same wrong readings; they are imported as metered."""
    from tests.test_archive_import_backup import _import

    learned = []
    for days in (IMPORTED, IMPORTED[:1]):
        coord = installs.long
        coord.storage._validate_external_path = str
        coord.daily_learning_mode = daily
        coord._correlation_data.clear()
        coord._learned_u_coefficient = None
        coord._invalid_periods = ip.with_mark([], HEATER, START, END, None)
        dates = {start.date().isoformat() for start, _kwh in IMPORTED}
        coord._hourly_log = [e for e in coord._hourly_log if e["timestamp"][:10] not in dates]
        coord.refresh_invalid_periods()
        rows = [
            {"timestamp": (start + timedelta(hours=h)).isoformat(), "temp": 5.0, "actual_kwh": kwh}
            for start, kwh in days for h in range(24)
        ]
        await _import(coord, tmp_path / "in.csv", rows, update_model=True)
        assert sum(e["actual_kwh"] == 99.0 for e in coord._hourly_log) == 24 * (len(days) - 1)
        assert all(INVALID_KEY in e for e in coord._hourly_log if e["actual_kwh"] == 99.0)
        learned.append((_json(coord._correlation_data), coord._learned_u_coefficient))
    assert learned[0] == learned[1] and any(learned[0])


@pytest.mark.parametrize("knows_marks", [True, False])
async def test_restored_from_a_backup(hass, installs, tmp_path, knows_marks):
    from tests.test_archive_import_backup import _backup

    coord = installs.long
    coord.storage._validate_external_path = str
    await coord.async_mark_invalid_period(HEATER, START, END, "in the backup")
    path = tmp_path / "backup.json"
    content = await _backup(coord, path)
    if not knows_marks:  # made by an older version, which has no opinion
        del content["invalid_periods"]
        for entry in (*content["hourly_log"], *content["daily_history"].values()):
            entry.pop(INVALID_KEY, None)
        path.write_text(json.dumps(content))
    await coord.async_remove_invalid_period(HEATER, None, None)
    await coord.async_mark_invalid_period(AC, START, END, "made since")
    await coord.async_restore_data(str(path))
    note, unit = ("in the backup", HEATER) if knows_marks else ("made since", AC)
    assert [(p["note"], p["entity_id"]) for p in coord._invalid_periods] == [(note, unit)]
    assert {tuple(e[INVALID_KEY]) for e in coord._hourly_log if INVALID_KEY in e} == {(unit,)}
    assert {tuple(d[INVALID_KEY]) for d in coord._daily_history.values() if INVALID_KEY in d} == {(unit,)}
