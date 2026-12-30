"""Services that look back further than the live log read the archive (#1167).

Every one of them must answer exactly as on an installation that keeps the
same hours in the live log, and nothing but the live log may be saved.
"""
from __future__ import annotations

import ast
import asyncio
import math
import pathlib
import random
import re
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import patch

import orjson
import pytest
import yaml

import custom_components.heating_analytics as integration
from custom_components.heating_analytics import balance_point
from custom_components.heating_analytics.const import CONF_EXPERIMENTAL_4D_PRIMARY
from custom_components.heating_analytics.helpers import (
    generate_exponential_kernel, inertia_temperatures,
)
from custom_components.heating_analytics.solar import SolarCalculator
from tests.archive_helpers import OSLO, make_coordinator, make_log, month_files
from tests.test_storage_backup_round_trip import AC, HEATER, TANK

PACKAGE = pathlib.Path(integration.__file__).parent
NOW = datetime(2026, 12, 30, 8, 20, tzinfo=OSLO)
DAYS = 118  # the live log starts on 1 October: 90 days
LOCATION = SimpleNamespace(latitude=59.9, longitude=10.7, elevation=20)


# --- A house ----------------------------------------------------------------

def _house_log(days: int = DAYS, now: datetime = NOW) -> list[dict]:
    """Hours of a house whose behaviour changes: older hours cost less.

    A fit on the newest hours alone therefore gives another answer than one
    that also reads the archive.
    """
    rng = random.Random(5)
    solar = SolarCalculator(SimpleNamespace(hass=SimpleNamespace(config=LOCATION)))
    end = now.astimezone(timezone.utc).replace(minute=0, second=0, microsecond=0)
    log, cloud, wind = [], 50.0, 3.0
    for back in range(days * 24, 0, -1):
        start = (end - timedelta(hours=back)).astimezone(OSLO)
        cloud = min(100.0, max(0.0, cloud + rng.gauss(0, 18)))
        wind = min(16.0, max(0.0, wind + rng.gauss(0, 1.2)))
        elev, az = solar.get_approx_sun_pos(start + timedelta(minutes=30))
        vector = solar.calculate_solar_vector(elev, az, cloud)
        season = math.cos(2 * math.pi * (start.timetuple().tm_yday - 200) / 365)
        sky = 1 - 0.75 * (cloud / 100) ** 3.4
        up = max(0.0, math.sin(math.radians(max(0.0, elev))))
        log.append({
            "timestamp": start.isoformat(), "hour": start.hour,
            "temp": round(7 + 11 * season + 4 * up * sky + rng.gauss(0, 1.5), 1),
            "effective_wind": round(wind, 2),
            "wind_bucket": "high_wind" if wind >= 8 else "normal",
            "cloud_coverage": round(cloud, 1), "correction_percent": 100.0,
            "dni": round(850 * sky ** 2 * min(1.0, 3 * up), 1) if elev > 0 else 0.0,
            "dhi": round(60 + 200 * up, 1) if elev > 0 else 0.0,
            "solar_factor": round(math.hypot(*vector), 3),
            "solar_vector_s": round(vector[0], 3), "solar_vector_e": round(vector[1], 3),
            "solar_vector_w": round(vector[2], 3),
            "elev": elev, "age": back / 24 / days,
        })
    weights = generate_exponential_kernel(tau=4.0, window_hours=20)
    for entry, inertia in zip(log, inertia_temperatures(log, weights, 4.0)):
        _add_energy(entry, inertia, rng)
    return log


def _add_energy(entry: dict, inertia: float, rng: random.Random) -> None:
    age, elev = entry.pop("age"), entry.pop("elev")
    cooling = inertia > 17
    windy = 1 + 0.03 * max(0.0, entry["effective_wind"] - (5 if age > 0.5 else 9))
    cold = max(0.0, 17 - inertia)
    bases = {HEATER: 0.2 + 0.07 * (1.3 - 0.6 * age) * cold * windy, AC: 0.1 + 0.03 * cold}
    if cooling:
        bases = {HEATER: 0.05, AC: 0.1 + 0.05 * (inertia - 17)}
    # A hill in the west hides the low sun from the heater's windows.
    west = 0.0 if elev < 8 else entry["solar_vector_w"]
    sun = (0.9 - 0.5 * age) * entry["solar_vector_s"] + 0.3 * entry["solar_vector_e"] + 1.2 * west
    aux = age < 0.9 and rng.random() < 0.04
    units = {
        HEATER: max(0.0, bases[HEATER] - sun) * (0.6 if aux else 1) * rng.uniform(0.95, 1.05),
        AC: max(0.0, bases[AC] + (sun if cooling else -sun) / 3) * rng.uniform(0.95, 1.05),
        TANK: 0.0 if entry["hour"] % 6 else 0.3,
    }
    units = {eid: round(kwh, 3) for eid, kwh in units.items()}
    entry.update({
        "inertia_temp": round(inertia, 2), "temp_key": str(round(inertia)),
        "tdd": round(abs(17 - inertia) / 24, 3), "bp_at_log_time": 17.0,
        "actual_kwh": round(sum(units.values()), 3),
        "expected_kwh": round(sum(bases.values()) + 0.05, 3),
        "unit_breakdown": {eid: kwh for eid, kwh in units.items() if kwh > 0},
        "units_reporting": sorted(units),
        "unit_expected_base": {**{e: round(b, 3) for e, b in bases.items()}, TANK: 0.05},
        "unit_expected_breakdown": {
            HEATER: round(max(0.0, bases[HEATER] - sun / 2), 3), AC: round(bases[AC], 3), TANK: 0.05,
        },
        "unit_modes": {**({AC: "cooling"} if cooling else {}), TANK: "dhw"},
        "auxiliary_active": aux, "aux_impact_kwh": 0.0,
        "solar_impact_kwh": round(sun, 3), "solar_impact_raw_kwh": round(sun, 3),
        "solar_normalization_delta": round(-sun if cooling else sun, 4),
        "solar_wasted_kwh": 0.0, "solar_heating_wasted_kwh": 0.0,
        "learning_status": "active", "model_updated": True,
    })


def _copy(value):
    """A deep copy, a few times faster than ``copy.deepcopy``."""
    return orjson.loads(orjson.dumps(value))


def _teach(coord) -> None:
    """A model to compare the hours with."""
    unit = coord._correlation_data_per_unit
    for temp in range(-25, 32):
        cold = max(0, 17 - temp)
        house = 0.35 + 0.1 * cold + 0.05 * max(0, temp - 17)
        coord._correlation_data[str(temp)] = {
            "normal": house, "high_wind": house * 1.1, "extreme_wind": house * 1.2,
        }
        for eid, base, slope in ((HEATER, 0.2, 0.07), (AC, 0.1, 0.03)):
            kwh = base + slope * cold
            unit.setdefault(eid, {})[str(temp)] = {
                "normal": kwh, "high_wind": kwh * 1.05, "extreme_wind": kwh * 1.1,
                "cooling": 0.1 + 0.05 * max(0, temp - 17),
            }
            coord._observation_counts.setdefault(eid, {})[str(temp)] = {"normal": 40, "cooling": 40}
    regime = {"s": 0.5, "e": 0.3, "w": 0.8, "learned": True}
    irradiance = {"s": 0.0006, "e": 0.0004, "w": 0.001, "diffuse": 0.0002, "learned": True}
    for eid in (HEATER, AC):
        coord._solar_coefficients_per_unit[eid] = {"heating": dict(regime), "cooling": dict(regime)}
        coord._solar_coefficients_4d_per_unit[eid] = {
            "heating": dict(irradiance), "cooling": dict(irradiance),
        }


def _clock(now: datetime = NOW):
    """The ``dt_util`` mock every module shares, at one point in time."""
    return patch.multiple(
        "custom_components.heating_analytics.coordinator.dt_util",
        now=lambda: now, utcnow=lambda: now.astimezone(timezone.utc),
        parse_datetime=datetime.fromisoformat,  # the mock's own is slow
    )


_HISTORY: dict = {}


@pytest.fixture(scope="module")
def house():
    return _house_log()


@pytest.fixture
def installs(hass, tmp_path, house):
    """The same history three ways: ``long`` keeps every hour in the live
    log, ``archive`` has the Archive choice, ``short`` only the live hours of
    ``archive`` and no files."""
    hass.config.latitude, hass.config.longitude = LOCATION.latitude, LOCATION.longitude
    hass.config.elevation = LOCATION.elevation

    def make(log, **choice):
        coord = make_coordinator(hass, tmp_path, _copy(log), **choice)
        coord.entry.data[CONF_EXPERIMENTAL_4D_PRIMARY] = False
        _teach(coord)
        coord.async_set_updated_data = lambda data: None
        coord.saved = []

        async def save(payload):
            coord.saved.append(orjson.loads(orjson.dumps(payload, option=orjson.OPT_NON_STR_KEYS)))

        coord.storage._store.async_save = save
        return coord

    with _clock():
        long = make(house, archive=None, retention=365)
        archive = make(house)
        if not _HISTORY:  # the same for every test
            long._backfill_daily_from_hourly()
            _HISTORY.update(long._daily_history)
        long._daily_history, archive._daily_history = _copy(_HISTORY), _copy(_HISTORY)
        asyncio.run(archive.async_trim_hourly_log())
        short = make(archive._hourly_log, archive=None, retention=365)
        short._daily_history = _copy(_HISTORY)
        assert len(archive._hourly_log) < len(house) - 25 * 24
        assert month_files(archive)
        yield SimpleNamespace(long=long, archive=archive, short=short)


async def _call(hass, coord, handler: str, data: dict):
    """The service's answer, through its real handler."""
    with patch.object(integration, "_get_target_coordinator", return_value=coord):
        answer = await getattr(integration, handler)(hass, SimpleNamespace(data=data))
    return answer if answer is not None else coord.data["last_comparison"]


def _json(value) -> dict:
    return orjson.loads(orjson.dumps(value, option=orjson.OPT_NON_STR_KEYS))


def _state(coord) -> dict:
    """Everything that is saved, except the log itself."""
    return {k: v for k, v in _json(coord.storage._build_payload()).items() if k != "hourly_log"}


# --- Same answer as with the hours in the live log --------------------------

# (handler, call data, the answer shows that something was computed, saves)
SERVICES = {
    "retrain dry run": (
        "handle_retrain_from_history", {"dry_run": True},
        lambda r: r["status"] == "completed" and r["diff"]["global_base"]["changed"] > 20, False,
    ),
    "retrain": (
        "handle_retrain_from_history", {"reset_first": True},
        lambda r: r["learning_count"] > 1500 and r["solar_replay_updates"] > 100, True,
    ),
    "retrain, daily learning": (
        "handle_retrain_from_history", {"days_back": 112},
        lambda r: r["mode"] == "strategy_dispatch" and r["days_processed"] > 100, True,
    ),
    "retrain unit": (
        "handle_retrain_unit_from_history", {"unit_entity_id": HEATER, "reset_first": True},
        lambda r: r["status"] == "ok" and r["buckets_modified"] > 20, True,
    ),
    "reset solar": (
        "handle_reset_solar_learning", {"replay_from_history": True},
        lambda r: r["solar_replay_diagnostics"]["updates"] > 100, True,
    ),
    "batch fit": (
        "handle_batch_fit_solar", {"days_back": 112}, lambda r: r["applied_count"] >= 2, True,
    ),
    "batch fit 4D": (
        "handle_batch_fit_solar_4d", {"days_back": 112}, lambda r: r["applied_count"] >= 2, True,
    ),
    "obstruction": (
        "handle_fit_solar_obstruction", {"days_back": 112},
        lambda r: r["per_entity"][HEATER]["s"]["n_samples"] > 100, False,
    ),
    "implied coefficient": (
        "handle_apply_implied_coefficient", {"unit_entity_id": HEATER, "days_back": 112},
        lambda r: r["status"] == "ok" and r["applied_3d"] and r["applied_4d"], True,
    ),
    "inertia": (
        "handle_calibrate_inertia", {"days": 100}, lambda r: r["recommended_tau"], False,
    ),
    "wind": (
        "handle_calibrate_wind_thresholds", {"days": 112},
        lambda r: r["pure_hours_found"] > 1000 and r["recommended_high"], False,
    ),
    "unit thresholds": (
        "handle_calibrate_unit_thresholds", {"days": 112},
        lambda r: set(r["updated"]) == {HEATER, AC}, True,
    ),
    "diagnose model": (
        "handle_diagnose_model", {"days": 112},
        lambda r: r["summary"]["data_window"]["hours_analyzed"] > 2500, False,
    ),
    "diagnose solar": (
        "handle_diagnose_solar", {"days": 112, "apply_battery_decay": True},
        lambda r: r["per_unit"][HEATER]["qualifying_hours"] > 100, False,
    ),
    "compare periods": (
        "handle_compare_periods",
        {
            "period_1_start": date(2026, 9, 7), "period_1_end": date(2026, 9, 27),
            "period_2_start": date(2026, 11, 2), "period_2_end": date(2026, 11, 29),
        },
        lambda r: r["period_1"]["modeled_kwh"] > 50 and r["period_1"]["actual_kwh"], False,
    ),
}


@pytest.mark.parametrize("name", SERVICES)
async def test_same_answer_as_from_a_long_live_log(hass, installs, name):
    handler, data, computed, saves = SERVICES[name]
    answers, states = {}, {}
    for which, coord in vars(installs).items():
        if name == "retrain, daily learning":
            coord.daily_learning_mode = True
        live = list(coord._hourly_log)
        before = _state(coord)
        answers[which] = _json(await _call(hass, coord, handler, data))
        states[which] = _state(coord)

        assert coord._hourly_log == live
        assert bool(coord.saved) == saves
        for payload in coord.saved:
            assert payload["hourly_log"] == live
        if saves:
            assert states[which] != before
    assert computed(answers["long"]), answers["long"]
    assert answers["archive"] == answers["long"]
    assert states["archive"] == states["long"]
    # Otherwise the archive made no difference and the test shows nothing.
    assert answers["short"] != answers["long"]


async def test_balance_point_reads_the_archive_for_its_impact(hass, installs):
    """The fit reads the daily history; the hours only say what a change
    would reclassify."""
    impacts = []

    def impact(coord, snapshot):
        return balance_point._impact(snapshot["hourly_log"], "2026-01-01", 17.0, 14.0)

    with patch.object(balance_point, "calibrate_balance_point", impact):
        for coord in vars(installs).values():
            impacts.append(await _call(hass, coord, "handle_calibrate_balance_point", {}))
    long, archive, short = impacts
    assert archive == long
    assert short != long


async def test_a_year_is_the_same_hours_as_365_days_live(hass, tmp_path):
    log = make_log(400, NOW)
    with _clock():
        coord = make_coordinator(hass, tmp_path, _copy(log))
        await coord.async_trim_hourly_log()
        for days_back in (None, 30, 360, 365):
            seen = await coord.async_on_full_log(lambda: list(coord._hourly_log), days_back)
            assert seen == log[-365 * 24:]


# --- While a service reads --------------------------------------------------

def _slow_reading(coord, while_reading):
    """Let ``while_reading()`` run after the files are read, before ``func``."""
    real = coord._archive.async_read

    async def read(first_month=None):
        archived = await real(first_month)
        await while_reading()
        return archived

    return patch.object(coord._archive, "async_read", read)


async def test_hour_logged_and_saved_while_reading(installs, house):
    coord = installs.archive
    extra = {**house[-1], "timestamp": NOW.replace(minute=0).isoformat(), "hour": NOW.hour}

    async def hour_boundary():
        coord._hourly_log.append(extra)
        await coord._async_save_data(force=True)

    with _slow_reading(coord, hour_boundary):
        seen = await coord.async_on_full_log(lambda: list(coord._hourly_log))

    assert seen == [*house, extra]
    assert [e["timestamp"] for e in coord.saved[0]["hourly_log"]] == [
        e["timestamp"] for e in coord._hourly_log
    ]


async def test_month_archived_while_reading_is_not_lost(installs, house):
    """The files were listed before the month was there, and the live log no
    longer has it: it waits for the service."""
    coord = installs.archive
    moves = []

    async def month_is_over():
        with _clock(datetime(2027, 1, 30, 8, 20, tzinfo=OSLO)):
            moves.append(asyncio.create_task(coord.async_trim_hourly_log()))
            await asyncio.wait(moves, timeout=0.3)

    with _slow_reading(coord, month_is_over):
        seen = await coord.async_on_full_log(lambda: list(coord._hourly_log))
    await moves[0]
    assert len(seen) == len(house)
    assert seen == house


async def test_no_hour_is_learned_between_solar_reset_and_replay(installs):
    coord = installs.archive
    seen = []

    async def look():
        seen.append(bool(coord._solar_coefficients_per_unit))

    with _slow_reading(coord, look):
        await coord.async_reset_solar_learning_data(replay_from_history=True)
    assert seen == [True]


# --- Without the choice -----------------------------------------------------

@pytest.mark.parametrize("archive", [None, False])
def test_without_the_choice_func_is_called_at_once(hass, tmp_path, archive):
    """No suspension point: what was one step on the event loop still is."""
    coord = make_coordinator(hass, tmp_path, make_log(2), archive=archive)
    live = coord._hourly_log
    with pytest.raises(StopIteration) as done:
        coord.async_on_full_log(lambda: coord._hourly_log, 300).send(None)
    assert done.value.value is live


@pytest.mark.parametrize("name", ["retrain", "reset solar", "diagnose model"])
def test_services_do_not_yield_without_the_choice(hass, installs, name):
    handler, data, _computed, _saves = SERVICES[name]
    with pytest.raises(StopIteration):
        _call(hass, installs.short, handler, data).send(None)


async def test_plain_solar_reset_does_not_read_the_archive(installs):
    async def fail():
        raise AssertionError("read the archive")

    with _slow_reading(installs.archive, fail):
        await installs.archive.async_reset_solar_learning_data()
    assert installs.archive._solar_coefficients_per_unit == {}


# --- Limits -----------------------------------------------------------------

def test_form_and_schema_allow_the_same_number_of_days():
    source = (PACKAGE / "__init__.py").read_text()
    form = yaml.safe_load((PACKAGE / "services.yaml").read_text())
    names = dict(re.findall(r'^SERVICE_(\w+) = "(\w+)"', source, re.M))
    names |= dict(re.findall(
        r'^SERVICE_(\w+) = "(\w+)"', (PACKAGE / "const.py").read_text(), re.M
    ))
    schemas = dict(re.findall(r"^    \(SERVICE_(\w+), \w+, (\w+),", source, re.M))
    checked = {}
    for constant, schema in schemas.items():
        body = re.search(rf"^{schema} = vol.Schema\(\{{(.*?)^\}}\)", source, re.M | re.S)[1]
        for field, low, high in re.findall(
            r'"(days|days_back)".*?vol\.Range\(min=(\d+), max=(\d+)\)', body, re.S
        ):
            fields = form[names[constant]]["fields"]
            if field not in fields:
                fields = fields["more_options"]["fields"]
            number = fields[field]["selector"]["number"]
            assert (number["min"], number["max"]) == (int(low), int(high)), names[constant]
            checked[names[constant]] = int(high)
    assert {n for n, high in checked.items() if high != 730} == {
        # Days ahead; the noise floor of a running unit; blocks Home
        # Assistant for seconds and says little more from two years.
        "get_forecast", "calibrate_unit_thresholds", "diagnose_solar",
    }
    assert len(checked) == 13


# --- Every reader of the log ------------------------------------------------

SERVICE = "called by a service, inside async_on_full_log"
OWNER = "adds, removes or renames live hours"
STORED = "loads, saves, imports or exports the log"
TODAY = "the current day, or the hour just closed"

READERS = {
    "__init__.py": {
        "handle_batch_fit_solar_4d": SERVICE,
        "_fit_solar_obstruction": SERVICE,
    },
    "balance_point.py": {"model_snapshot": SERVICE},
    "config_entry_diagnostics.py": {"_hourly_log": "describes the live log"},
    "coordinator.py": {
        "__init__": OWNER,
        "async_trim_hourly_log": OWNER,
        "_async_archive_old_months": OWNER,
        "_async_fill_log_from_archive": OWNER,
        "_async_move_to_archive": OWNER,
        "async_on_full_log": OWNER,
        "_replace_sensor_in_state": OWNER,
        "_reset_solar_learning": SERVICE,
        "async_batch_fit_solar": SERVICE,
        "async_apply_implied_coefficient": SERVICE,
        "_entries_on_current_axis": SERVICE,
        "_get_recent_log_temps": "one inertia kernel, at most 168 hours",
        "count_hours": SERVICE,
        "_guest_share_kwh": "share of similar hours; as on a 90-day log",
        "_calculate_daily_wind_penalty": TODAY,
        "_update_daily_budgets": TODAY,
        "_update_accumulated_impacts": TODAY,
        "calculate_unit_rolling_power_watts": TODAY,
        "get_model_state": "hands out the reference",
    },
    "daily_processor.py": {
        "per_unit_replay_context": SERVICE,
        "backfill_from_hourly": "older days were summarised while they were live",
        "process": TODAY,
    },
    "diagnostics.py": {
        "diagnose_model": SERVICE,
        "_day_logs_on_current_axis": SERVICE,
        "diagnose_solar": SERVICE,
        "_compute_dni_dhi_source_mix": SERVICE,
        "_compute_dni_dhi_outage": "daylight hours of the last days",
        "_compute_ghi_signal_agreement": SERVICE,
        "_compute_dni_dhi_shadow_report": SERVICE,
        "_compute_base_model_4d_shadow_report": SERVICE,
        "_compute_total_power_4d_divergence_report": SERVICE,
        "_compute_shoulder_saturation_blast_radius": SERVICE,
        "calibrate_per_unit_min_base_thresholds": SERVICE + "; 30 days at startup",
    },
    "forecast.py": {
        "_update_stable_tdd_today": TODAY,
        "calculate_plan_revision_impact": TODAY,
        "calculate_load_trend": TODAY,
        "backfill_history_from_logs": "at startup, when the forecast history is missing",
        "log_accuracy": TODAY,
    },
    "helpers.py": {"log_first_reported": SERVICE},
    "hourly_processor.py": {"process": OWNER},
    "invalid_periods.py": {"refresh": "marks what is live; archived hours are marked when read"},
    "learning.py": {"replay_per_unit_models": SERVICE},
    "repairs.py": {
        "_check_lost_sensor": "back to the last report, 24 hours are enough",
        "async_check_off_units": "3 days",
    },
    "retrain.py": {"_first_reported_or_none": SERVICE, "_window_entries": SERVICE},
    "sensor.py": {"extra_state_attributes": TODAY},
    "statistics.py": {
        "_calculate_total_power_3d": "the last 3 hours",
        "calculate_temp_stats": "the current month",
        "update_daily_savings_cache": TODAY,
        "_calculate_pure_model_today": TODAY,
        "_get_processed_logs": TODAY,
        "_get_daily_log_map": SERVICE + " in compare_periods; last-year sensors use the daily history",
        "inertia_snapshot": SERVICE,
        "calibrate_wind_thresholds": SERVICE,
    },
    "storage.py": {
        "async_load_data": STORED,
        "_build_payload": STORED,
        "async_restore_data": STORED,
        "_async_export_csv": STORED,
        "_process_csv": STORED,
        "_merge_imported": STORED,
        "_async_merge_with_archive": STORED,
    },
}

_LOG_NAMES = {"_hourly_log", "hourly_log"}


def _readers(tree: ast.AST) -> set[str]:
    """Functions that touch ``x._hourly_log`` / ``x.hourly_log`` directly."""
    found = set()

    def walk(node, function):
        for child in ast.iter_child_nodes(node):
            inside = child.name if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) else function
            by_name = (
                isinstance(child, ast.Call)
                and getattr(child.func, "id", None) in ("getattr", "setattr")
                and any(getattr(arg, "value", None) in _LOG_NAMES for arg in child.args[1:2])
            )
            if by_name or (isinstance(child, ast.Attribute) and child.attr in _LOG_NAMES):
                found.add(inside or "module level")
            walk(child, inside)

    walk(tree, None)
    return found


def test_every_reader_of_the_log_is_known():
    for path in sorted(PACKAGE.rglob("*.py")):
        name = path.relative_to(PACKAGE).as_posix()
        readers, known = _readers(ast.parse(path.read_text())), set(READERS.get(name, {}))
        assert not readers - known, (
            f"{name}: {sorted(readers - known)} reads the hourly log directly. With the "
            "Archive choice it holds only the last 90-121 days. A service that looks back "
            "more than 90 days must do it through coordinator.async_on_full_log. If this "
            "reader does, or needs less, add it to READERS here with the reason."
        )
        assert not known - readers, f"{name}: {sorted(known - readers)} no longer read it; remove"


def test_the_guard_sees_every_way_to_read_the_log():
    code = """
def a(c): return c._hourly_log
async def b(c):
    return lambda: c.model.hourly_log[-1]
def c(c): return getattr(c, "_hourly_log", None)
def d(hourly_log): return hourly_log
"""
    assert _readers(ast.parse(code)) == {"a", "b", "c"}
