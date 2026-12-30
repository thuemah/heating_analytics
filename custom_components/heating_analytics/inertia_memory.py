"""Does the house have a second, slower thermal memory?  Measurement only.

The model keys every bucket on one inertia temperature with one time
constant.  A house with a light, fast part (air, floor surface, the heat
pump's own control) and a heavy, slow one (structure) remembers yesterday as
well.  A search for *one* time constant cannot show that: a longer memory
alone makes the fit worse, so the search settles on the fast part.

:func:`measure_second_memory` fits the building's hourly heating energy on
two inertia temperatures at once and reports the share of the temperature
response that belongs to the slow one.  Nothing reads the result; it is
returned by ``calibrate_inertia`` for the user to look at.

Model, ordinary least squares over dark, clean, cold hours::

    kWh_h = level(28-day block) + level(local hour of day)
            + c1 · wind + c2 · T_ref² + b_fast · T_fast + b_slow · T_slow

    slow share = b_slow / (b_fast + b_slow)

Why each term is there:

* **Hour-of-day levels.**  A slow average hardly moves within a day, the fast
  one follows it.  Habits and night setback, which also follow the clock,
  would otherwise change ``b_fast`` alone and leave the difference to the
  slow term.
* **28-day levels.**  Season, a unit switched on or off and anything else
  that drifts slowly look like a long memory.  Only differences within four
  weeks count.
* **T_ref²** (a 3-hour inertia temperature).  A heat pump's consumption curves
  with the temperature; unmodelled, the curve leaks into either term.

The uncertainty of ``b_slow`` is clustered on ISO weeks, because what the
model misses (visitors, a changed setpoint) lasts for days: hour by hour it
would look about four times more certain than it is.

Every pair of time constants is judged on the **same** hours, and so is the
best single time constant.  ``held_out`` repeats the whole choice — time
constants included — on four fifths of the weeks and predicts the last fifth.

Not separable from a slow memory, by any fit on this data: people who turn
up the heat after a cold spell, and other weather that follows the
temperature (ground, humidity).
"""
from __future__ import annotations

import math
from datetime import datetime

from .const import (
    INERTIA_MEMORY_BLOCK_DAYS,
    INERTIA_MEMORY_FAST_TAUS,
    INERTIA_MEMORY_FOLDS,
    INERTIA_MEMORY_MIN_COVERAGE,
    INERTIA_MEMORY_MIN_DAY_HOURS,
    INERTIA_MEMORY_MIN_HOURS,
    INERTIA_MEMORY_MIN_SHARE,
    INERTIA_MEMORY_MIN_T,
    INERTIA_MEMORY_MIN_WEEK_DAYS,
    INERTIA_MEMORY_MIN_WEEKS,
    INERTIA_MEMORY_REFERENCE_TAU,
    INERTIA_MEMORY_SLOW_TAUS,
    MODE_COOLING,
    MODES_EXCLUDED_FROM_GLOBAL_LEARNING,
    THERMAL_REGIME_DOMINANCE_SHARE,
)
from .helpers import finite_float, generate_exponential_kernel, weighted_inertia

_WINDOW = 168
_TAUS = tuple(sorted(
    {*INERTIA_MEMORY_FAST_TAUS, *INERTIA_MEMORY_SLOW_TAUS, INERTIA_MEMORY_REFERENCE_TAU}
))
_PAIRS = tuple(
    (fast, slow)
    for fast in INERTIA_MEMORY_FAST_TAUS
    for slow in INERTIA_MEMORY_SLOW_TAUS
    if slow >= 4 * fast
)
# 95 % chi-square(1) quantile, for the interval of the slow time constant.
_CHI2_1_95 = 3.841


def heating_energy(entry: dict) -> float | None:
    """The hour's energy that answers to the weather, or ``None``.

    Off, hot water and guest units are left out, as in global learning.  An
    hour that is not mainly heating is no evidence: cooling answers to the
    temperature the other way.
    """
    total = finite_float(entry.get("actual_kwh"))
    if total is None:
        return None
    modes = entry.get("unit_modes") or {}
    cooling = 0.0
    for unit, kwh in (entry.get("unit_breakdown") or {}).items():
        mode = modes.get(unit)
        if mode in MODES_EXCLUDED_FROM_GLOBAL_LEARNING:
            total -= kwh
        elif mode == MODE_COOLING:
            cooling += kwh
    if total <= 0.0 or cooling > (1.0 - THERMAL_REGIME_DOMINANCE_SHARE) * total:
        return None
    return total


def _rows(hours: list[tuple[int, datetime, dict]], temps: list, balance_point: float) -> list:
    """``(week, block, day, hour, features, kwh)`` per usable hour.

    ``features`` are wind, the squared reference temperature and one inertia
    temperature per time constant in ``_TAUS``.
    """
    kernels = {
        tau: generate_exponential_kernel(tau, min(5 * tau, _WINDOW)) for tau in _TAUS
    }
    rows = []
    for slot, local, entry in hours:
        temp = temps[slot]
        # Two degrees below the balance point the response is a straight
        # line, so the two temperatures simply add.
        if slot < _WINDOW - 1 or temp is None or temp > balance_point - 2.0:
            continue
        kwh = heating_energy(entry)
        if kwh is None:
            continue
        window = temps[slot - _WINDOW + 1 : slot + 1]
        # One set of hours for every time constant.
        if sum(t is not None for t in window) < INERTIA_MEMORY_MIN_COVERAGE * _WINDOW:
            continue
        inertia = [
            weighted_inertia(window[-len(kernels[tau]):], kernels[tau]) for tau in _TAUS
        ]
        if any(t is None for t in inertia):
            continue
        day = local.toordinal()
        reference = inertia[_TAUS.index(INERTIA_MEMORY_REFERENCE_TAU)]
        wind = finite_float(entry.get("effective_wind")) or 0.0
        rows.append((
            (day - 1) // 7, day // INERTIA_MEMORY_BLOCK_DAYS, day, local.hour,
            [wind, reference * reference / 100.0, *inertia], kwh,
        ))
    return rows


class _Fit:
    """Least squares on some of the rows, levels and covariates swept out.

    What is left are the inertia temperatures and the energy as deviations
    from everything the covariates explain, so each choice of time constants
    is a one- or two-by-two solve.
    """

    _N_COVARIATES = 2

    def __init__(self, rows: list) -> None:
        blocks = sorted({r[1] for r in rows})
        clock = sorted({r[3] for r in rows})[1:]  # the first hour is the reference
        self._block = {b: i for i, b in enumerate(blocks)}
        self._clock = {h: len(blocks) + i for i, h in enumerate(clock)}
        self._base = len(blocks) + len(clock)
        swept = self._swept = self._base + self._N_COVARIATES
        size = swept + len(_TAUS) + 1
        gram = [[0.0] * size for _ in range(size)]
        for row in rows:
            vector = self._vector(row)
            for a, (i, x) in enumerate(vector):
                line = gram[i]
                for j, z in vector[a:]:
                    line[j] += x * z
        for i in range(size):
            for j in range(i):
                gram[i][j] = gram[j][i]
        # Gauss-Jordan on the levels and covariates.
        for p in range(swept):
            pivot = gram[p][p]
            if pivot < 1e-9:
                gram[p] = [0.0] * size
                continue
            line = gram[p] = [v / pivot for v in gram[p]]
            for i in range(size):
                factor = gram[i][p]
                if i != p and factor:
                    target = gram[i]
                    for j in range(p, size):
                        target[j] -= factor * line[j]
        self._levels = [line[swept:] for line in gram[:swept]]
        self.cross = [line[swept:] for line in gram[swept:]]

    def _vector(self, row) -> list[tuple[int, float]]:
        _, block, _, hour, features, kwh = row
        out = [(self._block[block], 1.0)]
        if hour in self._clock:
            out.append((self._clock[hour], 1.0))
        out.extend((self._base + i, x) for i, x in enumerate(features))
        out.append((self._base + len(features), kwh))
        return out

    def knows(self, row) -> bool:
        """Whether the row's 28-day level was fitted."""
        return row[1] in self._block

    def deviations(self, row) -> list[float]:
        """The row's inertia temperatures and energy, covariates removed."""
        swept = self._swept
        vector = self._vector(row)
        out = [x for i, x in vector if i >= swept]
        for i, x in vector:
            if i < swept:
                for j, level in enumerate(self._levels[i]):
                    out[j] -= x * level
        return out

    def best_single(self) -> tuple[int, float]:
        """``(index, slope)`` of the best single time constant."""
        c = self.cross
        fits = [
            (c[i][-1] ** 2 / c[i][i], i) for i in range(len(_TAUS)) if c[i][i] > 1e-9
        ]
        index = max(fits)[1] if fits else 0
        return index, c[index][-1] / c[index][index] if fits else 0.0

    def pairs(self) -> list[tuple[float, int, int, float, float]]:
        """``(explained, fast, slow, b_fast, b_slow)`` for every pair."""
        c, out = self.cross, []
        for fast, slow in _PAIRS:
            i, j = _TAUS.index(fast), _TAUS.index(slow)
            det = c[i][i] * c[j][j] - c[i][j] ** 2
            if det <= 1e-9 * c[i][i] * c[j][j]:
                continue
            b_fast = (c[j][j] * c[i][-1] - c[i][j] * c[j][-1]) / det
            b_slow = (c[i][i] * c[j][-1] - c[i][j] * c[i][-1]) / det
            out.append((b_fast * c[i][-1] + b_slow * c[j][-1], i, j, b_fast, b_slow))
        return out


def _held_out(rows: list, weeks: list[int]) -> dict | None:
    """Daily error on weeks the fit has not seen, one memory and two."""
    fold_of = {week: i % INERTIA_MEMORY_FOLDS for i, week in enumerate(weeks)}
    days: dict[int, list[tuple[float, float]]] = {}
    for fold in range(INERTIA_MEMORY_FOLDS):
        fit = _Fit([r for r in rows if fold_of[r[0]] != fold])
        single, slope = fit.best_single()
        pairs = fit.pairs()
        if not pairs:
            return None
        _, i, j, b_fast, b_slow = max(pairs)
        for row in rows:
            if fold_of[row[0]] != fold or not fit.knows(row):
                continue
            dev = fit.deviations(row)
            days.setdefault(row[2], []).append((
                dev[-1] - slope * dev[single],
                dev[-1] - b_fast * dev[i] - b_slow * dev[j],
            ))
    means = [
        (sum(e[0] for e in errors) / len(errors), sum(e[1] for e in errors) / len(errors))
        for errors in days.values() if len(errors) >= INERTIA_MEMORY_MIN_DAY_HOURS
    ]
    if not means:
        return None
    one = 24.0 * math.sqrt(sum(m[0] ** 2 for m in means) / len(means))
    two = 24.0 * math.sqrt(sum(m[1] ** 2 for m in means) / len(means))
    if one <= 0.0:
        return None
    return {
        "days": len(means),
        "daily_error_one_memory_kwh": round(one, 2),
        "daily_error_two_memories_kwh": round(two, 2),
        "improvement_pct": round(100.0 * (1.0 - two / one), 1),
    }


def measure_second_memory(
    hours: list[tuple[int, datetime, dict]], temps: list, balance_point: float,
) -> dict:
    """Fit one and two thermal memories and say whether the second is real.

    ``hours`` are the clean hours as ``(slot, local time, log entry)``;
    ``temps[slot]`` is the outdoor temperature on an hour-aligned axis,
    ``None`` where the log has no entry.
    """
    rows = _rows(hours, temps, balance_point)
    weeks = sorted({r[0] for r in rows})
    # The first logged week only warms up the slow average, so the ends of the
    # period are cut weeks.  They are used, but are not evidence of a week.
    days = {(r[0], r[2]) for r in rows}
    full_weeks = sum(
        sum(week == w for w, _ in days) >= INERTIA_MEMORY_MIN_WEEK_DAYS for week in weeks
    )
    out = {"verdict": "too_little_data", "hours": len(rows), "weeks": full_weeks}
    if len(rows) < INERTIA_MEMORY_MIN_HOURS or full_weeks < INERTIA_MEMORY_MIN_WEEKS:
        out["needs"] = {"hours": INERTIA_MEMORY_MIN_HOURS, "weeks": INERTIA_MEMORY_MIN_WEEKS}
        return out

    fit = _Fit(rows)
    pairs = fit.pairs()
    held_out = _held_out(rows, weeks)
    if not pairs or held_out is None:
        return out
    explained, i, j, b_fast, b_slow = max(pairs)
    response = b_fast + b_slow

    # The slow term with the fast one removed, summed per week.
    ratio = fit.cross[i][j] / fit.cross[i][i]
    spread = fit.cross[j][j] - ratio * fit.cross[i][j]
    scores = dict.fromkeys(weeks, 0.0)
    naive = squares = 0.0
    for row in rows:
        dev = fit.deviations(row)
        residual = dev[-1] - b_fast * dev[i] - b_slow * dev[j]
        x = dev[j] - ratio * dev[i]
        scores[row[0]] += x * residual
        squares += residual * residual
        naive += (x * residual) ** 2
    n_weeks = len(weeks)
    clustered = sum(s * s for s in scores.values()) * n_weeks / (n_weeks - 1)
    std_error = math.sqrt(clustered) / spread
    if response >= 0.0 or std_error <= 0.0:
        # No heating response to the outdoor temperature at all.
        out["verdict"] = "unclear"
        return out
    # More cold, more energy: a real slow memory has a negative slope.
    t_value = -b_slow / std_error
    share, share_error = b_slow / response, std_error / abs(response)

    # Slow time constants the data cannot tell from the best one.
    tolerance = _CHI2_1_95 * squares / len(rows) * max(1.0, clustered / naive)
    best_per_slow: dict[int, float] = {}
    for value, _, slow, _, _ in pairs:
        best_per_slow[slow] = max(value, best_per_slow.get(slow, 0.0))
    supported = [_TAUS[s] for s, v in best_per_slow.items() if explained - v <= tolerance]

    if (
        t_value >= INERTIA_MEMORY_MIN_T
        and share >= INERTIA_MEMORY_MIN_SHARE
        and held_out["improvement_pct"] > 0.0
    ):
        verdict = "two_memories"
    elif share + 2.0 * share_error < INERTIA_MEMORY_MIN_SHARE:
        verdict = "one_memory"
    else:
        verdict = "unclear"
    single, _ = fit.best_single()
    out.update({
        "verdict": verdict,
        "slow_share": round(share, 2),
        "slow_share_uncertainty": round(share_error, 2),
        "t_value": round(t_value, 1),
        "fast_tau": _TAUS[i],
        "slow_tau": _TAUS[j],
        "slow_tau_range": [min(supported), max(supported)],
        "one_memory_tau": _TAUS[single],
        "held_out": held_out,
    })
    return out
