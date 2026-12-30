"""3D and 4D share one pass-2 accounting (``_finalize_total_power``).

The two pipelines differ only in how pass 1 computes each unit's solar.
Given identical per-unit solar they must therefore return the same
result, apart from the 4D markers and the 3D-only carry-over release
(#896).  The expected values are literal, so an error in the shared code
itself shows up as well, not only a divergence between the pipelines.
"""
from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import MagicMock

import pytest

from custom_components.heating_analytics.const import (
    COOLING_WIND_BUCKET,
    MODE_COOLING,
    MODE_DHW,
    MODE_HEATING,
    MODE_OFF,
)
from tests.test_total_power_4d_shadow import _bind_sun, _build_coordinator

SATURATED = "sensor.saturated"
AUX = "sensor.aux"
CELLAR = "sensor.cellar"
AC = "sensor.ac"
DHW = "sensor.dhw"
OFF = "sensor.off"

# unit: (mode, base, raw aux, solar potential)
UNITS = {
    SATURATED: (MODE_HEATING, 0.5, 0.0, 0.8),
    AUX: (MODE_HEATING, 1.0, 1.4, 0.0),
    CELLAR: (MODE_HEATING, 0.2, 0.0, 0.0),
    AC: (MODE_COOLING, 0.4, 0.0, 0.3),
    DHW: (MODE_DHW, 0.3, 0.0, 0.5),
    OFF: (MODE_OFF, 0.6, 0.0, 0.5),
}
GLOBAL_BASE = 1.5
GLOBAL_AUX = 2.0


def _coordinator(*, carryover_state: float = 0.0):
    coord = _build_coordinator(entities=tuple(UNITS))
    coord._solar_carryover_state = carryover_state
    coord.solar_battery_decay = 0.5
    coord._aux_affected_set = {AUX}
    coord.aux_affected_entities = [AUX]
    coord._solar_affected_set = frozenset(set(UNITS) - {CELLAR})
    coord.get_unit_mode = lambda entity_id: UNITS[entity_id][0]
    coord._get_predicted_kwh = MagicMock(return_value=GLOBAL_BASE)
    coord._aux_coefficients = {"10": {"normal": GLOBAL_AUX}}
    coord._correlation_data_per_unit = {
        e: {"10": {COOLING_WIND_BUCKET if mode == MODE_COOLING else "normal": base}}
        for e, (mode, base, _, _) in UNITS.items()
    }
    coord._aux_coefficients_per_unit = {
        e: {"10": {"normal": aux}} for e, (_, _, aux, _) in UNITS.items()
    }
    # Releases the cooling cold-start gate for the AC.
    coord._solar_coefficients_per_unit = {
        AC: {"cooling": {"s": 1.0, "e": 0.0, "w": 0.0, "learned": True}}
    }

    # Both pipelines get the same per-unit solar: the coefficient lookup
    # carries the entity id through to the impact call.
    _bind_sun(coord, elev=20.0)
    solar = coord.solar
    solar.calculate_unit_coefficient = lambda e, *_: {"id": e}
    solar.calculate_unit_coefficient_4d = lambda e, *_: {"id": e}
    solar.calculate_unit_solar_impact = lambda _pot, coeff: UNITS[coeff["id"]][3]
    solar.calculate_unit_solar_impact_4d = lambda _pot, coeff: UNITS[coeff["id"]][3]
    return coord


def _call(coord, pipeline: str, **kwargs) -> dict:
    args = (10.0, 0.0, 0.0, True)
    now = datetime(2025, 3, 15, 12, 0, tzinfo=timezone.utc)
    if pipeline == "3d":
        return coord.statistics._calculate_total_power_3d(
            *args, override_now=now, **kwargs
        )
    return coord.statistics.calculate_total_power_4d(
        *args, override_now=now, override_dni_dhi=(500.0, 100.0), **kwargs
    )


def _without_markers(result: dict) -> dict:
    return {k: v for k, v in result.items() if k not in ("pipeline", "dni_dhi_source")}


@pytest.mark.parametrize("detailed", [True, False])
def test_same_unit_solar_gives_same_result_in_both_pipelines(detailed):
    coord = _coordinator()
    r3 = _call(coord, "3d", detailed=detailed)
    r4 = _call(coord, "4d", detailed=detailed)

    assert list(r4)[:2] == ["pipeline", "dni_dhi_source"]
    # repr, not ==: also pins key order and int/float types.
    assert repr(_without_markers(r4)) == repr(r3)
    assert bool(r3["unit_breakdown"]) is detailed


@pytest.mark.parametrize("pipeline", ["3d", "4d"])
def test_shared_accounting_values(pipeline):
    """Hand-computed hour with every kind of unit in it.

    Aux: the unit absorbs 1.0 of its 1.4 (0.4 overflow); 0.6 of the global
    2.0 is orphaned.  Anchor: the aux share of base is 1.0 / 3.0, so the
    scoped reduction is min(2.0, 1.5 / 3) and the anchor 1.0, spread over
    the partitions 0.5 heating / 0.4 cooling / 0.5 not in scope (cellar +
    DHW; the OFF unit's base is left out).  Heating gets 0.357 of it, all
    covered by sun, so 0.143 of the 0.5 applied per unit becomes wasted;
    cooling gets 0.286 plus 0.3 from the sun; not-in-scope keeps 0.357.
    """
    result = _call(_coordinator(), pipeline)

    assert result["total_kwh"] == 0.943
    assert result["heating_total_kwh"] == 0.5   # cellar + DHW
    assert result["cooling_total_kwh"] == 0.7
    assert result["breakdown"] == {
        "base_kwh": 3.0,
        "aux_reduction_kwh": 1.0,
        "solar_reduction_kwh": 0.657,
        "solar_wasted_kwh": 0.443,
        "solar_heating_wasted_kwh": 0.443,
        "solar_heating_applied_kwh": 0.357,
        "solar_cooling_applied_kwh": 0.3,
        "carryover_release_kwh": 0.0,
        "unassigned_aux_savings": 1.0,
        "orphaned_aux_savings": 0.6,
        "unspecified_kwh": -0.257,
    }
    assert result["unit_breakdown"][AUX] == {
        "net_kwh": 0.0,
        "base_kwh": 1.0,
        "aux_reduction_kwh": 1.0,
        "raw_aux_kwh": 1.4,
        "overflow_kwh": 0.4,
        "clamped": True,
        "solar_reduction_kwh": 0.0,
        "raw_solar_kwh": 0.0,
        "solar_wasted_kwh": 0.0,
    }
    assert result["unit_breakdown"][OFF]["net_kwh"] == 0.0


def test_carryover_is_released_in_3d_only():
    """4D passes a zero state; live carry-over must not reach it (#896)."""
    coord = _coordinator(carryover_state=0.2)   # releases 0.2 x (1 - 0.5)
    r3, r4 = _call(coord, "3d"), _call(coord, "4d")

    assert r3["breakdown"]["carryover_release_kwh"] == 0.1
    assert r3["total_kwh"] == 0.843
    # The cellar is the only heating-mode unit with demand left; DHW keeps its own.
    assert r3["unit_breakdown"][CELLAR]["net_kwh"] == 0.1
    assert r3["unit_breakdown"][DHW]["net_kwh"] == 0.3
    # Taken from total and unit sum alike, so the unattributed part is unmoved.
    assert r3["breakdown"]["unspecified_kwh"] == r4["breakdown"]["unspecified_kwh"]

    assert repr(r4) == repr(_call(_coordinator(), "4d"))
