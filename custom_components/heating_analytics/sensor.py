"""Sensor platform for Heating Analytics."""
from __future__ import annotations

import json
import logging
from datetime import datetime

from homeassistant.components.sensor import (
    SensorDeviceClass,
    SensorStateClass,
)
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import UnitOfEnergy, PERCENTAGE, UnitOfTemperature, EntityCategory
from homeassistant.core import HomeAssistant
from homeassistant.helpers.entity_platform import AddEntitiesCallback

from .const import (
    DOMAIN,
    ATTR_PREDICTED,
    ATTR_DEVIATION,
    ATTR_TDD,
    ATTR_TDD_SO_FAR,
    ATTR_FORECAST_TODAY,
    ATTR_LAST_HOUR_ACTUAL,
    ATTR_LAST_HOUR_EXPECTED,
    ATTR_LAST_HOUR_DEVIATION,
    ATTR_LAST_HOUR_DEVIATION_PCT,
    ATTR_POTENTIAL_SAVINGS,
    ATTR_CORRELATION_DATA,
    ATTR_ENERGY_TODAY,
    ATTR_EXPECTED_TODAY,
    ATTR_TDD_DAILY_STABLE,
    ATTR_TEMP_FORECAST_TODAY,
    ATTR_TEMP_ACTUAL_TODAY,
    ATTR_MIDNIGHT_FORECAST,
    ATTR_MIDNIGHT_UNIT_ESTIMATES,
    ATTR_MIDNIGHT_UNIT_MODES,
    ATTR_FORECAST_UNCERTAINTY,
    ATTR_DEVIATION_BREAKDOWN,
    DEVIATION_FLAG_CLEAR_RATIO,
    DEVIATION_MIN_KWH,

    # TDD Stats
    ATTR_TDD_YESTERDAY,
    ATTR_TDD_LAST_7D,
    ATTR_TDD_LAST_30D,

    # Efficiency Stats
    ATTR_EFFICIENCY_YESTERDAY,
    ATTR_EFFICIENCY_LAST_7D,
    ATTR_EFFICIENCY_LAST_30D,
    ATTR_EFFICIENCY_FORECAST_TODAY,

    SENSOR_EFFICIENCY,
    SENSOR_WEATHER_PLAN_TODAY,
    SENSOR_EFFECTIVE_WIND,
    SENSOR_CORRELATION_DATA,
    SENSOR_LAST_HOUR_ACTUAL,
    SENSOR_LAST_HOUR_EXPECTED,
    SENSOR_LAST_HOUR_DEVIATION,
    SENSOR_ENERGY_TODAY,
    SENSOR_ENERGY_BASELINE_TODAY,
    SENSOR_ENERGY_ESTIMATE_TODAY,
    SENSOR_FORECAST_DETAILS,
    # New Consolidated Sensors
    SENSOR_WEEK_AHEAD_FORECAST,
    SENSOR_PERIOD_COMPARISON,
    SENSOR_THERMAL_STATE,
    SENSOR_DAILY_LEARNING,
    CONF_DAILY_LEARNING_MODE,

    # Forecast Attributes
    ATTR_FORECAST_DETAILS,
    KEY_FORECAST_ACCURACY_INTERNAL,
    ATTR_WEEKLY_SUMMARY,
    ATTR_AVG_WIND_FORECAST,
    ATTR_FORECAST_BLEND_CONFIG,
    ATTR_FORECAST_ACCURACY_BY_SOURCE,

    ATTR_SOLAR_IMPACT,
    ATTR_SOLAR_POTENTIAL,
    ATTR_RECOMMENDATION_STATE,

    # Mode constants
    MODE_OFF,
    MODE_HEATING,
    MODE_COOLING,
    MODE_GUEST_HEATING,
    MODE_GUEST_COOLING,
    GUEST_MODES,

    convert_from_ms,
    CONF_SECONDARY_WEATHER_ENTITY,
    ENERGY_GUARD_THRESHOLD,
    STRESS_INDEX_LIGHT,
    STRESS_INDEX_MODERATE,
    STRESS_INDEX_HEAVY,
    CONFIDENCE_MIN_SAMPLES,
    CONFIDENCE_HIGH_SAMPLES,
    CONFIDENCE_HIGH_ERROR_MAX,
    CONFIDENCE_MEDIUM_ERROR_MAX,
    FORECAST_COMPARISON_FACTOR,
    LEARNING_BUFFER_THRESHOLD,
    SOLAR_DEAD_ZONE_THRESHOLD,
)
from .helpers import convert_speed_to_ms, unit_unique_ids
from .coordinator import HeatingDataCoordinator
# Explanation module import
from .explanation import ExplanationFormatter
from homeassistant.util import dt as dt_util

from .sensors.base import HeatingAnalyticsBaseSensor
from .sensors.comparison import (
    HeatingModelComparisonDaySensor,
    HeatingModelComparisonWeekSensor,
    HeatingModelComparisonMonthSensor,
)

_LOGGER = logging.getLogger(__name__)

async def async_setup_entry(
    hass: HomeAssistant,
    entry: ConfigEntry,
    async_add_entities: AddEntitiesCallback,
) -> None:
    """Set up Heating Analytics sensors based on a config entry."""
    coordinator: HeatingDataCoordinator = hass.data[DOMAIN][entry.entry_id]

    entities = [
        HeatingEnergyTodaySensor(coordinator, entry),
        HeatingExpectedEnergyTodaySensor(coordinator, entry),
        HeatingEfficiencySensor(coordinator, entry),
        HeatingPredictedSensor(coordinator, entry),
        HeatingDeviationSensor(coordinator, entry),
        HeatingForecastTodaySensor(coordinator, entry),
        HeatingForecastDetailsSensor(coordinator, entry),
        # HeatingTDDSensor removed as requested
        HeatingEffectiveWindSensor(coordinator, entry),
        HeatingCorrelationDataSensor(coordinator, entry),
        HeatingLastHourActualSensor(coordinator, entry),
        HeatingLastHourExpectedSensor(coordinator, entry),
        HeatingLastHourDeviationSensor(coordinator, entry),
        HeatingPotentialSavingsSensor(coordinator, entry),
        # New Model Comparison Sensors
        HeatingModelComparisonDaySensor(coordinator, entry),
        HeatingModelComparisonWeekSensor(coordinator, entry),
        HeatingModelComparisonMonthSensor(coordinator, entry),
        HeatingWeekAheadForecastSensor(coordinator, entry),
        HeatingAnalyticsComparisonSensor(coordinator, entry),
        HeatingThermalStateSensor(coordinator, entry),
    ]

    # Add Daily Learning sensor only when Daily Learning Mode is enabled
    if entry.data.get(CONF_DAILY_LEARNING_MODE, False):
        entities.append(HeatingDailyLearningSensor(coordinator, entry))

    # Add individual device sensors
    for entity_id in coordinator.energy_sensors:
        entities.append(HeatingDeviceDailySensor(coordinator, entry, entity_id))

        # Add lifetime sensors if enabled
        if coordinator.enable_lifetime_tracking:
            entities.append(HeatingDeviceLifetimeSensor(coordinator, entry, entity_id))

    async_add_entities(entities)

# HeatingAnalyticsBaseSensor moved to .sensors.base

class HeatingDailyTotalSensor(HeatingAnalyticsBaseSensor):
    """Base for energy sums that restart at local midnight.

    Long-term statistics subtract every drop of a ``total`` sensor unless
    ``last_reset`` changes, so without it the midnight restart cancels the
    whole day.  With it, a fall during the day is subtracted and the rise back
    is added, so nothing counts twice.  ``total_increasing`` reads a fall of
    more than 10 % as a restart and would count the whole value again.

    ``last_reset`` follows the clock, not the coordinator's day processing.
    It must never change after the value does: a drop under the old
    ``last_reset`` is subtracted for good, while an old value under a new
    ``last_reset`` corrects itself at the next state.
    """

    _attr_state_class = SensorStateClass.TOTAL

    @property
    def last_reset(self) -> datetime:
        """Return the start of the current local day."""
        return dt_util.start_of_local_day()


class HeatingEnergyTodaySensor(HeatingAnalyticsBaseSensor):
    """Sensor for Actual Energy Consumption Today."""

    _attr_name = SENSOR_ENERGY_TODAY
    _attr_native_unit_of_measurement = UnitOfEnergy.KILO_WATT_HOUR
    _attr_state_class = SensorStateClass.TOTAL_INCREASING
    _attr_device_class = SensorDeviceClass.ENERGY
    _attr_icon = "mdi:counter"

    @property
    def native_value(self) -> float:
        """Return the state of the sensor."""
        return self.coordinator.data.get(ATTR_ENERGY_TODAY, 0.0)

    @property
    def extra_state_attributes(self):
        """Return attributes with per-unit breakdown."""
        daily_individual = self.coordinator.data.get("daily_individual", {})
        total_energy = self.coordinator.data.get(ATTR_ENERGY_TODAY, 0.0)

        unit_breakdown = {}
        unit_percentages = {}
        active_count = 0
        total_configured = len(self.coordinator.energy_sensors)

        for entity_id, kwh in daily_individual.items():
            kwh_val = round(kwh, 3)
            if kwh_val <= 0:
                continue

            # Try to get friendly name
            state = self.coordinator.hass.states.get(entity_id)
            name = state.name if state else entity_id

            unit_breakdown[name] = kwh_val
            active_count += 1

            if total_energy > 0:
                unit_percentages[name] = round((kwh_val / total_energy) * 100, 1)
            else:
                unit_percentages[name] = 0.0

        return {
            "unit_breakdown_kwh": unit_breakdown,
            "unit_contribution_pct": unit_percentages,
            "active_units_count": active_count,
            "total_units_configured": total_configured,
            "last_update": dt_util.now().isoformat(),
        }

    @property
    def unique_id(self) -> str:
        """Return a unique ID."""
        return f"{self.entry.entry_id}_energy_today"


class HeatingExpectedEnergyTodaySensor(HeatingDailyTotalSensor):
    """Sensor for Energy Baseline Today.

    Model expectation based on actual weather conditions.
    Shows what the model expects given the weather that actually occurred.
    """

    _attr_name = SENSOR_ENERGY_BASELINE_TODAY
    _attr_native_unit_of_measurement = UnitOfEnergy.KILO_WATT_HOUR
    _attr_device_class = SensorDeviceClass.ENERGY
    _attr_icon = "mdi:chart-bell-curve"

    def __init__(self, coordinator: HeatingDataCoordinator, entry: ConfigEntry) -> None:
        """Initialize the sensor."""
        super().__init__(coordinator, entry)

    @property
    def native_value(self) -> float:
        """Return the state of the sensor."""
        return self.coordinator.data.get(ATTR_EXPECTED_TODAY, 0.0)

    @property
    def unique_id(self) -> str:
        """Return a unique ID."""
        return f"{self.entry.entry_id}_expected_today"

    @property
    def extra_state_attributes(self):
        """Return attributes with Actionable Insights."""
        coordinator = self.coordinator
        stats_mgr = coordinator.statistics
        forecast_mgr = coordinator.forecast

        attrs = {}

        # === GROUP 1: LOAD MONITOR (Current Status) ===
        # max_observed_load: Max daily kWh in history
        max_load = stats_mgr.get_max_historical_daily_kwh()
        forecast_today = coordinator.data.get(ATTR_FORECAST_TODAY, 0.0)

        # Aux-Unaware Load (Total Thermodynamic Demand)
        # Use Gross Forecast if available (Calculated in Coordinator)
        # Fallback to Net Forecast if legacy/unavailable
        forecast_gross = coordinator.data.get("forecast_today_gross", forecast_today)

        # Thermal Stress Index: (Gross Forecast / Max Historical) * 100
        # This tells "How hard is the system working relative to its peak capacity?"
        # Using Gross Forecast prevents the "Mild Weather Fallacy" when Aux is active.
        # Note: If historical max_load is suppressed by Aux, index may exceed 100%,
        # correctly indicating "Heavy" or "Extreme" stress relative to electrical capacity.
        if max_load > 0:
            stress_index = (forecast_gross / max_load) * 100
        else:
            stress_index = 0.0

        # Day Classification
        if stress_index < STRESS_INDEX_LIGHT:
            classification = "Light"
        elif stress_index < STRESS_INDEX_MODERATE:
            classification = "Moderate"
        elif stress_index < STRESS_INDEX_HEAVY:
            classification = "Heavy"
        else:
            classification = "Extreme"

        # Peak Load Hour — read from the midnight forecast snapshot's 24-hour plan.
        # The snapshot is captured once per day at midnight and covers hours 00–23,
        # so the peak reflects the heaviest hour across the whole day rather than
        # only the hours remaining after `now`. Non-retrospective: this is the
        # day's forecast peak, not a hindsight recomputation against actuals.
        peak_hour = None
        now = dt_util.now()
        snapshot = forecast_mgr._midnight_forecast_snapshot
        if snapshot and snapshot.get("date") == now.date().isoformat():
            plan = snapshot.get("hourly_plan") or []
            if plan:
                peak_item = max(plan, key=lambda x: x.get("kwh", 0.0))
                peak_hour = f"{peak_item.get('hour', 0):02d}:00"

        attrs["thermal_stress_index"] = round(stress_index, 1)
        attrs["day_classification"] = classification
        attrs["peak_load_hour"] = peak_hour

        # === GROUP 2: TACTICAL PLANNING (Future) ===
        # Remaining Energy Demand
        actual_so_far = coordinator.data.get(ATTR_ENERGY_TODAY, 0.0)
        remaining_demand = max(0.0, forecast_today - actual_so_far)
        attrs["remaining_energy_demand"] = round(remaining_demand, 1)

        # Load Trend
        # Compare avg(forecast[h+1:h+4]) vs avg(forecast[h-2:h+1])
        # We now calculate this directly using the forecast data (forecast.py)
        # This replaces the legacy approximation via Temperature/Inertia trend.
        attrs["load_trend"] = forecast_mgr.calculate_load_trend()

        # === GROUP 3: DIAGNOSTICS (Why?) ===
        # Recommendation
        attrs[ATTR_RECOMMENDATION_STATE] = coordinator.data.get(ATTR_RECOMMENDATION_STATE, "none")

        # Solar Details
        attrs["solar_potential_kw"] = coordinator.data.get(ATTR_SOLAR_POTENTIAL, 0.0)
        attrs["solar_impact_kw"] = coordinator.data.get(ATTR_SOLAR_IMPACT, 0.0)
        attrs["solar_heating_offset_kw"] = coordinator.data.get("solar_heating_offset_kw", 0.0)
        attrs["solar_cooling_load_kw"] = coordinator.data.get("solar_cooling_load_kw", 0.0)

        # Primary Driver
        # Calculate specific impacts
        current_temp = coordinator.data.get("current_calc_temp")
        if current_temp is None:
            current_temp = coordinator._calculate_inertia_temp()
        if current_temp is None:
            current_temp = coordinator.balance_point

        eff_wind = coordinator.data.get("effective_wind", 0.0)
        solar_impact = coordinator.data.get(ATTR_SOLAR_IMPACT, 0.0)

        # Each stressor is a *marginal* contribution measured against one
        # common reference state, so the terms are directly comparable and
        # sum exactly to the load above that reference.
        #
        # Previously the comparison mixed scales: "Temp" carried the whole
        # zero-wind load (a level, baseload included) while wind and solar
        # carried deltas.  "Wind" could then only win the max() if
        # `res_actual > 2 * res_no_wind` — wind more than doubling total
        # consumption, structurally unreachable — so the attribute was
        # effectively pinned to "Temp".
        #
        # The reference is the *least-demanding* state for the active regime,
        # which keeps every term non-negative in both:
        #   heating — balance point, no wind, clear sky (sun offsets demand)
        #   cooling — balance point, no sun          (sun adds demand)
        # Attribution is sequential; each term is the cost of relaxing one
        # condition toward the actual state.
        #
        # Sensitivity / "what-if" attributes — force_3d keeps the diagnostic
        # tied to the 3D rollback model regardless of experimental_4d_primary.
        regime = coordinator.thermal_regime
        # "mixed" resolves to its dominant side: the driver names a magnitude,
        # not a direction, so the dominant regime's framing is still
        # informative.  Directional consumers must branch on `regime` itself.
        is_cooling = coordinator.dominant_thermal_regime == "cooling"

        ref_sky_kwargs = {}
        if coordinator.solar_enabled:
            if is_cooling:
                ref_sky_kwargs["override_solar_factor"] = 0.0
            else:
                elev, azim = coordinator.solar.get_approx_sun_pos(now)
                ref_sky_kwargs["override_solar_factor"] = coordinator.solar.calculate_solar_factor(
                    elev, azim, cloud_coverage=0.0
                )

        def _driver_power(temp: float, wind: float, ref_sky: bool) -> float:
            return stats_mgr.calculate_total_power(
                temp, wind, solar_impact,
                is_aux_active=coordinator.auxiliary_heating_active,
                force_3d=True,
                **(ref_sky_kwargs if ref_sky else {}),
            )["total_kwh"]

        if is_cooling:
            # Wind is deliberately absent from the cooling driver set.  Under
            # cooling it is a mitigator, not a stressor — but there is also no
            # signal to report: per-unit cooling samples route to the dedicated
            # COOLING_WIND_BUCKET regardless of actual wind, so the per-unit
            # cooling model is wind-independent by construction.  Any wind term
            # here would come from the global model's heating-shaped wind
            # response and would invert the physics.  Holding wind fixed across
            # the reference and temp evaluations keeps it out of attribution
            # instead of misattributing it.
            ref_kwh = _driver_power(coordinator.balance_point, eff_wind, ref_sky=True)
            temp_kwh = _driver_power(current_temp, eff_wind, ref_sky=True)
            actual_kwh = _driver_power(current_temp, eff_wind, ref_sky=False)

            drivers = {
                # Warmth above the balance point.
                "Temp": max(0.0, temp_kwh - ref_kwh),
                # Sun as measured load, not as a deficit against clear sky.
                "Solar_Load": max(0.0, actual_kwh - temp_kwh),
            }
        else:
            ref_kwh = _driver_power(coordinator.balance_point, 0.0, ref_sky=True)
            temp_kwh = _driver_power(current_temp, 0.0, ref_sky=True)
            temp_wind_kwh = _driver_power(current_temp, eff_wind, ref_sky=True)
            actual_kwh = _driver_power(current_temp, eff_wind, ref_sky=False)

            drivers = {
                # Cost of being away from the balance point.
                "Temp": max(0.0, temp_kwh - ref_kwh),
                # Cost of the wind on top of that.
                "Wind": max(0.0, temp_wind_kwh - temp_kwh),
                # Cost of the sky being darker than clear.  Zero by
                # construction when solar is disabled (no override, so both
                # calls run identical conditions) and at night (factor 0).
                "Solar_Deficit": max(0.0, actual_kwh - temp_wind_kwh),
            }

        # Every term clamps at 0, so max() on an all-quiet state is meaningless
        # — report "None" rather than an arbitrary winner among zeros.
        top_driver = max(drivers, key=drivers.get)
        primary_driver = top_driver if drivers[top_driver] > ENERGY_GUARD_THRESHOLD else "None"

        attrs["primary_driver"] = primary_driver
        attrs["thermal_regime"] = regime

        # Wind Chill Penalty kWh (Daily Impact)
        # Uses the precise calculation from the coordinator (Past Actuals + Future Forecast)
        # comparing Normal vs No-Wind scenarios.
        attrs["wind_chill_penalty_kwh"] = coordinator.data.get("daily_wind_chill_penalty", 0.0)
        attrs["solar_impact_kwh"] = round(coordinator.data.get("accumulated_solar_impact_kwh", 0.0), 1)
        attrs["solar_heating_offset_kwh"] = round(coordinator.data.get("accumulated_solar_heating_offset_kwh", 0.0), 1)
        attrs["solar_cooling_load_kwh"] = round(coordinator.data.get("accumulated_solar_cooling_load_kwh", 0.0), 1)

        # === GROUP 4: COMPARATIVE CONTEXT ===
        # Typical Day at this Temp
        # Use daily average temp for lookup
        avg_temp_today = coordinator.data.get(ATTR_TEMP_ACTUAL_TODAY)
        if avg_temp_today is None:
             avg_temp_today = current_temp

        typical_kwh, samples, confidence = stats_mgr.get_typical_day_consumption(avg_temp_today)

        attrs["typical_day_at_this_temp"] = typical_kwh
        attrs["confidence_level"] = confidence

        if typical_kwh:
            impact = forecast_today - typical_kwh
            attrs["weather_impact_vs_typical"] = f"{impact:+.1f}"
        else:
            attrs["weather_impact_vs_typical"] = None

        return attrs

class HeatingEfficiencySensor(HeatingAnalyticsBaseSensor):
    """Sensor for heating efficiency (kWh/TDD)."""

    _attr_name = SENSOR_EFFICIENCY
    _attr_native_unit_of_measurement = "kWh/TDD"
    _attr_state_class = SensorStateClass.MEASUREMENT
    _attr_icon = "mdi:home-thermometer"

    @property
    def native_value(self) -> float:
        """Return the state of the sensor.

        Delegates to StatisticsManager for the Seamless Rolling Window calculation.
        """
        return self.coordinator.statistics.calculate_realtime_efficiency()

    @property
    def unique_id(self) -> str:
        """Return a unique ID."""
        return f"{self.entry.entry_id}_efficiency"

    @property
    def extra_state_attributes(self):
        """Return attributes for TDD statistics."""
        return {
            # Map tdd_today to the full-day stable calculation (Actual + Forecast)
            # Users expect "Today's TDD" to represent the daily load, not just the accumulated value.
            "tdd_today": self.coordinator.data.get(ATTR_TDD_DAILY_STABLE, 0.0),
            "tdd_accumulated": self.coordinator.data.get(ATTR_TDD, 0.0), # Original accumulation
            "tdd_so_far": self.coordinator.data.get(ATTR_TDD_SO_FAR, 0.0),
            "tdd_yesterday": self.coordinator.data.get(ATTR_TDD_YESTERDAY),
            "tdd_last_7d_avg": self.coordinator.data.get(ATTR_TDD_LAST_7D),
            "tdd_last_30d_avg": self.coordinator.data.get(ATTR_TDD_LAST_30D),
            "tdd_forecast_today": self.coordinator.data.get(ATTR_TDD_DAILY_STABLE),
            "efficiency_yesterday": self.coordinator.data.get(ATTR_EFFICIENCY_YESTERDAY),
            "efficiency_last_7d_avg": self.coordinator.data.get(ATTR_EFFICIENCY_LAST_7D),
            "efficiency_last_30d_avg": self.coordinator.data.get(ATTR_EFFICIENCY_LAST_30D),
            "efficiency_forecast_today": self.coordinator.data.get(ATTR_EFFICIENCY_FORECAST_TODAY),
            "learned_u_coefficient": self.coordinator.data.get("learned_u_coefficient"),
        }

class HeatingPredictedSensor(HeatingAnalyticsBaseSensor):
    """Sensor for Weather Plan Today.

    Shows the full-day energy plan based on weather forecast.
    Past hours use forecast from when hour occurred (frozen plan).
    Current and future hours use live forecast.
    """

    _attr_name = SENSOR_WEATHER_PLAN_TODAY
    _attr_native_unit_of_measurement = UnitOfEnergy.KILO_WATT_HOUR
    _attr_state_class = SensorStateClass.MEASUREMENT
    _attr_icon = "mdi:chart-line"

    @property
    def native_value(self) -> float:
        """Return the state of the sensor."""
        return self.coordinator.data.get(ATTR_PREDICTED, 0.0)

    @property
    def extra_state_attributes(self):
        """Return attributes."""
        snapshot = self.coordinator.forecast._midnight_forecast_snapshot
        attrs = {
            "cached_total_24h": self.coordinator.data.get(ATTR_MIDNIGHT_FORECAST, 0.0),
            "snapshot_time": snapshot.get("timestamp") if snapshot else None,
        }
        forecast_details = self.coordinator.data.get(ATTR_FORECAST_DETAILS, {})
        attrs[ATTR_FORECAST_BLEND_CONFIG] = forecast_details.get("blend_config")
        attrs[ATTR_FORECAST_ACCURACY_BY_SOURCE] = forecast_details.get("accuracy_by_source")
        return attrs

    @property
    def unique_id(self) -> str:
        """Return a unique ID."""
        return f"{self.entry.entry_id}_predicted"

class HeatingForecastTodaySensor(HeatingAnalyticsBaseSensor):
    """Sensor for Energy Estimate Today.

    Best estimate of actual consumption today.
    Uses actual consumption so far + forecast for remaining hours.
    """

    _attr_name = SENSOR_ENERGY_ESTIMATE_TODAY
    _attr_native_unit_of_measurement = UnitOfEnergy.KILO_WATT_HOUR
    _attr_state_class = SensorStateClass.MEASUREMENT
    _attr_icon = "mdi:crystal-ball"

    @property
    def native_value(self) -> float:
        """Return the state of the sensor."""
        return self.coordinator.data.get(ATTR_FORECAST_TODAY, 0.0)

    @property
    def extra_state_attributes(self):
        """Return attributes with confidence assessment."""
        uncertainty = self.coordinator.data.get(ATTR_FORECAST_UNCERTAINTY, {})
        margin = self.coordinator.data.get("confidence_interval_margin", 0.0)
        forecast_val = self.coordinator.data.get(ATTR_FORECAST_TODAY, 0.0)
        samples = uncertainty.get("samples", 0)
        p50_error = uncertainty.get("p50_abs_error", 0.0)

        # Determine confidence level based on historical accuracy and sample size
        if samples < CONFIDENCE_MIN_SAMPLES:
            confidence_level = "low"
            confidence_reason = f"Only {samples} days of forecast history"
        elif p50_error < CONFIDENCE_HIGH_ERROR_MAX and samples >= CONFIDENCE_HIGH_SAMPLES:
            confidence_level = "high"
            confidence_reason = f"Excellent track record ({samples} days, median error {p50_error:.1f} kWh)"
        elif p50_error < CONFIDENCE_MEDIUM_ERROR_MAX:
            confidence_level = "medium"
            confidence_reason = f"Good track record ({samples} days, median error {p50_error:.1f} kWh)"
        else:
            confidence_level = "low"
            confidence_reason = f"Variable accuracy ({samples} days, median error {p50_error:.1f} kWh)"

        # Get weather context from explanation module
        temp_forecast = self.coordinator.data.get(ATTR_TEMP_FORECAST_TODAY)
        wind_forecast = self.coordinator.data.get(ATTR_AVG_WIND_FORECAST)

        formatter = ExplanationFormatter()
        weather_context = formatter.format_forecast_weather_context(
            temp=temp_forecast,
            wind=wind_forecast,
            wind_high_threshold=self.coordinator.wind_threshold,
            wind_extreme_threshold=self.coordinator.extreme_wind_threshold
        )

        # Create user-friendly explanation
        if forecast_val > 0:
            if confidence_level == "high":
                summary = f"Today's forecast: {forecast_val:.1f} kWh (High confidence - typically within ±{p50_error:.1f} kWh). {weather_context}"
            elif confidence_level == "medium":
                summary = f"Today's forecast: {forecast_val:.1f} kWh (Medium confidence - typically within ±{p50_error:.1f} kWh). {weather_context}"
            else:
                summary = f"Today's forecast: {forecast_val:.1f} kWh (Low confidence - {confidence_reason}). {weather_context}"
        else:
            summary = "No forecast available"

        attrs = {
            "confidence_level": confidence_level,
            "confidence_reason": confidence_reason,
            "forecast_summary": summary,
            "confidence_interval_margin": margin,
            "confidence_interval_lower": self.coordinator.data.get("confidence_interval_lower"),
            "confidence_interval_upper": self.coordinator.data.get("confidence_interval_upper"),
            ATTR_MIDNIGHT_FORECAST: self.coordinator.data.get(ATTR_MIDNIGHT_FORECAST),
            ATTR_FORECAST_UNCERTAINTY: uncertainty,
        }

        # Process Midnight Unit Estimates
        raw_estimates = self.coordinator.data.get(ATTR_MIDNIGHT_UNIT_ESTIMATES)
        raw_modes = self.coordinator.data.get(ATTR_MIDNIGHT_UNIT_MODES)

        if raw_estimates and raw_modes:
            unit_estimates = {}
            total_active = 0.0

            for entity_id, kwh in raw_estimates.items():
                mode = raw_modes.get(entity_id)
                if mode == MODE_OFF:
                    continue

                state = self.coordinator.hass.states.get(entity_id)
                name = state.name if state else entity_id

                rounded_kwh = round(kwh, 2)
                unit_estimates[name] = rounded_kwh
                total_active += rounded_kwh

            if unit_estimates:
                unit_estimates["Total"] = round(total_active, 2)
                attrs[ATTR_MIDNIGHT_UNIT_ESTIMATES] = unit_estimates

        return attrs

    @property
    def unique_id(self) -> str:
        """Return a unique ID."""
        return f"{self.entry.entry_id}_forecast_today"


class HeatingForecastDetailsSensor(HeatingAnalyticsBaseSensor):
    """Sensor for Blended Forecast Details and Accuracy."""

    _attr_name = SENSOR_FORECAST_DETAILS
    _attr_icon = "mdi:text-box-check-outline"
    _attr_entity_category = EntityCategory.DIAGNOSTIC

    @property
    def native_value(self) -> str:
        """Return a summary of which forecast source is performing better."""
        details = self.coordinator.data.get(ATTR_FORECAST_DETAILS, {})

        # The user-facing attribute carries only the "daily" half of each source's
        # stats, and "daily" has no sample count at all. Both numbers this state
        # string needs live on the internal sibling key instead — see the comment
        # on the ATTR_FORECAST_DETAILS assembly in coordinator.py.
        accuracy = self.coordinator.data.get(KEY_FORECAST_ACCURACY_INTERNAL, {})
        primary = accuracy.get("primary", {})
        secondary = accuracy.get("secondary", {})

        # One history entry per day, so this is a day count despite living under
        # the "hourly" (hourly-derived) stats upstream.
        p_samples = primary.get("samples", 0)
        s_samples = secondary.get("samples", 0)

        if not secondary or not details.get("blend_config", {}).get("secondary_entity_id"):
            return "Primary source only"

        if p_samples < CONFIDENCE_MIN_SAMPLES and s_samples < CONFIDENCE_MIN_SAMPLES:
            return "Gathering accuracy data"

        if s_samples < CONFIDENCE_MIN_SAMPLES:
            return f"Primary source is active ({p_samples} days logged)"

        if p_samples < CONFIDENCE_MIN_SAMPLES:
            return f"Secondary source is active ({s_samples} days logged)"

        p_error = primary.get("p50_abs_error")
        s_error = secondary.get("p50_abs_error")

        if p_error is None or s_error is None:
            return "Gathering accuracy data"

        if p_error < s_error * FORECAST_COMPARISON_FACTOR:
            return f"Primary is performing better ({p_error:.1f} vs {s_error:.1f} kWh error)"
        elif s_error < p_error * FORECAST_COMPARISON_FACTOR:
            return f"Secondary is performing better ({s_error:.1f} vs {p_error:.1f} kWh error)"
        else:
            return f"Both sources have similar accuracy ({p_error:.1f} vs {s_error:.1f} kWh error)"

    @property
    def extra_state_attributes(self):
        """Return attributes with detailed forecast configuration and accuracy."""
        return self.coordinator.data.get(ATTR_FORECAST_DETAILS, {})

    @property
    def unique_id(self) -> str:
        """Return a unique ID."""
        return f"{self.entry.entry_id}_forecast_details"


class HeatingDeviationSensor(HeatingAnalyticsBaseSensor):
    """Sensor for deviation."""

    _attr_name = "Deviation Today"
    _attr_native_unit_of_measurement = PERCENTAGE
    _attr_state_class = SensorStateClass.MEASUREMENT
    _attr_icon = "mdi:percent"

    @property
    def native_value(self) -> float:
        """Return the state of the sensor."""
        return self.coordinator.data.get(ATTR_DEVIATION, 0.0)

    @property
    def extra_state_attributes(self):
        """Return attributes with actionable insights."""
        # Raw coordinator data
        forecast = self.coordinator.data.get(ATTR_FORECAST_TODAY, 0.0)
        predicted = self.coordinator.data.get(ATTR_PREDICTED, 0.0)
        midnight_forecast = self.coordinator.data.get(ATTR_MIDNIGHT_FORECAST, 0.0)
        actual = self.coordinator.data.get(ATTR_ENERGY_TODAY, 0.0)
        expected = self.coordinator.data.get(ATTR_EXPECTED_TODAY, 0.0)

        guest_impact = self.coordinator.data.get("accumulated_guest_impact_kwh", 0.0)
        guest_expected = self.coordinator.data.get("accumulated_guest_expected_kwh", 0.0)

        # Calculate current deviation (actual vs expected so far), without guests
        house_expected = expected - guest_expected
        deviation_current = (actual - guest_impact) - house_expected
        deviation_current_pct = 0.0
        if house_expected > ENERGY_GUARD_THRESHOLD:
            deviation_current_pct = (deviation_current / house_expected) * 100

        breakdown = self.coordinator.data.get(ATTR_DEVIATION_BREAKDOWN, [])
        plan_revision = self.coordinator.data.get("plan_revision_impact", {})

        # Identify top contributor for explanation
        # breakdown is already sorted by abs(deviation), so the first one is the biggest contributor
        # to a deviation that leaves guest units out
        top_contributor = next(
            (
                x for x in breakdown
                if self.coordinator.get_unit_mode(x.get("entity_id")) not in GUEST_MODES
            ),
            None,
        )

        # Format Summary using Explanation Module
        formatter = ExplanationFormatter()
        actionable_summary = formatter.format_behavioral_deviation(
            deviation_kwh=deviation_current,
            deviation_pct=deviation_current_pct,
            top_contributor=top_contributor,
            weather_impact=plan_revision,
            guest_impact_kwh=guest_impact
        )

        # === REFACTORED ATTRIBUTES ===
        attributes = {
            # Summary
            "deviation_summary": actionable_summary,

            # Current state (as of now)
            "current_usage_kwh": round(actual, 1),
            "model_expected_sofar_kwh": round(expected, 1),
            "thermodynamic_gross_today_kwh": self.coordinator.data.get("thermodynamic_gross_today_kwh", 0.0),
            "deviation_current_kwh": round(deviation_current, 1),
            "deviation_current_pct": round(deviation_current_pct, 1),

            # End-of-day projections
            "end_of_day_forecast_kwh": round(forecast, 1),  # Coordinator's EOD forecast
            "model_prediction_kwh": round(midnight_forecast, 1),  # Frozen midnight budget (stable dagsbudsjett)
            "deviation_projected_kwh": round(
                forecast - predicted
                - self.coordinator.data.get("guest_projected_deviation_kwh", 0.0), 1
            ),

            # Thermodynamic Projection (Model on Actuals So Far + Live Forecast)
            "thermodynamic_projection_kwh": self.coordinator.data.get("thermodynamic_projection_kwh", 0.0),
            "thermodynamic_deviation_kwh": self.coordinator.data.get("thermodynamic_deviation_kwh", 0.0),
            "thermodynamic_deviation_pct": self.coordinator.data.get("thermodynamic_deviation_pct", 0.0),

            # Global Factors
            "solar_impact_kwh": self.coordinator.data.get("accumulated_solar_impact_kwh", 0.0),
            "solar_heating_offset_kwh": self.coordinator.data.get("accumulated_solar_heating_offset_kwh", 0.0),
            "solar_cooling_load_kwh": self.coordinator.data.get("accumulated_solar_cooling_load_kwh", 0.0),
            "accumulated_heating_kwh": round(
                self.coordinator.data.get("accumulated_heating_kwh", 0.0), 1
            ),
            "accumulated_cooling_kwh": round(
                self.coordinator.data.get("accumulated_cooling_kwh", 0.0), 1
            ),
            # Label for the two figures above, so a consumer reading the
            # heating/cooling pair does not have to re-derive the dominance
            # rule.  Same day scope as they are — deliberately not added to
            # the last-hour sensors, which describe a different span than
            # this label covers.
            "thermal_regime": self.coordinator.thermal_regime,
            # deviation_current_kwh = (current_usage - guest impact)
            #                         - (model_expected_sofar - guest expected)
            "accumulated_guest_impact_kwh": guest_impact,
            "accumulated_guest_expected_kwh": guest_expected,
            "accumulated_aux_impact_kwh": self.coordinator.data.get(
                "accumulated_aux_impact_kwh", 0.0
            ),
            "aux_active": self.coordinator.auxiliary_heating_active,
            "aux_hours": self.coordinator.data.get("savings_aux_hours_today", 0.0),
        }

        # === CONTRIBUTORS (structured by type and deviation) ===
        # Separate tracked units from guest units
        tracked_units = []
        guest_units = []
        off_units = []

        for item in breakdown:
            entity_id = item.get("entity_id")
            unit_mode = self.coordinator.get_unit_mode(entity_id)

            # What a unit used in guest mode, also when it has left that mode
            # since; its score and flag describe its other hours then.
            if unit_mode in GUEST_MODES or item.get("guest_kwh", 0.0) > 0.0:
                guest_item = {**item, "deviation": item.get("guest_deviation", item["deviation"])}
                if unit_mode not in GUEST_MODES:
                    guest_item.update(
                        unusual=None, deviation_score=None, deviation_threshold=None
                    )
                guest_units.append(guest_item)

            # An Off unit is not expected to use anything, and its use counts
            # in the deviation: listed on its own when it is more than standby
            # draw (0.2 kWh is 8 W all day).
            if unit_mode == MODE_OFF:
                if item.get("actual", 0.0) >= DEVIATION_MIN_KWH:
                    off_units.append(item)
                continue

            if unit_mode not in GUEST_MODES:
                tracked_units.append(item)

        guest_units.sort(key=lambda x: x.get("guest_kwh", 0.0), reverse=True)
        off_units.sort(key=lambda x: x["actual"], reverse=True)

        # Separate tracked units by positive/negative deviation
        above_expected = [x for x in tracked_units if x.get("deviation", 0.0) > 0.0]
        below_expected = [x for x in tracked_units if x.get("deviation", 0.0) < 0.0]

        def format_contributor(item):
            """Helper to format a contributor item."""
            contributor = {
                "name": item["name"],
                "deviation_kwh": round(item["deviation"], 2),
                "confidence": item["confidence"],
            }

            # Present without the flag as well, so an automation can compare
            # them with a margin of its own.
            dev_score = item.get("deviation_score")
            dev_thresh = item.get("deviation_threshold")
            if dev_score is not None:
                contributor["sensitivity_score"] = round(dev_score, 3)
            if dev_thresh is not None:
                contributor["sensitivity_threshold"] = round(dev_thresh, 3)
            if item.get("unusual"):
                contributor["unusual"] = True
                if dev_score is not None and dev_thresh is not None:
                    contributor["unusual_reason"] = (
                        f"Score {dev_score:.3f} > {dev_thresh:.3f}"
                        if dev_score > dev_thresh else
                        f"Score {dev_score:.3f}, clears below "
                        f"{DEVIATION_FLAG_CLEAR_RATIO * dev_thresh:.3f}"
                    )

            return contributor

        contributors_dict = {}

        if above_expected:
            contributors_dict["above_expected"] = [
                format_contributor(item) for item in above_expected[:3]
            ]

        # Guest units in separate section (not part of tracked deviations)
        if guest_units:
            contributors_dict["guest_units"] = [
                {**format_contributor(item), "energy_kwh": item.get("guest_kwh", 0.0)}
                for item in guest_units[:3]
            ]

        if off_units:
            contributors_dict["off_units"] = [
                {**format_contributor(item), "energy_kwh": item["actual"]}
                for item in off_units[:3]
            ]

        if below_expected:
            contributors_dict["below_expected"] = [
                format_contributor(item) for item in below_expected[:3]
            ]

        attributes["contributors"] = contributors_dict

        # Every flagged unit, by direction, for automations: the contributor
        # lists stop at three.
        attributes["unusual_above"] = [x["name"] for x in above_expected if x.get("unusual")]
        attributes["unusual_below"] = [x["name"] for x in below_expected if x.get("unusual")]



        # === DIAGNOSTICS (useful for wood heating monitoring) ===
        diagnostics = {}

        # Current hour stability (critical for wood heating detection)
        sample_count = self.coordinator._collector.sample_count

        if sample_count > 0:
            aux_count = self.coordinator._collector.aux_count
            purity = aux_count / sample_count

            # Classify stability
            if purity < 0.05:
                status = "Stable (Normal)"
            elif purity > 0.95:
                status = "Stable (Auxiliary)"
            else:
                status = "Unstable (Mixed Mode)"

            diagnostics["current_hour_stability"] = status
            diagnostics["current_hour_purity_pct"] = round((1.0 - purity) * 100, 1)  # % Normal mode
        else:
            diagnostics["current_hour_stability"] = "Waiting for data"
            diagnostics["current_hour_purity_pct"] = None

        attributes["diagnostics"] = diagnostics

        return attributes

    @property
    def unique_id(self) -> str:
        """Return a unique ID."""
        return f"{self.entry.entry_id}_deviation"

class HeatingEffectiveWindSensor(HeatingAnalyticsBaseSensor):
    """Sensor for Effective Wind."""

    _attr_name = SENSOR_EFFECTIVE_WIND
    _attr_state_class = SensorStateClass.MEASUREMENT
    _attr_icon = "mdi:windsock"

    @property
    def native_unit_of_measurement(self) -> str:
        """Return the unit of measurement."""
        return self.coordinator.wind_unit

    @property
    def native_value(self) -> float:
        """Return the state."""
        val = self.coordinator.data.get("effective_wind", 0.0)
        return round(convert_from_ms(val, self.coordinator.wind_unit), 1)

    @property
    def extra_state_attributes(self):
        """Return attributes."""
        # Calculate running average of effective wind for current hour using aggregates
        sample_count = self.coordinator._collector.sample_count
        if sample_count > 0:
            avg_eff_wind = self.coordinator._collector.wind_sum / sample_count
            projected_bucket = self.coordinator._get_wind_bucket(avg_eff_wind)
            data_quality = "complete" if sample_count > 30 else "partial"
        else:
            # If no samples (start of hour or restart without data), use current effective wind
            avg_eff_wind = self.coordinator.data.get("effective_wind", 0.0)
            projected_bucket = self.coordinator._get_wind_bucket(avg_eff_wind)
            data_quality = "insufficient"

        now = dt_util.now()
        weather_wind_unit = self.coordinator._get_weather_wind_unit()
        wind_unit = self.coordinator.wind_unit

        def _get_wind_unit_for_source(source: str) -> str | None:
            """Return the wind_speed_unit reported by the weather entity for this source."""
            if source == 'secondary_reference':
                secondary_entity_id = self.coordinator.entry.data.get(CONF_SECONDARY_WEATHER_ENTITY)
                if secondary_entity_id:
                    sec_state = self.coordinator.hass.states.get(secondary_entity_id)
                    if sec_state:
                        return sec_state.attributes.get("wind_speed_unit")
            return weather_wind_unit

        def _forecast_effective_wind(source: str) -> float | None:
            item = self.coordinator.forecast.get_forecast_for_hour(now, source=source)
            if not item:
                return None
            try:
                raw_speed = item.get("wind_speed")
                if raw_speed is None:
                    return None
                source_wind_unit = _get_wind_unit_for_source(source)
                w_speed_ms = convert_speed_to_ms(float(raw_speed), source_wind_unit)
                w_gust = item.get("wind_gust_speed")
                w_gust_ms = convert_speed_to_ms(float(w_gust), source_wind_unit) if w_gust is not None else None
                eff = self.coordinator._calculate_effective_wind(w_speed_ms, w_gust_ms)
                return round(convert_from_ms(eff, wind_unit), 1)
            except (ValueError, TypeError):
                return None

        return {
            "running_average_this_hour": round(convert_from_ms(avg_eff_wind, wind_unit), 1),
            "running_average_this_hour_ms": round(avg_eff_wind, 1),
            "projected_wind_bucket": projected_bucket,
            "sample_count": sample_count,
            "data_quality": data_quality,
            "wind_threshold": f"{round(convert_from_ms(self.coordinator.wind_threshold, wind_unit), 1)} {wind_unit}",
            "extreme_wind_threshold": f"{round(convert_from_ms(self.coordinator.extreme_wind_threshold, wind_unit), 1)} {wind_unit}",
            "wind_gust_factor": self.coordinator.wind_gust_factor,
            "midnight_forecast_effective_wind_primary": _forecast_effective_wind('primary_reference'),
            "midnight_forecast_effective_wind_secondary": _forecast_effective_wind('secondary_reference'),
        }

    @property
    def unique_id(self) -> str:
        return f"{self.entry.entry_id}_effective_wind"

class HeatingCorrelationDataSensor(HeatingAnalyticsBaseSensor):
    """Sensor exposing correlation data as attributes for graphing."""

    _attr_name = SENSOR_CORRELATION_DATA
    _attr_icon = "mdi:chart-scatter-plot"
    _attr_entity_category = EntityCategory.DIAGNOSTIC

    @property
    def native_value(self) -> str:
        return "Data"

    @property
    def extra_state_attributes(self):
        raw_data = self.coordinator.data.get(ATTR_CORRELATION_DATA, {})

        # Initialize lists
        categories = {
            "normal": {"x": [], "y": []},
            "high_wind": {"x": [], "y": []},
            "extreme_wind": {"x": [], "y": []},
        }

        # Sort keys
        try:
            sorted_temps = sorted(raw_data.keys(), key=lambda k: int(k))
        except ValueError:
            sorted_temps = sorted(raw_data.keys())

        for temp_str in sorted_temps:
            try:
                temp_val = int(temp_str)
            except ValueError:
                continue

            entry = raw_data[temp_str]
            for cat, lists in categories.items():
                if cat in entry:
                    val = entry[cat]
                    lists["x"].append(temp_val)
                    lists["y"].append(round(val * 24, 2))  # Convert to kWh/day

        attributes = {
            "normal_x": json.dumps(categories["normal"]["x"]),
            "normal_y": json.dumps(categories["normal"]["y"]),
            "high_wind_x": json.dumps(categories["high_wind"]["x"]),
            "high_wind_y": json.dumps(categories["high_wind"]["y"]),
            "extreme_wind_x": json.dumps(categories["extreme_wind"]["x"]),
            "extreme_wind_y": json.dumps(categories["extreme_wind"]["y"]),
        }

        # Add Aux Coefficients if available
        if self.coordinator.model.aux_coefficients:
            aux_x = []
            aux_y = []
            sorted_temps = sorted([int(k) for k in self.coordinator.model.aux_coefficients.keys()])
            for temp in sorted_temps:
                val = self.coordinator.model.aux_coefficients.get(str(temp))
                if val is not None:
                    aux_x.append(temp)
                    aux_y.append(val) # kW impact

            attributes["aux_impact_x"] = json.dumps(aux_x)
            attributes["aux_impact_y"] = json.dumps(aux_y)

        return {**raw_data, **attributes}

    @property
    def unique_id(self) -> str:
        return f"{self.entry.entry_id}_correlation_data"

class HeatingLastHourActualSensor(HeatingAnalyticsBaseSensor):
    """Sensor for Last Hour Actual Consumption."""

    _attr_name = SENSOR_LAST_HOUR_ACTUAL
    _attr_native_unit_of_measurement = UnitOfEnergy.KILO_WATT_HOUR
    _attr_state_class = SensorStateClass.MEASUREMENT
    _attr_icon = "mdi:flash"
    _attr_entity_category = EntityCategory.DIAGNOSTIC

    @property
    def native_value(self) -> float:
        return self.coordinator.data.get(ATTR_LAST_HOUR_ACTUAL, 0.0)

    @property
    def extra_state_attributes(self):
        """Return attributes from the last hourly log."""
        if not self.coordinator.model.hourly_log:
            return {}

        last_entry = self.coordinator.model.hourly_log[-1]
        attributes = {
            "timestamp": last_entry.get("timestamp"),
            "avg_temperature": last_entry.get("temp"),
            "avg_effective_wind": last_entry.get("effective_wind"),
            "learning_status": last_entry.get("learning_status"),
        }

        last_unit_modes = last_entry.get("unit_modes", {}) or {}
        last_heating_kwh = 0.0
        last_cooling_kwh = 0.0
        for eid, kwh in (last_entry.get("unit_breakdown", {}) or {}).items():
            mode = last_unit_modes.get(eid)
            if mode in (MODE_HEATING, MODE_GUEST_HEATING):
                last_heating_kwh += kwh
            elif mode in (MODE_COOLING, MODE_GUEST_COOLING):
                last_cooling_kwh += kwh
        attributes["last_hour_heating_kwh"] = round(last_heating_kwh, 3)
        attributes["last_hour_cooling_kwh"] = round(last_cooling_kwh, 3)
        attributes["last_hour_solar_heating_offset_kwh"] = round(
            last_entry.get("solar_heating_applied_kwh", 0.0), 3
        )
        attributes["last_hour_solar_cooling_load_kwh"] = round(
            last_entry.get("solar_cooling_applied_kwh", 0.0), 3
        )

        # Calculate Top Consumers
        unit_breakdown = last_entry.get("unit_breakdown", {})
        total_kwh = last_entry.get("actual_kwh", 0.0)
        unit_expected = last_entry.get("unit_expected_breakdown", {})
        top_consumers = []

        if unit_breakdown:
            # Filter > 0 and Sort by consumption descending
            filtered_units = [
                (eid, kwh) for eid, kwh in unit_breakdown.items()
                if kwh > 0
            ]

            sorted_units = sorted(
                filtered_units,
                key=lambda item: item[1],
                reverse=True
            )

            # Take top 5
            for entity_id, kwh in sorted_units[:5]:
                state = self.coordinator.hass.states.get(entity_id)
                name = state.name if state else entity_id

                pct = (kwh / total_kwh * 100) if total_kwh > 0 else 0.0
                expected_kwh = unit_expected.get(entity_id, 0.0)

                top_consumers.append({
                    "name": name,
                    "kwh": kwh,
                    "expected_kwh": expected_kwh,
                    "pct_of_total": round(pct, 1)
                })

        if top_consumers:
            attributes["last_hour_top_consumers"] = top_consumers

        # Build last_hour_summary
        formatter = ExplanationFormatter()
        attributes["last_hour_summary"] = formatter.format_last_hour_summary(
            kwh=total_kwh,
            top_consumer_name=top_consumers[0]["name"] if top_consumers else None,
            top_consumer_pct=top_consumers[0]["pct_of_total"] if top_consumers else None
        )

        return attributes

    @property
    def unique_id(self) -> str:
        return f"{self.entry.entry_id}_last_hour_actual"

class HeatingLastHourExpectedSensor(HeatingAnalyticsBaseSensor):
    """Sensor for Last Hour Expected Consumption."""

    _attr_name = SENSOR_LAST_HOUR_EXPECTED
    _attr_native_unit_of_measurement = UnitOfEnergy.KILO_WATT_HOUR
    _attr_state_class = SensorStateClass.MEASUREMENT
    _attr_icon = "mdi:chart-bell-curve"
    _attr_entity_category = EntityCategory.DIAGNOSTIC

    @property
    def native_value(self) -> float:
        return self.coordinator.data.get(ATTR_LAST_HOUR_EXPECTED, 0.0)

    @property
    def extra_state_attributes(self):
        """Return attributes exposing the model parameters used."""
        if not self.coordinator.model.hourly_log:
            return {}

        last_entry = self.coordinator.model.hourly_log[-1]
        expected = last_entry.get("expected_kwh", 0.0)
        solar_impact = self.coordinator.hourly_solar_impact_kwh(last_entry)

        # Base Model = Expected (Net) + Solar Deduction
        # Since solar adjustment is subtracted from base: Corrected = Base - Impact
        base_model = expected + solar_impact

        return {
            "temp_used": last_entry.get("inertia_temp"),
            "wind_bucket_used": last_entry.get("wind_bucket"),
            "solar_deduction_kwh": solar_impact,
            "solar_coefficient": last_entry.get("solar_factor"),
            "base_model_kwh": round(base_model, 3),
        }

    @property
    def unique_id(self) -> str:
        return f"{self.entry.entry_id}_last_hour_expected"

class HeatingLastHourDeviationSensor(HeatingAnalyticsBaseSensor):
    """Sensor for Last Hour Deviation."""

    _attr_name = SENSOR_LAST_HOUR_DEVIATION
    _attr_native_unit_of_measurement = UnitOfEnergy.KILO_WATT_HOUR
    _attr_state_class = SensorStateClass.MEASUREMENT
    _attr_icon = "mdi:delta"
    _attr_entity_category = EntityCategory.DIAGNOSTIC

    @property
    def native_value(self) -> float:
        return self.coordinator.data.get(ATTR_LAST_HOUR_DEVIATION, 0.0)

    @property
    def extra_state_attributes(self):
        # Get last hour data from hourly log (survives restart)
        last_hour_wind_bucket = None
        last_hour_solar_impact = 0.0
        last_hour_aux_impact = 0.0
        last_hour_guest_impact = 0.0
        last_hour_guest_expected = 0.0
        last_hour_solar_heating_offset = 0.0
        last_hour_solar_cooling_load = 0.0
        last_hour_timestamp = None

        if self.coordinator.model.hourly_log:
            last_entry = self.coordinator.model.hourly_log[-1]
            last_hour_wind_bucket = last_entry.get("wind_bucket")
            last_hour_solar_impact = self.coordinator.hourly_solar_impact_kwh(last_entry)
            last_hour_solar_heating_offset = last_entry.get("solar_heating_applied_kwh", 0.0)
            last_hour_solar_cooling_load = last_entry.get("solar_cooling_applied_kwh", 0.0)
            last_hour_aux_impact = last_entry.get("aux_impact_kwh", 0.0)
            last_hour_guest_impact = last_entry.get("guest_impact_kwh", 0.0)
            last_hour_guest_expected = last_entry.get("guest_expected_kwh", 0.0)
            last_hour_timestamp = last_entry.get("timestamp")

        attrs = {
            "percentage": self.coordinator.data.get(ATTR_LAST_HOUR_DEVIATION_PCT, 0.0),
            "last_hour_thermodynamic_gross_kwh": self.coordinator.model.hourly_log[-1].get("thermodynamic_gross_kwh") if self.coordinator.model.hourly_log else None,
            "last_hour_wind_bucket": last_hour_wind_bucket,
            "last_hour_solar_impact_kwh": round(last_hour_solar_impact, 3),
            "last_hour_solar_heating_offset_kwh": round(last_hour_solar_heating_offset, 3),
            "last_hour_solar_cooling_load_kwh": round(last_hour_solar_cooling_load, 3),
            "last_hour_aux_impact_kwh": round(last_hour_aux_impact, 3),
            "last_hour_guest_impact_kwh": round(last_hour_guest_impact, 3),
            "last_hour_guest_expected_kwh": round(last_hour_guest_expected, 3),
            "last_hour_timestamp": last_hour_timestamp,
            "last_hour_expected_kwh": self.coordinator.data.get(ATTR_LAST_HOUR_EXPECTED, 0.0),
            "last_hour_actual_kwh": self.coordinator.data.get(ATTR_LAST_HOUR_ACTUAL, 0.0),
        }

        if self.coordinator.model.hourly_log:
            last_entry = self.coordinator.model.hourly_log[-1]

            # Get raw values
            model_before = last_entry.get("model_base_before")
            model_after = last_entry.get("model_base_after")
            inertia_temp = last_entry.get("inertia_temp")

            attrs["model_updated_temp_category"] = last_entry.get("model_temp_key")

            if model_before is not None:
                attrs["model_value_before"] = f"{model_before:.5f}"
            else:
                attrs["model_value_before"] = None

            if model_after is not None:
                attrs["model_value_after"] = f"{model_after:.5f}"
            else:
                attrs["model_value_after"] = None

            attrs["model_updated"] = last_entry.get("model_updated", False)

            if inertia_temp is not None:
                attrs["inertia_temperature"] = f"{inertia_temp:.2f}"
            else:
                attrs["inertia_temperature"] = None

            # Calculate and format delta
            if model_after is not None and model_before is not None:
                delta = model_after - model_before
                attrs["model_delta"] = f"{delta:+.5f}"
            else:
                attrs["model_delta"] = None

        return attrs

    @property
    def unique_id(self) -> str:
        return f"{self.entry.entry_id}_last_hour_deviation"

class HeatingPotentialSavingsSensor(HeatingDailyTotalSensor):
    """Sensor for Potential Savings (Auxiliary Heating)."""

    _attr_name = "AUX Savings Today"
    _attr_native_unit_of_measurement = UnitOfEnergy.KILO_WATT_HOUR
    _attr_device_class = SensorDeviceClass.ENERGY
    _attr_icon = "mdi:piggy-bank"

    @property
    def native_value(self) -> float:
        """Return Actual Savings (The Reward)."""
        return self.coordinator.data.get("savings_actual_kwh", 0.0)

    @property
    def extra_state_attributes(self):
        # Retrieve computed data
        savings_potential = self.coordinator.data.get(ATTR_POTENTIAL_SAVINGS, 0.0) # This is effectively Theoretical Max

        # Theoretical Max = Full Day Projection (Whole Day)
        theoretical_max = savings_potential

        # Current Savings Rate (kW)
        current_rate_kw = self.coordinator.data.get("current_savings_rate")
        if current_rate_kw is None:
             rate_display = "Unknown"
        else:
             rate_display = f"{current_rate_kw} kW"

        # Status
        active = self.coordinator.auxiliary_heating_active
        status = "Active" if active else "Passive"

        # === Detailed Breakdown Implementation ===
        # Retrieve live instantaneous breakdown (from current prediction loop)
        live_breakdown = self.coordinator.data.get("current_unit_breakdown", {})
        potential_breakdown = self.coordinator.data.get("potential_savings_breakdown", {})

        # Global Totals (Daily)
        model_total_aux_kwh = self.coordinator.data.get("accumulated_aux_impact_kwh", 0.0)

        # Retrieve Daily + Current Hour Accumulations
        daily_accum = self.coordinator._daily_aux_breakdown
        current_accum = self.coordinator._collector.aux_breakdown

        unit_breakdown_list = []
        global_allocated_sum = 0.0
        global_unassigned_sum = 0.0

        # Calculate time fraction for mean power calculation
        now = dt_util.now()
        # Use float minutes for higher precision (User request: fix inaccurate time division)
        minutes_passed = now.minute + (now.second / 60.0)
        # Avoid division by zero or extremely small numbers (use 6 seconds as minimum floor to stabilize start of hour)
        minutes_passed = max(0.1, minutes_passed)

        # Calculate sums for the breakdown list
        # We iterate over live_breakdown (all energy sensors) to ensure coverage
        for entity_id, stats in live_breakdown.items():
            # Filter: Only show if in Aux Affected Entities
            if self.coordinator.aux_affected_entities and entity_id not in self.coordinator.aux_affected_entities:
                continue

            state = self.coordinator.hass.states.get(entity_id)
            name = state.name if state else entity_id

            # Instantaneous values (Use Potential Breakdown if available to show "Current Savings Rate" breakdown)
            # This ensures the list aligns with 'current_savings_rate_kw' even when Passive.
            pot_stats = potential_breakdown.get(entity_id, {})

            applied_kw = pot_stats.get("aux_reduction_kwh", 0.0) # Rate in kW (Potential)
            overflow_kw = pot_stats.get("overflow_kwh", 0.0) # Rate in kW (Potential)
            clamped = pot_stats.get("clamped", False)

            # Combined Daily Values (History + Current Hour)
            hist_data = daily_accum.get(entity_id, {})
            curr_data = current_accum.get(entity_id, {})

            allocation_kwh = hist_data.get("allocated", 0.0) + curr_data.get("allocated", 0.0)
            overflow_kwh = hist_data.get("overflow", 0.0) + curr_data.get("overflow", 0.0)

            # Calculate Mean Power (kW) from accumulated Energy (kWh) - For Current Hour context
            # Note: mean_allocated_kw logic here is still based on current hour fraction for consistency with "live" feel
            curr_allocation = curr_data.get("allocated", 0.0)
            curr_raw_demand = curr_data.get("allocated", 0.0) + curr_data.get("overflow", 0.0)

            mean_allocated_kw = (curr_allocation / minutes_passed) * 60
            mean_demand_kw = (curr_raw_demand / minutes_passed) * 60

            unit_breakdown_list.append({
                "name": name,
                "mean_allocated_kw": round(mean_allocated_kw, 3), # Mean Power (Current Hour)
                "mean_demand_kw": round(mean_demand_kw, 3), # Mean Power (Current Hour)
                "clamped": clamped,
                "current_rate_w": int(applied_kw * 1000), # Shows Potential Rate
                "overflow_rate_w": int(overflow_kw * 1000) # Shows Potential Overflow Rate
            })

            global_allocated_sum += allocation_kwh
            global_unassigned_sum += overflow_kwh

        # Add Orphaned Global Savings (Not attached to any unit)
        # Sum of Daily (Past Hours) + Current Hour (Live)
        orphaned_daily = getattr(self.coordinator, "_daily_orphaned_aux", 0.0)
        orphaned_live = getattr(self.coordinator._collector, "orphaned_aux", 0.0)

        global_unassigned_sum += (orphaned_daily + orphaned_live)

        # Determine Status
        status_flag = "balanced"
        if global_unassigned_sum > 0.01:
            status_flag = "partial_overflow"
        if global_unassigned_sum > 0.5: # Arbitrary threshold for critical
            status_flag = "critical_leak"

        # Detailed Aux Learning (Moved from Deviation sensors)
        learning_diagnostics = {}
        if self.coordinator.model.hourly_log:
            last_entry = self.coordinator.model.hourly_log[-1]
            learning_diagnostics["last_hour_learning_status"] = last_entry.get("learning_status", "unknown")
            learning_diagnostics["aux_model_updated"] = last_entry.get("aux_model_updated", False)

            aux_before = last_entry.get("aux_model_before")
            aux_after = last_entry.get("aux_model_after")

            if aux_before is not None:
                learning_diagnostics["aux_model_value_before"] = f"{aux_before:.5f}"
            else:
                learning_diagnostics["aux_model_value_before"] = None

            if aux_after is not None:
                learning_diagnostics["aux_model_value_after"] = f"{aux_after:.5f}"
            else:
                learning_diagnostics["aux_model_value_after"] = None

            if aux_after is not None and aux_before is not None:
                aux_delta = aux_after - aux_before
                learning_diagnostics["aux_model_delta"] = f"{aux_delta:+.5f}"
            else:
                learning_diagnostics["aux_model_delta"] = None

        return {
            # New Core Attributes
            "theoretical_max_savings": round(theoretical_max, 3),
            "current_savings_rate_kw": rate_display,
            "status": status,

            # Proposed Extension Attributes
            "model_total_aux_kwh": round(model_total_aux_kwh, 3),
            "allocated_total_kwh": round(global_allocated_sum, 3),
            "unassigned_kwh": round(global_unassigned_sum, 3),
            "leak_status": status_flag,
            "unit_breakdown": unit_breakdown_list,

            # Legacy / Debug / Detailed Attributes
            "auxiliary_heating_active": active,
            "aux_hours_today": self.coordinator.data.get("savings_aux_hours_today", 0.0),
            "aux_hours_list": self.coordinator.data.get("savings_aux_hours_list", []),

            # Learning Diagnostics
            **learning_diagnostics
        }

    @property
    def unique_id(self) -> str:
        return f"{self.entry.entry_id}_potential_savings"

class HeatingDeviceDailySensor(HeatingDailyTotalSensor):
    """Sensor for individual device daily consumption."""

    _attr_native_unit_of_measurement = UnitOfEnergy.KILO_WATT_HOUR
    _attr_device_class = SensorDeviceClass.ENERGY
    _attr_icon = "mdi:flash-outline"
    _attr_entity_category = EntityCategory.DIAGNOSTIC

    def __init__(self, coordinator: HeatingDataCoordinator, entry: ConfigEntry, source_entity_id: str) -> None:
        """Initialize the sensor."""
        super().__init__(coordinator, entry)
        self.source_entity_id = source_entity_id
        state = self.coordinator.hass.states.get(source_entity_id)
        friendly_name = state.name if state else source_entity_id
        self._attr_name = f"{friendly_name} Daily"
        self._attr_unique_id = unit_unique_ids(entry.entry_id, source_entity_id)["daily"]

        # State for throttling
        self._last_reported_power = 0.0
        self._last_power_update = None

    @property
    def native_value(self) -> float:
        """Return the state."""
        return round(self.coordinator.data.get("daily_individual", {}).get(self.source_entity_id, 0.0), 3)

    @property
    def extra_state_attributes(self):
        """Return attributes for per-unit correlation and current status."""
        attrs = {}

        # 1. Current Conditions & Prediction (Moved to top as requested)
        # Re-calculate current conditions for this unit
        inertia_temp = self.coordinator._calculate_inertia_temp()
        eff_wind = self.coordinator.data.get("effective_wind", 0.0)

        if inertia_temp is not None:
            temp_current = round(inertia_temp, 1)
            temp_key_current = str(int(round(inertia_temp)))
        else:
            # Fallback
            temp_current = None
            temp_key_current = "0"

        # Wind Bucket
        wind_bucket_current = self.coordinator._get_wind_bucket(eff_wind)
        attrs["wind_bucket_current"] = wind_bucket_current

        # Prediction
        predicted_hourly = 0.0
        if temp_current is not None:
             predicted_hourly = self.coordinator._get_predicted_kwh_per_unit(
                 self.source_entity_id, temp_key_current, wind_bucket_current, temp_current
             )

        attrs["predicted_hourly_current"] = round(predicted_hourly, 3)

        # Throttled Power Update
        current_power = self.coordinator.calculate_unit_rolling_power_watts(self.source_entity_id)
        now = dt_util.now()
        should_update = False

        # 1. Update on hour change
        if self._last_power_update is None or now.hour != self._last_power_update.hour:
            should_update = True
        # 2. Update on significant change (> 5%) or non-zero transition
        elif self._last_reported_power == 0:
            if abs(current_power) > 0:
                should_update = True
        else:
            change_pct = abs(current_power - self._last_reported_power) / self._last_reported_power
            if change_pct > 0.05:
                should_update = True

        if should_update:
            self._last_reported_power = current_power
            self._last_power_update = now

        attrs["average_power_current"] = self._last_reported_power

        # Theoretical Daily Consumption (Option A: Forecast Today for this unit)
        # We replace the naive "Current Rate * 24" projection with the proper full-day forecast
        # which accounts for actuals so far + forecast for remainder of day.
        # As per PR feedback, we return None (Unknown) if the forecast is unavailable
        # instead of falling back to a misleading linear projection.
        unit_forecast = self.coordinator.data.get("forecast_today_per_unit", {}).get(self.source_entity_id)
        attrs["theoretical_daily_consumption"] = unit_forecast

        # Metadata
        if self.coordinator.model.hourly_log:
             attrs["last_learning_update"] = self.coordinator.model.hourly_log[-1]["timestamp"]
        else:
             attrs["last_learning_update"] = None

        # 2. Correlation Data (Moved to bottom)
        unit_data = self.coordinator.model.correlation_data_per_unit.get(self.source_entity_id, {})

        # Calculate Total Observations (Training Hours)
        unit_counts = self.coordinator.model.observation_counts.get(self.source_entity_id, {})
        total_observations = 0
        for temp_counts in unit_counts.values():
            for count in temp_counts.values():
                total_observations += count

        for temp_key, buckets in unit_data.items():
            try:
                temp_int = int(temp_key)
                if temp_int < 0:
                    prefix = f"correlation_minus_{abs(temp_int)}"
                else:
                    prefix = f"correlation_{temp_int}"
            except ValueError:
                continue

            for bucket, kwh in buckets.items():
                key_daily = f"{prefix}_{bucket}_daily"
                attrs[key_daily] = round(kwh * 24, 3)

        attrs["correlation_data_points"] = total_observations

        # 3. Solar coefficients and learning state (#862 suite)
        # Exposes per-unit solar state so users can inspect what each unit
        # has learned from sun observations.  Values come from live in-memory
        # state (no 30-day log iteration) so the attribute update is O(1).
        # Mode-stratified per #868: the displayed coefficient reflects the
        # unit's CURRENT mode (heating or cooling).  When the unit transitions
        # mode, the displayed regime follows naturally on the next update.
        unit_mode = self.coordinator.get_unit_mode(self.source_entity_id)
        # Only expose coefficient attributes when an actual learned value
        # exists for this regime — defaults from
        # ``calculate_unit_coefficient`` are not user-visible state.
        # Regime selector matches ``solar.calculate_unit_coefficient`` and
        # ``learning._solar_coeff_regime``: GUEST_COOLING routes to the
        # cooling regime, GUEST_HEATING / OFF / DHW / unknown to heating.
        # An earlier ``unit_mode == "cooling"`` shortcut here misrouted
        # guest_cooling units to the heating regime, surfacing wrong
        # coefficients + dead-zone state in device-daily attributes.
        learned_entry = self.coordinator.model.solar_coefficients_per_unit.get(
            self.source_entity_id
        )
        regime_key = (
            "cooling"
            if unit_mode in (MODE_COOLING, MODE_GUEST_COOLING)
            else "heating"
        )
        learned_regime = None
        if isinstance(learned_entry, dict):
            candidate = learned_entry.get(regime_key)
            if isinstance(candidate, dict) and any(
                candidate.get(k) for k in ("s", "e", "w")
            ):
                learned_regime = candidate
        solar_coeff = learned_regime
        if isinstance(solar_coeff, dict):
            attrs["solar_coefficient_s"] = round(solar_coeff.get("s", 0.0), 4)
            attrs["solar_coefficient_e"] = round(solar_coeff.get("e", 0.0), 4)
            attrs["solar_coefficient_w"] = round(solar_coeff.get("w", 0.0), 4)

            # Instantaneous solar impact for this unit: coeff · effective_vector.
            # Display-level estimate — the hour-boundary prediction path uses
            # potential (pre-screen) vector and the coefficient absorbs average
            # transmittance per direction, so this can differ by a few percent
            # when instantaneous screen position deviates from the coefficient's
            # baked-in average.  Sufficient for UI.
            sv_s = self.coordinator.data.get("solar_vector_s", 0.0)
            sv_e = self.coordinator.data.get("solar_vector_e", 0.0)
            sv_w = self.coordinator.data.get("solar_vector_w", 0.0)
            impact = self.coordinator.solar.calculate_unit_solar_impact(
                (sv_s, sv_e, sv_w), solar_coeff
            )
            if isinstance(impact, (int, float)):
                attrs["solar_impact_current_kwh"] = round(impact, 3)

                # Saturation: what fraction of this unit's dark-equivalent
                # demand is currently being covered by solar.
                # predicted_hourly + impact = dark-equivalent base.
                if isinstance(predicted_hourly, (int, float)):
                    dark_equivalent = predicted_hourly + impact
                    if dark_equivalent > 0.01:
                        attrs["solar_impact_saturation_pct"] = round(
                            100.0 * impact / dark_equivalent, 1
                        )
                    else:
                        attrs["solar_impact_saturation_pct"] = 0.0

        # Learning state: single string that summarises cold-start vs
        # NLMS-converged vs dead-zone-warning.  Mode-stratified per #868 —
        # the displayed state reflects the unit's CURRENT mode regime
        # (heating or cooling).  Buffer and dead-zone counters are keyed
        # per (entity, regime).  Regime selector matches the coefficient
        # lookup above so GUEST_COOLING surfaces cooling-regime state.
        regime_for_status = (
            "cooling"
            if unit_mode in (MODE_COOLING, MODE_GUEST_COOLING)
            else "heating"
        )
        buf_entry = self.coordinator._learning_buffer_solar_per_unit.get(
            self.source_entity_id
        )
        if isinstance(buf_entry, dict):
            buffer = buf_entry.get(regime_for_status, [])
        else:
            buffer = []
        dead_zone_count = self.coordinator.learning._dead_zone_counts.get(
            (self.source_entity_id, regime_for_status), 0
        )
        if not isinstance(dead_zone_count, int):
            # Mocked coordinator in tests returns MagicMock; treat as 0.
            dead_zone_count = 0
        # Coefficient "present" iff the active regime has any non-zero entry.
        # ``solar_coeff`` was resolved via calculate_unit_coefficient above —
        # which returns the regime's dict when learned, or the default.
        # Treat default-only (no learned coefficient saved) as cold-start by
        # checking the raw coordinator state.
        regime_entry = self.coordinator.model.solar_coefficients_per_unit.get(
            self.source_entity_id, {}
        )
        if isinstance(regime_entry, dict) and isinstance(
            regime_entry.get(regime_for_status), dict
        ):
            stored = regime_entry[regime_for_status]
            coeff_present = any(stored.get(k) for k in ("s", "e", "w"))
        else:
            coeff_present = False
        buffer_len = len(buffer) if isinstance(buffer, (list, tuple)) else 0

        is_solar_affected_fn = getattr(
            self.coordinator, "is_solar_affected", None
        )
        if callable(is_solar_affected_fn) and not is_solar_affected_fn(
            self.source_entity_id
        ):
            # Entity is outside CONF_SOLAR_AFFECTED_ENTITIES — solar learning
            # is intentionally disabled for it, so "cold_start" would be
            # misleading (it will never warm up).
            attrs["solar_learning_status"] = "not_applicable"
        elif not coeff_present and buffer_len == 0:
            attrs["solar_learning_status"] = "cold_start"
        elif not coeff_present:
            # In cold-start buffer accumulation, pre-Cramer.
            attrs["solar_learning_status"] = f"buffering_{buffer_len}/{LEARNING_BUFFER_THRESHOLD}"
        elif dead_zone_count >= 10:
            # Dead-zone threshold is SOLAR_DEAD_ZONE_THRESHOLD (15); warn
            # when approaching so users notice before auto-reset fires.
            attrs["solar_learning_status"] = f"dead_zone_warning_{dead_zone_count}/{SOLAR_DEAD_ZONE_THRESHOLD}"
        else:
            attrs["solar_learning_status"] = "learning"

        return attrs

class HeatingDeviceLifetimeSensor(HeatingAnalyticsBaseSensor):
    """Sensor for individual device lifetime consumption."""

    _attr_native_unit_of_measurement = UnitOfEnergy.KILO_WATT_HOUR
    _attr_state_class = SensorStateClass.TOTAL_INCREASING
    _attr_device_class = SensorDeviceClass.ENERGY
    _attr_icon = "mdi:flash"
    _attr_entity_category = EntityCategory.DIAGNOSTIC

    def __init__(self, coordinator: HeatingDataCoordinator, entry: ConfigEntry, source_entity_id: str) -> None:
        """Initialize the sensor."""
        super().__init__(coordinator, entry)
        self.source_entity_id = source_entity_id
        state = self.coordinator.hass.states.get(source_entity_id)
        friendly_name = state.name if state else source_entity_id
        self._attr_name = f"{friendly_name} Lifetime"
        self._attr_unique_id = unit_unique_ids(entry.entry_id, source_entity_id)["lifetime"]
        self._last_reported_value = 0.0

    @property
    def native_value(self) -> float:
        """Return the state.

        Throttled to update only on significant changes (>= 0.1 kWh) to reduce DB bloat.
        Rounds to 1 decimal place.
        """
        current = self.coordinator.data.get("lifetime_individual", {}).get(self.source_entity_id, 0.0)

        if abs(current - self._last_reported_value) >= 0.1:
            self._last_reported_value = current

        return round(self._last_reported_value, 1)


# HeatingModelComparisonBaseSensor and derived classes moved to .sensors.comparison


class HeatingThermalStateSensor(HeatingAnalyticsBaseSensor):
    """Sensor for the building's Thermal State.

    Exposes the inertia-weighted effective temperature used for predictions,
    along with thermal lag and trend analysis.
    """

    _attr_name = SENSOR_THERMAL_STATE
    _attr_native_unit_of_measurement = UnitOfTemperature.CELSIUS
    _attr_state_class = SensorStateClass.MEASUREMENT
    _attr_device_class = SensorDeviceClass.TEMPERATURE
    _attr_icon = "mdi:thermometer-chevron-up"
    # One value per hour of the inertia kernel (up to 5 × tau), rewritten
    # every update: shown on the entity, kept out of the recorder.
    _unrecorded_attributes = frozenset({"inertia_history", "weights"})

    @property
    def native_value(self) -> float | None:
        """Return the effective temperature."""
        data = self.coordinator.data.get("thermal_state", {})
        return data.get("effective_temperature")

    @property
    def extra_state_attributes(self):
        """Return rich thermal attributes."""
        attrs = self.coordinator.data.get("thermal_state", {}).copy()

        now = dt_util.now()
        primary_item = self.coordinator.forecast.get_forecast_for_hour(now, source='primary_reference')
        secondary_item = self.coordinator.forecast.get_forecast_for_hour(now, source='secondary_reference')
        attrs["midnight_forecast_temp_primary"] = float(primary_item["temperature"]) if primary_item and "temperature" in primary_item else None
        attrs["midnight_forecast_temp_secondary"] = float(secondary_item["temperature"]) if secondary_item and "temperature" in secondary_item else None

        return attrs

    @property
    def unique_id(self) -> str:
        """Return a unique ID."""
        return f"{self.entry.entry_id}_thermal_state"


class HeatingWeekAheadForecastSensor(HeatingAnalyticsBaseSensor):
    """Sensor for 7-Day Week Ahead Forecast."""

    _attr_name = SENSOR_WEEK_AHEAD_FORECAST
    _attr_native_unit_of_measurement = UnitOfEnergy.KILO_WATT_HOUR
    _attr_state_class = SensorStateClass.MEASUREMENT
    _attr_icon = "mdi:calendar-week"

    def _get_week_ahead_stats(self) -> dict:
        """Get week ahead stats with hour-based caching."""
        now = dt_util.now()

        # Check cache
        if (
            self._cached_stats
            and self._cached_time
            and self._cached_time.hour == now.hour
            and self._cached_time.date() == now.date()
        ):
            return self._cached_stats

        try:
            stats = self.coordinator.forecast.calculate_week_ahead_stats()
            self._cached_stats = stats
            self._cached_time = now
            return stats
        except (TypeError, KeyError, AttributeError) as e:
            _LOGGER.error("Error calculating week ahead forecast: %s", e)
            return {
                "total_kwh": 0.0,
                ATTR_WEEKLY_SUMMARY: "Error calculating forecast"
            }

    @property
    def native_value(self) -> float:
        """Return total predicted energy for next 7 days."""
        stats = self._get_week_ahead_stats()
        return stats.get("total_kwh", 0.0)

    @property
    def extra_state_attributes(self):
        """Return rich forecast attributes."""
        stats = self._get_week_ahead_stats()
        # Filter out the main state value to avoid duplication if desired,
        # but keep other relevant stats.
        return {k: v for k, v in stats.items() if k != "total_kwh"}

    @property
    def unique_id(self) -> str:
        return f"{self.entry.entry_id}_week_ahead_forecast"


class HeatingAnalyticsComparisonSensor(HeatingAnalyticsBaseSensor):
    """Sensor for displaying period comparison data."""

    _attr_name = SENSOR_PERIOD_COMPARISON
    _attr_icon = "mdi:compare"
    _attr_entity_category = EntityCategory.DIAGNOSTIC

    @property
    def native_value(self) -> str:
        """Return the state of the sensor."""
        last_comparison = self.coordinator.data.get("last_comparison")
        if last_comparison:
            p1_start = last_comparison.get("period_1", {}).get("start_date")
            p2_start = last_comparison.get("period_2", {}).get("start_date")
            if p1_start and p2_start:
                return f"Comparing {p1_start} to {p2_start}"
        return "No comparison run"

    @property
    def extra_state_attributes(self):
        """Return the state attributes."""
        comparison = self.coordinator.data.get("last_comparison")
        if not comparison:
            return None

        attrs = dict(comparison)
        formatter = ExplanationFormatter()
        attrs["comparison_summary"] = formatter.format_comparison_summary(comparison)
        return attrs

    @property
    def unique_id(self) -> str:
        """Return a unique ID."""
        return f"{self.entry.entry_id}_period_comparison"


class HeatingDailyLearningSensor(HeatingAnalyticsBaseSensor):
    """Diagnostic sensor exposing Daily Learning Mode state and the learned U-coefficient."""

    _attr_name = SENSOR_DAILY_LEARNING
    _attr_icon = "mdi:calendar-sync"
    _attr_entity_category = EntityCategory.DIAGNOSTIC

    @property
    def native_value(self):
        u = self.coordinator.model.learned_u_coefficient
        if u is None:
            return None
        return round(u, 4)

    @property
    def native_unit_of_measurement(self) -> str:
        return "kWh/TDD"

    @property
    def extra_state_attributes(self):
        return {
            "last_midnight_indoor_temp": self.coordinator._last_midnight_indoor_temp,
            "thermal_mass_kwh_per_degree": self.coordinator.thermal_mass_kwh_per_degree,
            "indoor_temp_sensor": self.coordinator.indoor_temp_sensor,
            "learning_rate": self.coordinator.learning_rate,
        }

    @property
    def unique_id(self) -> str:
        return f"{self.entry.entry_id}_daily_learning"
