# Heating Analytics Design Documentation

> **Note:** This document outlines the architectural design and logical models of the Heating Analytics integration. It is intended for developers and system architects to understand the *why* and *how* behind the code.

## 1. Architectural Overview

The integration follows a **Coordinator-Manager** pattern to handle complexity and ensure separation of concerns. The system operates on a rigorous thermodynamic model rather than simple linear regression.

```mermaid
graph TD
    Sensors[HA Sensors] --> Coordinator
    Weather[Weather Providers] --> Coordinator

    Coordinator[HeatingDataCoordinator] --> Hourly[HourlyProcessor]
    Coordinator --> Daily[DailyProcessor]
    Coordinator --> Collector[ObservationCollector]
    Collector -- "HourlyObservation" --> Learning[LearningManager]
    Coordinator -- "ModelState" --> Statistics[StatisticsManager]
    Coordinator -- "ModelState" --> Forecast[ForecastManager]
    Coordinator --> Solar[SolarCalculator]
    Coordinator --> Storage[StorageManager]

    Statistics --> Output[Sensor State]
    Forecast --> Output

    subgraph "Core Logic"
    Statistics -- "Thermodynamics" --> Model[Global Energy Model]
    Learning -- "Hourly EMA / NLMS / Tobit" --> Model
    Learning -- "Daily Strategies" --> Model
    Solar -- "3D / 4D potential" --> Model
    end
```

### Data Contracts (`observation.py`)

The observation → learning pipeline communicates through explicit typed contracts:

*   **`HourlyObservation`** (frozen dataclass): Immutable snapshot of one completed hour — weather averages, energy totals, per-unit breakdowns, aux/solar state, and the irradiance averages the 4D solar model uses (`dni_avg`, `dhi_avg`, `ghi_avg`, `cloud_avg`). Produced by `ObservationCollector` at each hour boundary.
*   **`ModelState`** (dataclass): Reference-based view of the learned model — correlation tables, aux/solar coefficients, learning buffers, the Tobit live learner's running statistics. Consumers read via `coordinator.model`; only the learning layer mutates the underlying dicts.
*   **`LearningConfig`** (frozen dataclass): Per-hour learning settings — rates, eligibility flags, service dependencies, the Tobit live-learner scope and the 4D-primary read-path flag.
*   **`LearningStrategy`** (protocol): Per-unit strategy for daily learning with two implementations: `DirectMeter` (actual per-hour kWh) and `WeightedSmear` (COP-corrected synthetic baseline from Track C). Both implementations perform mode filtering (#789): units in `MODES_EXCLUDED_FROM_GLOBAL_LEARNING` (OFF, DHW, Guest) return `None` for that hour. Cooling participates in the global model with correct solar normalization (#801).
*   **`CopParams`** (TypedDict in `thermodynamics.py`): MPC COP model parameters — `eta_carnot` and `lwt` (required), `f_defrost`, `defrost_temp_threshold`, `defrost_rh_threshold` (optional with defaults).

### Components

1.  **HeatingDataCoordinator (`coordinator.py`):**
    *   **Role:** The Central Nervous System.
    *   **Duty:** Orchestrates the 1-minute update loop, dispatches data to managers, and exposes learned model state via the `coordinator.model` property (backed by `ModelState` with live references). Hour-boundary processing is delegated to `HourlyProcessor` (`hourly_processor.py`: closing the hour, gap fills, solar battery updates, building the `HourlyObservation`, the hourly log entry) and midnight processing to `DailyProcessor` (`daily_processor.py`: daily aggregation, Track B / C dispatch, backfill).
    *   **Key Behavior:** Handles "Smart Merging" of data gaps (e.g., if HA restarts) using persisted snapshots.
    *   **Other engines:** `RetrainEngine` (`retrain.py`, replay and dry run), `balance_point.py` (`calibrate_balance_point`), `heat_source.py` (heat-source type per unit), `diagnostics.py` (`diagnose_model` / `diagnose_solar`), `repairs.py` (the irradiance-outage repair).

2.  **ObservationCollector (`observation.py`):**
    *   **Role:** The Scribe.
    *   **Duty:** Owns all hour-scoped mutable accumulators (weather, energy, per-unit deltas). Provides `accumulate_weather()`, `accumulate_expected()`, and atomic `reset()`. Eliminates the class of restart bugs caused by forgetting to zero individual fields.

3.  **StatisticsManager (`statistics.py`):**
    *   **Role:** The Physicist.
    *   **Duty:** Calculates thermodynamic power predictions, deviations, and efficiencies.
    *   **Key Innovation:** **Regime-Aware Prediction** (see below). It treats "Cold" days (physics-dominated) differently from "Mild" days (noise-dominated).
    *   **Model Access:** Reads learned state via `self.coordinator.model.correlation_data`, not direct private fields.

4.  **ForecastManager (`forecast.py`):**
    *   **Role:** The Oracle.
    *   **Duty:** Manages future predictions and "What If" scenarios.
    *   **Key Innovation:** **Shadow Forecasting**. It tracks the accuracy of multiple weather sources (Primary vs. Secondary) *simultaneously*, allowing users to validate a new weather provider without switching the active control logic.

5.  **LearningManager (`learning.py`):**
    *   **Role:** The Student.
    *   **Duty:** Updates the energy model based on observed performance.
    *   **Interface:** `process_learning(obs: HourlyObservation, model: ModelState, config: LearningConfig)` — three typed objects instead of ~30 loose parameters.
    *   **Key Behavior:** Uses **Exponential Moving Average (EMA)** to gently adapt the model over time, preventing single-day anomalies from corrupting long-term stats, with each hour's step scaled by its signal-to-noise weight (see Solar Modeling). Solar coefficients are learned by NLMS, a censoring-aware Tobit estimator and a one-sided inequality learner for hours the sun shut a unit off. It also enforces **Purity Guards** (ignoring data during Guest Mode or mixed heating/cooling usage).

6.  **SolarCalculator (`solar.py`):**
    *   **Role:** The Astronomer.
    *   **Duty:** Calculates sun position, air-mass and cloud attenuation, the 3D (south / east / west) and 4D (plus diffuse) solar potential, per-direction screen transmittance and direct-beam obstruction gates, and reads each unit's **Solar Coefficient** (how well it captures that potential).

7.  **StorageManager (`storage.py`):**
    *   **Role:** The Librarian.
    *   **Duty:** Handles JSON persistence, schema migrations (e.g., HDD -> TDD), backfilling missing metadata, and validation of every file path a service or the CSV log writes to (see Section 5). Canonical write-path for all model state.
    *   **Data Lifecycle:** Manages the promotion of high-resolution `hourly_log` data into aggregated `daily_history` summaries. Hourly log retention is user-configurable (90 / 180 / 365 days, or Archive; default 90). With Archive, old hours are moved to compressed files by `hourly_archive.py` (see Section 5). Daily history grows indefinitely (~200 bytes/day) with no retention limit.

---

## 2. Core Logic & Models

### A. Thermal Degree Days (TDD)
Unlike traditional systems that split Heating Degree Days (HDD) and Cooling Degree Days (CDD), this system uses a unified **Thermal Degree Day** metric.

*   **Formula:** `TDD = |Balance_Point - Effective_Temperature| / 24`
*   **Why:** A well-insulated house behaves symmetrically: deviation from the balance point requires energy, whether it's heating or cooling. This allows a single continuous model curve.
*   **Stored degree-days stay at the balance point they were logged under.** Each hour's TDD is written with the balance point in force at that hour, and every `daily_history` day records the balance point its TDD was summed at (`None` when its hours were logged under more than one). After a balance-point change no reader combines a stored TDD with the new value: `helpers.daily_tdd_at_balance_point` uses the stored value while it matches and otherwise recomputes from the day's hourly temperatures. Storage v10 stamped existing days from their own evidence.
*   **Hours are keyed on instants.** The hour boundary and every join of hourly entries compare UTC instants, never the local hour number, so the repeated hour on the autumn clock change is an hour of its own (25 entries that day). The 24-slot `hourly_vectors` fold the two passes into one slot and record it in `hourly_vectors["hours"]`, and every reader weights a slot by the clock hours it covers.
*   **Checking the balance point:** `calibrate_balance_point` fits a change-point model to the last 365 days of daily heating energy — a flat floor above the balance point and a rising arm below it, with the day's sun (and yesterday's stored sun) shifting the balance point and a heat pump COP slope `κ` bending the arm — weighted by a fitted variance model. It suggests a new value only when several independent checks agree and never writes it; the balance point is changed in the reconfigure flow.

### B. Inertia & Effective Temperature
Buildings do not react instantly to outside air temperature. The system calculates an **Effective Temperature** using a causal exponential-decay kernel — physically equivalent to the steady-state response of a first-order RC thermal circuit. This value is exposed via the **Thermal State Sensor** for external automations.

*   **Model:** Each hour's outdoor temperature is weighted by `e^(-t/τ)`, where `t` is how many hours ago it was and `τ` (tau) is the user-configured time constant. The most recent hour always carries the highest weight; influence decays monotonically going back in time, never peaking in the middle. The kernel window is `min(5×τ, 168)` hours, which captures ≥ 99 % of the total weight.

*   **Default τ = 4 hours:** Suitable for a typical well-insulated residential building. The effective temperature is a blend of roughly the last 20 hours, with the past 4 hours dominating.

*   **Configurable τ:** A 1–24 h slider in the config flow. Low values (1–2 h) suit poorly insulated structures or lightweight construction; high values (12 h and up) suit high thermal mass (concrete, passive house). Installations configured with the former named profiles read `fast` as 2 h and `slow` as 12 h. `calibrate_inertia` recommends a value from the data.

*   **Gaps, not age, cut the history.** Each reading takes the kernel weight of its age, and the weights used are normalised, so a missing hour drops out instead of shifting older readings forward. History stops only at a gap longer than τ (a downtime is a thermal discontinuity).

*   **One axis for every path.** Live learning, prediction, forecast, retrain and the calibration services all compute the effective temperature with `helpers.weighted_inertia`, so the model is taught on the same temperature it is asked about. Until 1.3.16 live learning kept only the newest τ − 1 hours of the kernel and retrain used a flat 4-hour mean. Replays recompute each logged hour's effective temperature at the current τ; the logged value is a record of the time, not an input.

*   **Design Rule:** `NEVER` use future data (forecasts) to calculate inertia for the past. This prevents data leakage in the learning model.

### C. Regime-Aware Prediction
The system changes its prediction strategy based on the severity of the weather ("Regimes").

1.  **Cold Regime (TDD > 4.0):**
    *   **Physics Dominates:** Heat loss is linear and predictable.
    *   **Strategy:** Skips neighbor averaging entirely and forces **Ratio Extrapolation** (`New_Energy = Neighbor_Energy * (New_TDD / Neighbor_TDD)`). This is unconditional in Cold regime — the model always scales thermodynamically.
    *   **Constraint:** Strict guard: source delta-T must exceed 1.0 to prevent extrapolation from noisy near-balance data.

2.  **Mild Regime (TDD <= 4.0):**
    *   **Noise Dominates:** Solar, wind, and internal gains (cooking, people) have a huge relative impact.
    *   **Strategy:** Three-step fallback chain: (1) **Nearest Neighbor Averaging** (+/- 1°C, same wind bucket), (2) **Wind Fallback** (same temp, relaxed wind bucket: extreme → high → normal), (3) **Thermodynamic Scaling** as final fallback (guard: source delta-T > 0.5). Neighbor averaging is prioritized because small TDD differences are physically irrelevant but mathematically noisy.

#### Typical Day Normalization
When calculating "Typical Daily Consumption" (Median) for a given temperature, the system applies **Normalization Logic** to ensure all days are comparable.
*   **Old Approach:** Filter out days with Auxiliary usage (discarding data).
*   **New Approach (Normalization):** `Typical = Actual_kWh + Aux_Impact_kWh`.
*   **Why:** This reconstructs what the primary heating system *would have consumed* if the fireplace/heater hadn't been used. This significantly increases the sample size available for statistics, especially in cold weather where auxiliary heat is common.

### D. Solar Modeling (The Kelvin Twist)
Standard solar integration is difficult because "1000W of sun" doesn't mean "1000W of heat" inside. The system employs a sophisticated 3-Zone Geometric Model known as the **Kelvin Twist**:

1.  **Geometric Zones (scalar recommendation path):** Measured from the configured azimuth:
    *   **Direct Zone (0–75°):** A cosine rescaled from full gain to 10 %. The sun is shining into the windows.
    *   **Glancing Zone (75–90°):** 10 % (diffuse). The sun is hitting at an oblique angle.
    *   **Backside Zone (> 90°):** 5 % (diffuse). The sun is behind the building (shadow side).

2.  **Solar Saturation Logic:**
    *   **Thermodynamic Cap:** Solar gain cannot exceed the base heating demand of the house.
    *   **Prevention:** This prevents the model from calculating negative net consumption on sunny winter days, ensuring that "Free Heat" is capped at "Total Heat Needed".

3.  **Decoupled Learning (Signal-to-Noise Weighting):**
    *   The base model learns the raw metered consumption, but each hour's EMA step is scaled by `w = max(0.1, 1 − 3 × solar_factor) × (share of units the sun did not shut off)`. Dark hours drive convergence and sunny hours contribute in proportion to how little the sun disturbs them, so the bucket converges to *dark-equivalent* demand — what prediction subtracts the solar impact from.
    *   Two gated paths use the estimated solar effect: an hour where the sun clipped the whole expected demand is skipped instead of pulling the bucket down, and once a solar coefficient has been learned a bucket below the dark-equivalent target (`actual + solar effect`) is lifted toward it.
    *   **Solar Coefficient Learning:** Sunny hours train the solar coefficients separately (see the signal paths below).

4.  **3D Solar Vector Model (#832):**
    *   The sun's position is decomposed into three non-negative cardinal direction components using `max(0, ...)` basis functions — no manual azimuth input required:
        - **South**: `max(0, -cos(azimuth))` × base_intensity — positive when sun is south of E-W line
        - **East**: `max(0, sin(azimuth))` × base_intensity — positive in morning (azimuth 0–180°)
        - **West**: `max(0, -sin(azimuth))` × base_intensity — positive in afternoon (azimuth 180–360°)
    *   Each unit learns a matching 3D coefficient vector `(Coeff_S, Coeff_E, Coeff_W)` that captures its effective window orientation empirically — one vector per operating regime (`heating` / `cooling`), because each absorbs its own average `1/COP`. All three coefficients are clamped to `>= 0` — this is a true physics invariant (each window direction can only receive solar gain, never produce negative gain).
    *   `Unit_Solar_Impact = Coeff_S × Pot_S + Coeff_E × Pot_E + Coeff_W × Pot_W`  (screen transmittance is implicit in the learned coefficient)
    *   East and West are **orthogonal by construction** — they have disjoint temporal support (E is zero whenever W is non-zero, and vice versa). This gives well-conditioned NLMS learning and clean cold-start least squares without cross-contamination.
    *   Coefficients are learned against the **potential** (pre-screen) solar vector. Because the learning target (`base − actual`) inherently includes the screen effect, each direction's coefficient converges to `physical_window_coeff × avg_transmittance` for *that direction*. Per #826, screen transmittance is per-direction: a configured-screened facade ramps from `SCREEN_DIRECT_TRANSMITTANCE` (0.30) at slider 0% up to 1.0 at slider 100%; an unscreened facade is fixed at 1.0 regardless of slider. The 0.30 is an area-weighted composite, not the screen fabric (about 0.08): typical screened facades carry 10–30 % unscreened glass on doors and smaller windows. `screen_affected_entities` limits the screen effect to the units behind screened windows; the others see 1.0. Closing the south-facade slider therefore does not pull down the model's east-window estimate when only the south facade is screened. Pre-1.3.3 used a single global floor (0.20) which over-coupled the three directions; the legacy fallback (when no screen config is stored) now uses a composite floor of 0.30 representing the typical Nordic mix of partly-screened buildings. Windowless rooms still correctly converge to near-zero coefficients regardless of slider state.
    *   Learning uses **Normalized LMS (NLMS)** instead of standard LMS gradient descent. NLMS divides the step by the input power (`solar_s² + solar_e² + solar_w² + ε`), making convergence rate independent of the solar vector magnitude. This prevents gain-dependent instability where high-solar units oscillate while low-solar units converge. The regularization constant `ε = 0.05` naturally shrinks poorly-constrained components when their signal is weak.
    *   During cold-start (no learned coefficients yet), a 3×3 least squares solver initialises all three coefficients from the first 4 qualifying hours. A collinear fallback handles degenerate cases (e.g. all data from one half of the day). An initial scalar default is decomposed along a 180° (south) assumption until real data replaces it.

5.  **Air Mass Transmittance:**
    *   Solar attenuation at low sun angles is handled by a physics-based Air Mass Transmittance model (`intensity = 0.7 ** (1 / sin(elevation))`), replacing arbitrary elevation cutoff zones.

6.  **Cloud Coverage Model (Kasten & Czeplak 1980):**
    *   `cloud_factor = 1.0 − 0.75 × (cloud_coverage / 100)^3.4`
    *   The original Kasten & Czeplak formula `G/G_clear = 1 − 0.75 × (N/8)^3.4` was calibrated against ground-observed oktas, not satellite-derived percentages. HA weather APIs report model/satellite cloud area fractions (0–100%) which are a related but different quantity. The exponent 3.4 produces a nearly constant bias multiplier (~1.01×) across all cloud levels when applied to API percentages, which is the critical property: a constant bias is cleanly absorbed by the per-unit coefficient, leaving the coefficient to represent window physics rather than cloud-model compensation. A lower exponent (e.g. 1.5) creates a cloud-level-dependent bias (2–39%) that forces the coefficient to track weather patterns instead of building properties.

7.  **Screen Transmittance Floor:**
    *   When solar screens are closed, a screened facade keeps a transmittance of 0.30 (see item 4), and installations without a per-direction screen configuration use a composite floor of 0.30. Besides unscreened glass, this captures physics beyond window transmittance: solar radiation heats exterior walls, roof surfaces, and the ground around the building, transferring heat inward through conduction regardless of screen position. The floor keeps the prediction path responsive to solar conditions even at 0% correction.

8.  **Solar Thermal Battery (EMA model):**
    *   Solar gain is modeled as an exponential moving average: `state = state × decay + solar_impact × (1 − decay)`. This is the exact discrete-time solution of Newton's law of cooling for a first-order thermal system. At steady state, the effective solar impact equals the raw solar input — no amplification. The decay parameter controls only the time constant (how quickly the building releases stored heat).
    *   The previous leaky-integrator formula (`state = state × decay + solar_impact`) amplified the solar signal by `1/(1−decay)`, violating energy conservation. At decay 0.75 this meant 4× amplification; at 0.85, 6.7×. The EMA model eliminates this.
    *   Default decay rate is 0.50 (`SOLAR_BATTERY_DECAY`, half-life about 1 hour). Earlier releases used 0.75 and 0.80 (half-lives of about 2.4 and 3.1 hours). Per-installation calibration via `diagnose_solar` with `apply_battery_decay: true` is recommended; it writes only a value the diagnostic actually recommends.
    *   The `diagnose_solar` calibration sweep tests decay rates 0.50–0.95 against post-sunset residuals using the same EMA formula.

9.  **Solar Model and COP — Deliberate Trade-off:**
    *   The solar model operates entirely in the **electrical** domain (kWh from the meter), but solar gain is a **thermal** phenomenon. The per-unit solar coefficient is therefore not a pure physical constant — it converges to `physical_window_coeff × E[1/COP]`, where the expectation is weighted by qualifying sunny hours. For a typical Norwegian installation this effective COP is ~3.8.
    *   This creates temperature-dependent prediction errors: at cold temperatures (COP=3.0) the model under-credits solar by ~21%; at mild temperatures (COP=4.3) it over-credits by ~13%. However, the base model's temperature buckets absorb the residual through EMA learning — the bucket contamination and the coefficient error cancel to first order. The residual second-order error is ~20 Wh/hour, well below measurement noise.
    *   **Temperature-stratifying the solar coefficient was evaluated and rejected.** Most temperature buckets see only 2–10 qualifying sunny hours per year. NLMS with 3 samples is pure noise. The current design — one coefficient per operating regime (heating / cooling) + bucket absorption of the COP residual within it — is the correct trade-off between model complexity and data availability. Heating and cooling are split because their COPs differ systematically, not by temperature.
    *   The battery decay has a similar COP mismatch: it charges at daytime COP and discharges at evening COP. The error is ~7–21 Wh/hour (0.5–2% of hourly consumption) and is not worth correcting.
    *   The largest COP-related error (~70 Wh) occurs near the balance point on very sunny days, where the coefficient's embedded average COP triggers solar saturation slightly early. This affects ~50–100 hours/year and contributes ~5 kWh annually — negligible against a 15,000–25,000 kWh annual total.
    *   **Total annual impact of COP-blindness: ~15–20 kWh (~0.1%).** No correction is needed. For Track C installations with explicit COP parameters, the solar model could theoretically be enhanced, but the improvement does not justify the complexity.

10. **Solar Coefficient Signal Paths:** Every path writes through one clamp (non-negative, capped), per (unit, regime).
    *   **NLMS** (live): modulating-regime hours, step μ = 0.10, regularisation ε = 0.05. The high-frequency drift correction.
    *   **Inequality learner** (live): hours where the sun shut a unit off say only that the sun covered *at least* the demand. A projected-gradient step enforces `coeff · battery_potential ≥ 0.9 × base` and can only raise a coefficient, never lower it; lowering is NLMS's job. Heating regime and screen-affected units only.
    *   **Tobit live learner** (live, on by default since 1.3.5): a censoring-aware maximum-likelihood estimate over a sliding window, where hours the sun saturated count as a lower bound. A plausibility gate decides per unit whether it or NLMS writes.
    *   **Cold-start least squares**: the first 4 qualifying hours per (unit, regime), 3×3 normal equations, damped by 0.75.
    *   **Offline services:** `batch_fit_solar` (Tobit over the log, blended with the current coefficient), `apply_implied_coefficient` (writes what `diagnose_solar` implies, direction by direction, with a stability guard — for units no learner can fit, such as a Track C heat pump).

11. **Direct-Beam Obstruction Gates:** A fixed overhang or neighbouring building blocks direct sun as a step function of sun elevation, which no single coefficient can reproduce. `fit_solar_obstruction` sweeps a LOW (terrain, neighbours) and a HIGH (overhang) cutoff per unit and facade over the 30-, 60- and 90-day windows and surfaces a suggestion only when it improves the fit by ≥ 30 %, lies in a plausible range (LOW 2–20°, HIGH 20–60°) and agrees across windows. Nothing is written until the user accepts it with `apply_obstruction_gate`. The gate lives in the 4D path only.

12. **4D Solar Model (optional):** A fourth, diffuse component `(S, E, W, diffuse)` from direct and diffuse irradiance: a local GHI sensor (split with the Erbs model) first, then native DNI/DHI from the weather entity, then an estimate from cloud coverage. It learns in parallel with the 3D model at all times and becomes the prediction path only when the user enables it. Without real irradiance data 4D is worse than 3D, so it is never on by default and 3D stays; `diagnose_solar.four_d_readiness` reports whether the input supports it and whether its coefficients have been learned, and a repair notice asks to switch back when the irradiance data disappears.

### E. Auxiliary Heating (Dynamic Coefficients)
For hybrid systems (Heat Pump + Fireplace/Heater), the system does not use a separate "Fireplace Mode" curve. Instead, it learns an **Auxiliary Coefficient**.

*   `Expected_Energy = Base_Model - (Aux_Coefficient * Aux_Duration)`
*   The system learns *how much energy* the auxiliary source saves per minute. This replaces old logic that required a "20% duration threshold" to trigger specific curves.

#### The Kelvin Protocol: Global Authority & Reconciliation
To resolve discrepancies between the Global Model (Top-Down) and the sum of Unit Models (Bottom-Up), the system applies the **Kelvin Protocol Reconciliation**:

1.  **Global Authority (magnitude anchor):** The Global Model is the magnitude anchor for `total_kwh` — corrected only by external factors (solar gain, aux reduction), never replaced by the per-unit base sum. This is the canonical statement of **Component Boundary Invariant #8** in `CLAUDE.md`; see there for the precise formula, the two scale invariants (anchor-scale aux clamp; solar re-saturated against the scaled allocation), and the cold-start fallback. The per-unit sum lacks the global U-curve's self-correction above the balance point — anchoring on it regressed every install's warm-day prediction (#992 c2, restored in #1035).
2.  **Honest reporting, NOT proportional scaling:** Per-unit reductions are reported *as learned* — they are NOT scaled to force their sum to equal the Global target. (This supersedes the earlier "Proportional Scaling" design; scaling masked Track-A-vs-Track-B disagreement instead of surfacing it.) The disagreement is exposed explicitly: `orphaned_aux_savings` (Track A aux > per-entity sum) and `unspecified_kwh` (global anchor vs. per-entity net attribution delta).
3.  **Orphaned Savings:** If global savings cannot be attributed to specific units (e.g., all affected units are off, or list is empty), the savings are tracked as `_accumulated_orphaned_aux`. This ensures that Global Savings are never lost, even if unit attribution is impossible.

> **Note on Reported Savings:** The `accumulated_aux_impact_kwh` sensor strictly reports the **Global Model** value (Total Reduction). The `HeatingPotentialSavingsSensor` breaks this down into `allocated` (Unit Specific) and `unassigned` (Orphaned/Global-Only) savings.

#### Auxiliary Cooldown / Decay Protocol
When auxiliary heating turns off, the building retains heat (thermal mass), causing the heating system to remain idle longer than physics would dictate based on outside temperature. Learning during this "residual heat" period would corrupt the base model (making the house seem magically efficient).

To prevent this, the system implements a **Cooldown State Machine**:

1.  **Trigger:** `auxiliary_heating_active` transitions `True` -> `False`.
2.  **Action:** Learning is **LOCKED** for all units in `aux_affected_entities`.
    *   *Note:* Units NOT in this list continue learning normally (Dual-Track Learning).
3.  **Exit Conditions** (after at least `COOLDOWN_MIN_HOURS`, 2h):
    *   **Time-out:** `COOLDOWN_MAX_HOURS` (6h) elapsed.
    *   **Convergence:** `Actual_Consumption / Expected_Base > COOLDOWN_CONVERGENCE_THRESHOLD` (92%). This means the heating system has "woken up" and is behaving normally again. Waiting for 95% was unnecessarily conservative for radiant heat sources that linger well beyond the active burn period.

#### Auxiliary Conservation Strategy
When a heating unit is removed from the 'Aux Affected Entities' list (or replaced), its learned auxiliary coefficient (kW reduction) is not lost. The **Conservation Strategy** (`async_migrate_aux_coefficients`) redistributes this coefficient proportionally to the remaining affected units. This preserves the global energy balance—the house doesn't stop saving energy just because you reconfigured a sensor.

### F. Wind Modeling (Bucket Hierarchy)
Wind has a non-linear effect on heating. The system segments wind conditions into three discrete buckets to learn distinct behaviors:

1.  **Normal Wind:** below the high-wind threshold (default 8.0 m/s).
2.  **High Wind:** from 8.0 m/s up to the extreme-wind threshold (default 10.8 m/s).
3.  **Extreme Wind:** above 10.8 m/s (storm conditions).

Both thresholds are configurable, and `calibrate_wind_thresholds` searches for the pair that fits the history best. Per-unit cooling samples go to a separate `cooling` bucket regardless of wind (see the Mode System below).

**Fallback Hierarchy:**
To prevent dangerous under-estimation during storms (where data might be sparse), the system enforces a hierarchy:
*   **Direct Fallback:** If *Extreme* data is missing, it looks down to *High*, then *Normal*.
*   **Extrapolation:** When extrapolating from a neighbor temperature (thermodynamic scaling), the system uses the best available wind bucket for that neighbor, prioritizing the requested bucket but accepting *harsher* conditions if necessary to avoid returning zero.

### G. Thermal Mass Correction
The daily energy consumption sent to the `LearningManager` is not always a pure reflection of heat loss — some energy may have been used to heat the building mass itself, or the mass may have released stored heat. Without correcting for this, the U-model would learn incorrectly on days with indoor temperature fluctuations.

To solve this, the system calculates a correction once per day before the U-update:

`delta_kwh = thermal_mass_kwh_per_degree * (T_indoor_end - T_indoor_start)`
`adjusted_consumption = measured_consumption - delta_kwh`

- **Rising Indoor Temp:** Heat was bound in the mass. We add it back to the consumption.
- **Falling Indoor Temp:** Mass provided "free" heat. We subtract it.

The user configures `thermal_mass_kwh_per_degree` (electric kWh/°C) using a rule of thumb based on area and an assumed average COP. Because we only have raw electrical kWh and no dynamic COP curve, a fixed factor is the most pragmatic solution. The error is non-systematic (some days over, some under) and averages out in the long-term U-estimate. Setting this to `0.0` disables the correction.

### H. Daily Learning Mode

The primary learning system (Track A) updates the detailed `temp_key × wind_bucket` correlation table every hour. However, hourly learning is unsuitable for some homes:

- **High thermal mass:** Concrete/stone buildings store heat across many hours. An hourly observation window captures too much lag noise for reliable learning.
- **High minimum modulation:** Heat pumps with a high floor on output power cycle on and off at the minimum rate, making any single hour an unreliable sample.

For these cases, the user can enable **Daily Learning Mode** (`daily_learning_mode = True` in config) to activate **Track B** as the exclusive update path.

**When active:**
- Track A is completely blocked from writing to `_correlation_data`. Track B owns the correlation table exclusively.
- Learning fires once per day at midnight, after `_process_daily_data()` has assembled the full day's statistics.
- **Completeness Guard:** Requires at least **22 of 24 hours** to be present in the day log before any update is applied (raised from 20 in v1.2.7).
- **Diagnostic Output:** A dedicated sensor (`heating_analytics_daily_learning`) exposes the learned U-Coefficient (kWh/TDD/day) as its state. This allows for long-term tracking of the building's overall thermal health independent of specific temperature buckets.

**Inputs:**
1. Total measured consumption for the day (`daily_stats["kwh"]`)
2. Total TDD for the day (`daily_stats["tdd"]`)
3. ΔT_indoor (T_indoor at midnight − T_indoor at the previous midnight) — **optional**, only applied when `indoor_temp_sensor` is configured and the readings are available at both midnight boundaries.

**Process:**
If the indoor temperature correction is active, measured consumption is adjusted before use:
`q_adjusted = daily_kwh − (thermal_mass_kWh_per_°C × ΔT_indoor)`

The system then calculates an observed average hourly consumption and writes it into the bucket for the day's (temp, wind) pair using the same EMA formula as Track A, at the user's configured `learning_rate`:
- Cold start: `bucket = q_adjusted / 24`
- Subsequent: `bucket = bucket + learning_rate × (q_adjusted/24 − bucket)`

In parallel, a single global **U-Coefficient** (kWh_el / TDD / day) is updated via EMA at `DEFAULT_DAILY_LEARNING_RATE` (a lower, fixed rate) for long-term drift tracking. This value is exposed by the **Daily Learning diagnostic sensor** (`heating_analytics_daily_learning`) together with `last_midnight_indoor_temp`, `thermal_mass_kwh_per_degree`, `indoor_temp_sensor`, and `learning_rate` as attributes.

**Purity Guards:** Days with Guest Mode, mixed-mode auxiliary usage (20–80%), or active Cooldown are excluded from Track B learning, identical to Track A's guards.

**Indoor temperature sensor:** The sensor is always optional, even in Daily Learning Mode. Users who do not load-shift but still benefit from daily aggregation (due to high thermal mass or minimum modulation) can enable the mode without providing an indoor sensor — thermal mass correction is simply skipped.

**The Data Resolution Trade-off (Diurnal Collapse):**

While Track B resolves the load-shifting and thermal mass phase-shift problems of Track A, it introduces a severe penalty to learning rate across the temperature spectrum.

Track A exploits the natural diurnal temperature swing: a day ranging from 4°C at night to 14°C at noon will populate up to 10 distinct temperature buckets in a single 24-hour period, delivering a broad, well-sampled slice of the heating curve every day.

Track B mathematically collapses this entire swing into a single daily average (e.g., 9°C), yielding one data point per day regardless of the day's thermal range. To populate the bucket for deep-winter conditions (e.g., −10°C), the model must wait for a calendar day whose 24-hour mean reaches −10°C — an event that may occur only a handful of times per season, compared to the many individual overnight hours that reach that temperature under Track A.

In practice this means:
- **Track A:** The heating curve is broadly characterised within 2–4 weeks of varied weather.
- **Track B:** Full characterisation of the heating curve may require an entire heating season.

Track B should therefore be strictly reserved for setups where the underlying building physics — very high concrete/stone thermal mass or high minimum modulation — render hourly observations thermodynamically invalid as individual learning samples. For systems with MPC-based load shifting, **Track C** (see Section I) is the recommended path: it retains Track A's hourly resolution while completely decoupling the model from the MPC's economic scheduling.

### I. Thermodynamic Baseline Engine (Track C — "The Digital Twin")

Track C is a fundamentally different learning paradigm. Where Track A observes the electricity meter and Track B aggregates the same meter into daily totals, Track C **ignores the electricity meter entirely** and instead consumes real thermal production data from an external Model Predictive Control (MPC) integration — specifically `heatpump_mpc`. This makes Track C a **full-fidelity alternative to Track A** that retains hourly resolution while being completely immune to MPC load-shifting.

#### The Problem Track C Solves

When a heat pump is controlled by an MPC to shift consumption to off-peak hours, the electrical meter no longer reflects the building's real-time heat loss. Without correction, a dangerous feedback loop emerges:

1.  MPC shifts 100 % of the day's heating to 03:00 (cheapest electricity).
2.  Track A sees a massive electricity spike at 03:00 and learns "the house loses enormous heat at 03:00".
3.  The next day, the model demands even more heating at 03:00. The model collapses.

Track B mitigates this by collapsing the day to a single data point, but at the cost of severe **Diurnal Collapse** (see Section H): one temperature bucket per day, full heating-season characterisation time. Track C solves the feedback loop without sacrificing hourly resolution.

#### Data Contract with `heatpump_mpc`

Track C depends on a rolling 24–48 hour buffer exposed by the `heatpump_mpc` integration via the `heatpump_mpc.get_sh_hourly` service. Each hourly record has the following structure:

```json
{
  "datetime": "2026-03-29T13:00:00+01:00",
  "kwh_th_sh": 1.87,
  "kwh_el_sh": 0.55,
  "mode": "sh"
}
```

| Field | Description |
|---|---|
| `kwh_th_sh` | Actual thermal energy (kWh) delivered for space heating. Set to `0.0` during DHW hours. |
| `kwh_el_sh` | Electrical energy (kWh) consumed during space-heating windows only. |
| `mode` | `"sh"` (space heating), `"dhw"` (domestic hot water), or `"off"`. |

**Why COP is not stored in the buffer:** The per-hour COP is computed at midnight from the MPC's learned Carnot model parameters (`η_Carnot`, leaving water temperature, defrost penalty) applied to each hour's actual outdoor conditions. This is more accurate than a time-weighted average COP from the buffer, which would be mathematically incorrect for hours with variable compressor load. A secondary `heatpump_mpc.get_cop_params` service provides the model parameters alongside `get_sh_hourly`.

**DHW Mode:** When a given hour is dominated by DHW production, `mode = "dhw"` and `kwh_th_sh = 0.0`. This is the physical truth — zero space heat was delivered. The model does not learn from DHW hours (preventing false "super-insulation" artefacts), but the building's heat loss during those hours is still accounted for in the smearing step.

#### The Midnight Sync

Track C performs its core calculation once per day, after midnight:

1.  **Collect Production:** Fetch the 24-hour thermal buffer from `heatpump_mpc.get_sh_hourly` and COP model parameters from `heatpump_mpc.get_cop_params`. Sum total `kwh_th_sh` and `kwh_el_sh` (SH-mode hours only).
2.  **Calculate Fallback Daily COP:** `daily_avg_cop = sum(kwh_th_sh) / sum(kwh_el_sh)`. Used only when per-hour COP parameters are unavailable. Fallback to `1.0` if the pump was off all day.
3.  **Calculate Theoretical Loss Weights:** For each of the 24 hours, compute a weather-based loss weight from Delta-T, wind bucket multiplier (1.0 / 1.3 / 1.6), and solar factor (including Solar Battery decay residual). These weights express *when* the building needed heat, based purely on physics.
4.  **Smear Thermal Load:** Distribute the total delivered thermal energy proportionally to the loss weights: `smeared_kwh_th[h] = total_kwh_th × (weight[h] / sum_of_weights)`. DHW hours receive their proportional share — the envelope still lost heat to the environment even when the pump was making hot water.
5.  **Convert to Synthetic Electrical Baseline via Per-Hour COP:** Each smeared thermal hour is divided by that hour's actual COP: `synthetic_kwh_el[h] = smeared_kwh_th[h] / COP(T_outdoor[h], RH[h])`. The COP is computed from the MPC's learned parameters: `COP = max(1.0, min(10.0, η_Carnot × T_hot_K / (T_hot_K − T_cold_K) × defrost_factor))`, where `defrost_factor < 1.0` during icing conditions (cold + humid). The COP cap at 10.0 prevents physically unrealistic values when outdoor temperature approaches the leaving water temperature. After per-hour COP division, the 24-hour synthetic total is **renormalized** to match actual metered electrical consumption: `synthetic_kwh_el[h] *= total_kwh_el / sum(synthetic_kwh_el)`. This preserves the per-hour *shape* (cold hours cost more, warm hours cost less) while anchoring the daily sum to metered reality. When MPC COP parameters are unavailable, falls back to daily average COP (where COP cancels mathematically, giving pure weather-weighted redistribution of actual electrical).

#### Why Track C Is a Full Alternative to Track A

The 24 synthetic hourly baselines produced in step 5 carry the same information density as Track A's raw meter observations:

*   Each hour maps to a specific outdoor temperature and wind condition → populates a distinct `temp_key × wind_bucket` cell in the correlation table.
*   A day ranging from 4 °C at night to 14 °C at noon populates up to 10 temperature buckets — identical to Track A.
*   Full heating-curve characterisation requires **2–4 weeks** of varied weather, the same as Track A.

Compare this to Track B, which collapses the same day into a single average temperature (e.g. 9 °C) and yields one data point — requiring an entire heating season for full characterisation.

The critical difference from Track A is the **data source**: Track A reads the electricity meter directly (and is therefore vulnerable to the MPC feedback loop). Track C reads thermally verified production data from `heatpump_mpc` and reconstructs a physically correct electrical baseline that is completely independent of when the MPC chose to run the compressor.

#### Graceful Degradation

The buffer is also fetched at 22:00, 23:00 and 23:55 the evening before, and the midnight sync falls back to the latest of these snapshots when the live call fails. The snapshot is not persisted: a restart between 23:55 and midnight loses it.

If the `heatpump_mpc` service is unavailable at midnight (e.g. integration restart, network issue), Track C falls back to Track B's thermal mass correction for that day. This ensures learning never stalls, at the cost of one day of reduced resolution.

#### Multi-Unit Installations and Per-Unit Learning

In installations with additional heating units (panel heaters, heated cables, secondary heat pumps), Track C combines two data sources to build the global model:

*   **MPC-controlled unit:** Contributes its *synthetic* electrical baseline (weather-smeared via `ThermodynamicEngine`). Its meter data is corrupted by load-shifting and is never used for learning.
*   **Non-MPC units:** Contribute their *actual* hourly electrical consumption from the meter. Their data is ground truth — no load-shifting to correct — regardless of unit type (resistive or variable-COP heat pump). The model learns the resulting `kWh_el` implicitly, including COP variation with temperature.

The per-hour total written to the global model is simply `synthetic_el[h] + actual_el[h]` — both in pure `kWh_el`, both representing the same hour, from different sources appropriate to each unit's data quality.

This is implemented via the **per-unit learning strategy pattern** (`LearningStrategy` protocol in `observation.py`):

*   **`DirectMeter`:** Assigned to non-MPC units. Returns actual per-hour kWh from `hourly_log["unit_breakdown"]`.
*   **`WeightedSmear`:** Assigned to the MPC-managed unit. Returns `track_c_distribution[hour]["synthetic_kwh_el"]` — the COP-corrected synthetic baseline.

The midnight loop in `_apply_strategies_to_global_model()` iterates all unit strategies uniformly: each strategy contributes a kWh value per hour, the sum is written to the correlation table via the standard buffer → jump-start → EMA pipeline. `build_strategies()` auto-assigns strategies from config — no manual per-unit configuration needed.

**Configuration:** When Track C is enabled, the user selects which energy sensor is MPC-managed (`mpc_managed_sensor`). This sensor is excluded from per-unit Track A learning (its meter data is time-shifted). The MPC sensor intentionally has no per-unit model — its forecast share is derived via subtraction (see Forecast Isolation below), not from a dedicated per-unit correlation table.

*   **Per-unit models (Track A):** Continue to learn hourly via the standard buffer → jump-start → EMA pipeline for all *non-MPC* units. The MPC unit's per-unit model is bootstrapped from the global model but does not receive Track A updates (its meter data is corrupted by load-shifting).

#### Forecast Isolation for MPC

The `get_forecast` service accepts an optional `isolate_sensor` parameter. When set, each hourly prediction is transformed from building-total to unit-isolated demand:

```
forecast_for_mpc[h] = max(0, global[h] - Σ per_unit[h] for non-MPC units)
```

This subtraction-based approach minimises error propagation: the bulk of the prediction rests on the robust global model, while per-unit uncertainty is limited to the marginal contribution from secondary sources. The MPC solver receives `kWh_el` that it converts to thermal demand via its own COP — correct precisely because the panel heaters' electrical contribution has already been subtracted.

**Edge case:** When `Σ per_unit_other > global` (transition season, low total demand), the result is clamped to zero — the MPC unit stands idle and secondary units cover all demand.

#### Re-spreading on Retrain

The stored distribution carries the settings of the night it was made (balance point, inertia, wind thresholds, battery decay). `retrain_from_history` and `diagnose_model` therefore spread each stored day again at the current settings, with the same smearing code as the midnight sync, conserving the day's thermal and electrical totals. The stored distribution itself is kept unchanged as the record of what that night learned.

### J. Thermodynamic Reconstruction
When reconstructing historical data (e.g., for model comparison), the system prioritizes **Hourly Vectors** (see Section 5), weighting each slot by the clock hours it covers. If vectors are missing (legacy data), it performs **Thermodynamic Reconstruction**:

*   It recovers the **Effective Temperature** from the stored TDD value, **at the balance point the day recorded** — never at the current one, and not at all for a day that mixes balance points.
*   `Temp_Effective = Recorded_Balance_Point - (TDD * 24 / logged_hours)`, with the sign of the day's regime.
*   This ensures that even scalar historical data respects the thermodynamic conditions under which it was recorded, allowing for accurate re-simulation even if original logs are lost. Combining a stored TDD with the *current* balance point shifted every comparison day by the change in balance point; that is the failure the recorded balance point closes.

### K. Mode System & Building Thermal Regime
*   **Unit modes:** `heating`, `cooling`, `off`, `dhw`, `guest_heating`, `guest_cooling`. `off`, `dhw` and both guest modes are excluded from the global model's learning: their energy is subtracted from the hour before it is learned.
*   **Cooling in the global model:** Cooling hours are learned like heating hours, so each global bucket holds total building consumption and the curve is U-shaped across the balance point. One guard (the BP − 2 shield): when every active unit is cooling and the outdoor temperature is more than 2 °C below the balance point, the global write is skipped — an air conditioner left in cooling mode through winter would otherwise write standby consumption into cold heating buckets.
*   **Per-unit cooling buckets:** A unit's cooling-mode samples go to a dedicated `cooling` wind bucket at every temperature, so cooling standby can never contaminate the unit's heating buckets, and an empty cooling bucket predicts 0 instead of falling back to heating data.
*   **Building thermal regime (reporting only):** `heating`, `cooling`, `mixed` (neither side ≥ 80 % of the energy) or `idle`, weighted by energy, not by unit count. DHW and off units are excluded, guest units count. It is accumulated per completed hour against that hour's modes, persisted per day as `regime_heating_kwh` / `regime_cooling_kwh`, and decides the sign conventions of the explanations; `mixed` makes no directional claim.

### L. Heat-Source Type per Unit
Each unit carries a heat-source class inferred from its own `daily_history`: `reversible_heat_pump` (real heating energy on cold days and cooling energy on warm days), else `outdoor_dependent_cop` or `flat_cop` from the unit's relative COP slope `κ`, fitted with `calibrate_balance_point`'s own sweep. `flat_cop` is direct electric *or* ground source — a constant COP only rescales the heat-loss coefficient. Three checks turn an unclear case into `unknown` rather than a wrong class: the whole supported `κ` set on one side of the boundary, no fitted term at its limit, and the same curve without the coldest 20 % of days (a heat pump at its capacity limit fits as flat). A class is replaced only after two consecutive runs. The user's device type (`direct_electric`, `ground_source`, `air_to_water`, `air_to_air`), set in the config flow or with `set_heat_source_type`, always wins; the MPC-managed unit is `air_to_water`. The curve shape may come from an inferred class, but the COP *level* cannot be inferred from energy data, so a consumer that needs it may use only the user's or the MPC's type. Nothing consumes the type yet.

### M. Retraining & Replay
*   **`retrain_from_history`** replays the hourly log with the current settings: the global model (Track A hourly, Track B daily, Track C re-spread), the per-unit models and the solar coefficients. Every logged hour's effective temperature is recomputed at the current τ. It is optional — live learning adapts to a settings change on its own.
*   **Same code as live:** the per-unit replay decides every (hour, unit) with the functions live learning calls — guest and off hours skipped, DHW learned as 0, an unreported meter skipped and a reported zero hour learned as 0, aux hours to the aux coefficient, SNR-weighted steps. A parity test runs live and replay on the same hours and requires identical state.
*   **`reset_first`** clears the model first, so the rebuild comes from the hourly log alone; temperatures outside the retention window lose their learned values.
*   **`dry_run`** runs the whole retrain on deep copies of the model state swapped onto the coordinator for one synchronous call, reports the change (buckets, coefficients, predictions over the last 30 days against the consumption the model learns from) and restores the live objects. The replay must stay synchronous: an `await` would let an hour boundary learn into the copies.
*   **`retrain_unit_from_history`** rebuilds one unit's base model the same way and leaves its solar and aux coefficients alone.


---

## 3. The Forecasting Engine

### A. Blended Forecast Strategy
To maximize both short-term precision and long-term stability, the system implements a **Blended Forecast Strategy** that combines two weather providers.

1.  **Primary Provider:** (e.g., Local Sensor or Met.no) Used for the immediate future (Days 1 to X). Provides high-resolution, local accuracy.
2.  **Secondary Provider:** (e.g., Open-Meteo) Used for the long-term (Days X+1 to 14). Provides stable, consistent trends where local sensors might drift or fail.
3.  **Crossover Point:** Configurable via `Forecast Crossover Day`.

### B. Provenance Tracking (Accuracy Attribution)
When mixing weather sources, it is critical to know *who* is responsible for a prediction error. The system logs **Provenance Metadata** for every hourly prediction:

*   **`primary_entity` & `secondary_entity`:** The entity IDs of the providers active at the time of prediction.
*   **`crossover_day`:** The crossover configuration used at prediction time.
*   **`source`:** Which specific provider was used for *that specific hour* (Primary or Secondary).

**Why?** When calculating accuracy statistics, the system filters history by `primary_entity` / `secondary_entity` and only includes entries where the recorded entity matches the *currently configured* entity. This prevents "Cross-Contamination"—e.g., if you switch from AccuWeather to Open-Meteo, the system will not attribute AccuWeather's past errors to Open-Meteo.

### C. Shadow Forecasting & Per-Source Accuracy Metrics
The system ingests forecasts from *both* sources simultaneously, regardless of which one is active for the blended output:

1.  **Active:** The Blended Forecast described above (Primary for days 1–X, Secondary for days X+1–7).
2.  **Shadow:** Energy predictions are generated for *both* Primary and Secondary across the full horizon in parallel.

At the end of each day, both predictions are compared against actual consumption and stored in forecast history with full provenance metadata. This enables independent, contamination-free accuracy statistics per source.

**Exposed attribute:** `forecast_accuracy_by_source` (on the Weather Plan Today sensor) reports the following metrics for each source (`primary` / `secondary`):

#### Energy Accuracy (kWh/day)

| Field | Definition |
|---|---|
| `mae_7d` | Mean Absolute Error over the last 7 days. Computed as the average of \|net daily error\| per day, where the daily error is the signed sum of hourly energy errors (kWh). Measures day-level accuracy. |
| `mape_7d` | MAE expressed as a percentage of actual daily consumption. `(Σ\|daily_net_error\| / Σactual_kWh) × 100`. Scale-independent accuracy indicator. |
| `mae_30d` | Same as `mae_7d` but over a 30-day rolling window. Provides a stable long-term baseline. |
| `mape_30d` | Same as `mape_7d` over 30 days. |

The daily net error is the *algebraic sum* of signed hourly errors within a day before taking absolute value. This deliberately ignores intra-day timing errors (e.g., a forecast that is +2 kWh in the morning and −2 kWh in the afternoon cancels to zero), which would otherwise penalize forecasters for temperature curves shifting a few hours, not for actual energy misjudgment.

#### Temperature Accuracy (°C, net daily deviation)

| Field | Definition |
|---|---|
| `weather_mae_7d` | Mean of \|net daily temperature error\| over 7 days. The daily temperature error is the signed sum of hourly (forecast_temp − actual_temp) differences for that day. Positive = forecaster ran too warm; negative = too cold. |
| `weather_bias_7d` | Mean of the *signed* net daily temperature error over 7 days. A persistent non-zero bias indicates a systematic warm or cold offset in the weather source for this location. |
| `weather_mae_30d` | Same as `weather_mae_7d` over 30 days. |
| `weather_bias_30d` | Same as `weather_bias_7d` over 30 days. |

#### Week-Ahead Range

The 7-day plan is snapshotted every midnight and later scored as a week sum against actual consumption. The Week Ahead Forecast's range is the 95th percentile of those week-sum errors over a trailing 90-day window, shown once 14 scorable windows exist. Scoring the week directly, instead of building it from day-ahead errors, keeps the error of days 2–7 and the correlation between days in it.

**Role in blend logic:** `weather_mae` and `weather_bias` are the primary inputs used internally to rank and select the better weather source before the crossover decision is applied. They are temperature-domain metrics (°C), not energy-domain metrics, and are therefore more sensitive to systematic forecast drift than `mae_7d`. They are exposed in the attribute for transparency and diagnostics, not as end-user KPIs.

### D. Hybrid Projection ("The Funnel")
The "Energy Forecast Today" sensor does not just show the morning forecast. It implements a **Hybrid Projection** that converges to reality.

*   `Forecast_Today = (Actual_kWh_So_Far) + (Predicted_kWh_Remaining)`
*   **At 00:00:** 100% Prediction.
*   **At 12:00:** 50% Fact, 50% Prediction.
*   **At 23:59:** 100% Fact.
*   **Why:** This eliminates the frustration of seeing a "10kWh" forecast at 8 PM when you've already burned 15kWh.

This **Hybrid Approach** is also used for multi-day period comparisons (`compare_periods`):
*   **Past Days:** Historical Logs (`daily_history`).
*   **Today:** Hybrid (`energy_today` + `calculate_future_energy`).
*   **Future Days:** Pure Forecast (`get_future_day_prediction`).

### E. Reference vs. Live (Budget vs. Reality)
*   **Reference Forecast ("The Budget"):** Frozen at 00:00 (Midnight Snapshot).
    *   **Goal:** Stability. This is the plan we agreed on at the start of the day.
    *   **Use Case:** Baseline for deviations. If weather changes, the deviation shows *why* consumption changed.
    *   **Source:** `source='reference'` in `ForecastManager`.

*   **Live Forecast ("Thermodynamic Projection"):** Updated hourly.
    *   **Goal:** Reality. "Where are we actually heading?"
    *   **Composition:** `Actuals So Far` + `Live Forecast for Remaining Hours`.
    *   **Use Case:** `thermodynamic_projection_kwh` attribute. This is what you will likely pay at the end of the day.
    *   **Source:** `source='live'` in `ForecastManager`.

---

## 4. Learning & Data Flow

### The Learning Loop (Hourly — Track A)
At the top of every hour, `ObservationCollector` freezes the accumulated sensor readings into an immutable `HourlyObservation`. The coordinator then:
1.  **Validates:** Is data complete? Is it mixed-mode (20–80% aux)? Is the post-aux cooldown active for this unit?
2.  **Filters:** Subtracts the energy of units in OFF, DHW or guest mode; the model does not predict it. Auxiliary hours (≥ 80 % aux) teach the aux coefficient instead of the base.
3.  **Updates:** Passes `HourlyObservation`, `ModelState`, and `LearningConfig` to `LearningManager.process_learning()`, which feeds the hour into the model using **EMA (Exponential Moving Average)**, its step scaled by the hour's signal-to-noise weight (Section 2.D.3).
    *   `New_Model_Value = (Old_Value * (1 - Rate·w)) + (New_Observation * Rate·w)`
    *   **Rate:** Typically 0.01 (1%). This makes the model "sticky" and resistant to outliers. Per-unit steps are additionally capped at 3 %.
4.  **Logs:** The hour's entry in `hourly_log` records what was learned, the modes in force and which units' meters reported (`units_reporting`), so a reported zero hour can later be told apart from an offline meter.

### The Learning Loop (Daily — Track B / Track C)
At midnight, `_process_daily_data()` assembles the full day's statistics and applies the appropriate learning path:
*   **Track B:** Writes a single `q_adjusted / 24` value to one `(avg_temp, avg_wind)` bucket — flattened daily learning for high thermal mass buildings.
*   **Track C:** Iterates per-unit `LearningStrategy` objects via `_apply_strategies_to_global_model()`. Each unit's strategy produces a kWh contribution per hour (24 buckets), and the sum is written to the correlation table. `retrain_from_history` uses the same dispatch.

### Jump-Start Mechanism
To prevent slow convergence on new installations:
1.  **Buffering:** The system buffers the first 4 samples for any new Temperature/Wind bucket. (For Solar Coefficients, observations are pooled across all temperatures per unit and regime rather than partitioned by bucket to prevent stalling).
2.  **Injection:** Once the buffer is full, it calculates the average and "Jump Starts" the model value directly to this average, bypassing the slow EMA warmup. For solar coefficients, a 3×3 least-squares fit initialises the south, east and west components from the buffered observations (the optional 4D model uses 5 samples and a 4×4 fit).
3.  **Damping:** Initial jump-start estimates for solar coefficients are mathematically dampened by 25% (`COLD_START_SOLAR_DAMPING = 0.75`) to guard against early-learning noise inflating outliers.
4.  **Post-jump-start:** Solar coefficients transition to NLMS adaptive learning. Base model and auxiliary coefficients continue with standard EMA.
5.  **Result:** Useable predictions appear within hours, not weeks.

### DHW Mode — Air-to-Water Heat Pump Hysteresis

Air-to-water heat pumps periodically switch from space-heating to producing domestic hot water (DHW). During a DHW cycle the compressor runs at full power, but all energy is diverted to the hot-water tank — zero heat is delivered to the space. The building cools slightly, and the subsequent space-heating phase must compensate for the lost time.

This is physically identical to a thermostat-hysteresis cycle on a direct-electric heating cable:

| Phase | Heating cable | Air-to-water HP |
|---|---|---|
| Active | Delivers P_heat until thermostat setpoint | Space-heating |
| Pause | Hysteresis cutoff, no heat to space | DHW cycle, no space heat |

In both cases the space-heating model observes an inflated reading during the active phase:

```
obs_active = TRUE_B × (t_active + t_pause) / t_active   [cycle-ratio inflation]
obs_pause  = 0
```

#### Strategy A — Skip (old `MODE_OFF` behaviour, incorrect for DHW)

If DHW hours are simply skipped (no model update), the EMA converges to `obs_active`, not `TRUE_B`. This produces permanent upward drift proportional to the DHW duty cycle:

| DHW scenario | Duty cycle | Coefficient drift |
|---|---|---|
| Light (1 h DHW / 11 h heat) | 8% | +9% |
| Medium (2 h DHW / 6 h heat) | 25% | +33% |
| Heavy (2 h DHW / 4 h heat) | 33% | +50% |
| Standby (14 h DHW / 10 h heat) | 58% | +140% |

#### Strategy B — Observe Zero (`MODE_DHW`, current behaviour, correct)

Setting a unit to `MODE_DHW` causes the model to update with `actual = 0` during DHW hours — the physically correct observation (zero space-heat contribution). The EMA converges to `TRUE_B` at all learning rates. No drift.

**Sampling Precision:** Starting in v1.2.7, the exclusion logic is applied during a 2-minute accumulation tick (evaluating the state 30 times per hour). This ensures that mid-hour mode switches (e.g., a 10-minute shower at 14:45) are tracked with high temporal resolution, preventing DHW energy from bleeding into the hourly heating total.

#### Oscillation Amplitude and Learning Rate

Strategy B eliminates mean drift but introduces a within-cycle oscillation: the coefficient is pulled toward `obs_active` during heating and toward 0 during DHW. The amplitude grows with learning rate. Analytically simulated steady-state amplitudes (half peak-to-peak as % of TRUE_B, stability criterion ≤ ±10%):

| Scenario | LR 1% | LR 2% | LR 3% |
|---|---|---|---|
| DHW light (8% ratio) | ±0.1% ✓ | ±0.2% ✓ | ±0.3% ✓ |
| DHW medium (25% ratio) | ±0.4% ✓ | ±0.8% ✓ | ±1.2% ✓ |
| DHW heavy (33% ratio) | ±1.0% ✓ | ±2.0% ✓ | ±3.0% ✓ |
| DHW standby (58% ratio) | ±7.0% ✓ | ±14% borderline | ±21% ✗ |

The default global learning rate (1%) remains within the stability threshold even in the most extreme DHW standby scenario. Learning rates above 2–3% are not recommended for installations with high DHW duty cycles.

#### Interaction with Aux Learning

If `is_aux_active` and `unit_mode == MODE_DHW` are simultaneously true, aux-coefficient learning is skipped for that unit. The zero space-heat contribution is caused by the DHW cycle, not the aux system — attributing it to aux would corrupt the per-unit aux coefficient.

### Guest Mode & Purity Guards
The "Guest Mode" is a critical feature for model integrity.
*   **Problem:** Guests crank the heat to 25°C, ruining the "Normal" model for the homeowner (21°C).
*   **Solution:** A unit in Guest Mode is **not learned**: its own model skips the hour, and its energy is subtracted before the whole-house model learns. It tracks usage for billing/stats ("Guest Impact"), but the underlying thermodynamic model remains untouched.
*   **Deviation:** The published deviations (*Deviation Today*, *Last Hour Deviation*, thermodynamic and weather-adjusted deviation) describe the house without guests. Both sides lose something: the actual side the guest units' metered energy (`guest_impact_kwh`), the expected side the part of it that belongs to them (`guest_expected_kwh`), `Σ w × unit_expected`, at most the hour's `expected_kwh`. Where the deviation is from the midnight plan, the same share is taken of the plan (`guest_forecast_kwh`).
    *   `w` is how much of the unit the global model contains: the share of earlier non-guest hours, at a similar temperature (±2 °C, all hours when fewer than 24 are that close), in which the unit was in a mode the global model learns from. A basement heater that is Off between visits has `w = 0` and only its use is withdrawn; a heat pump that heats every day has `w = 1`.
    *   In the running hour, guest use does not spend the rest of the house's plan: the house and the guest units each have their own remainder, `max(0, plan − share − house use) + max(0, share − guest use)`.
    *   Totals (`energy_today`, the forecasts, `daily_history`) and the hourly log's `deviation` / `deviation_pct` keep including guests.

### Wrong Meter Readings
A meter that goes silent is recorded by the integration itself. One that reports *wrong* values is not visible in the data, so the user marks the period (`mark_invalid_period`, `invalid_periods.py`).

*   **One list is the truth:** `invalid_periods` in the main storage, whole hours, open-ended when `end` is `None`. From it an `invalid` field, `{entity: share of the house}`, is worked out and set on the hours and days it covers. It is worked out again at start, at midnight, after a restore or import, when a mark or a sensor changes, and when archived hours are read. It is never written to the archive.
*   **The unit** reads as not reported in a marked hour, for everything that learns or calibrates it, live and in replay.
*   **The house** leaves the hour out when the marked units hold at least 10 % of it. The per-hour rule for silent sensors is not enough: it compares expected consumption, which a faulty meter has taught the model wrong, and which older hours do not have. On a real log it let 136 of 1415 wrong hours through. The share is instead decided for the unit, from metered energy: the larger of its share in the period (a meter can read too high) and its share on unmarked days at the same outdoor temperatures (it can read too low).
*   **Daily learning (Track B / C)** skips a day with one such hour. A day with a few *silent* hours is learned at its metered total, because a returning meter delivers what it counted meanwhile; a wrong one never does.
*   **Measured** on a real log with a 28 % unit reading far too low for 59 days: after an ordinary retrain, the model against the meter went from −6.8 to −1.4 % in the weeks after the fault and from −6.7 to −1.7 % in February and March; `calibrate_inertia` over 90 days went from 10 to 4 hours.

**What this gives up:** the house model learns nothing from the period. Totals, history, forecast accuracy and the deviation sensors still show what was metered, so the deviation is wrong while a mark is open. A mark without an end stops the unit's learning with no other sign of it, so a repair notice comes 14 days after it was made.

### Seamless Rolling Efficiency
To avoid the "Midnight Jump" (where efficiency `kWh/TDD` goes to infinity because TDD is 0), the system uses a dynamic window.
*   **Logic:** If `TDD_Today < 0.5`, it borrows data from Yesterday to fill the denominator.
*   **Result:** Efficiency lines are smooth across midnight boundaries.

---

## 5. Persistence & Storage Strategy

To protect the user's hardware (specifically SD cards on Raspberry Pi), the integration implements a **Low-Frequency Write Strategy**:

1.  **Buffer First:** High-frequency sensor data is aggregated in memory (RAM).
2.  **Hourly Flush:** Data is written to disk (`.storage/heating_analytics`) only **once per hour**, or immediately upon system shutdown/restart.
3.  **Crash Recovery:** In the event of a power loss or ungraceful shutdown (where RAM buffer is lost), the **Gap Handling Logic** uses cumulative sensor counters to mathematically reconstruct the total consumption during the downtime.

### Path Validation

Every file path a service is given (`backup_data`, `restore_data`, `export_to_csv`, `import_from_csv`) and the CSV auto-logging paths go through `StorageManager._validate_external_path`: the path must resolve inside the Home Assistant config directory or a directory in `allowlist_external_dirs`, and the config directory's `.storage` folder is refused.

### Retention Policy

*   **`hourly_log`:** Configurable via `hourly_log_retention_days` in the config flow (90 / 180 / 365 days, or Archive; default 90). `coordinator.async_trim_hourly_log` runs at every hour boundary: it deletes what is beyond the number of days, or moves old months to the archive. The whole storage file is rewritten every hour, so its size is what matters for an SD card. Measured with 12 sensors: 39 MB with 365 days, 73 MB with 730, at most 17 MB with Archive. It grows with the number of sensors.
*   **`daily_history`:** No retention limit. One entry per day (~200 bytes). 10 years ≈ 730 KB. The cost is negligible on any hardware, and unlimited retention gives `compare_periods` full historical range.

### Hourly Archive

With the Archive choice, hours leave the live log for files in `.storage/heating_analytics_archive_<entry id>/` instead of being deleted (`hourly_archive.py`). The entries repeat the same keys and entity ids, so gzip brings a year down to 1–2 MB.

*   **Whole months, written once.** Months are in UTC, so an hour belongs to the same file whatever time zone it is written in. A month is moved when its last hour is more than 90 days old (`ARCHIVE_LIVE_DAYS`), so the live log holds 90–121 days. The file `2026-01.1.jsonl.gz` is never rewritten. Hours that differ from it or were missing in it (a restored backup, a CSV import) become `2026-01.2.jsonl.gz`.
*   **An hour leaves the live log only after the archive has been read back and holds it.** Whatever fails, the hours stay in the log until a later attempt succeeds, and a repair notice comes if it keeps failing.
*   **Duplicates are allowed, and counted once.** An hour can be in both places after a crash or a restored backup. The live log wins, then the file with the highest number, except that an hour from a CSV file, which has no units, never hides one the integration logged itself (`hourly_archive.replaces`). The join is on the UTC instant.
*   **Changes to archived hours are files of their own, applied when reading.** Each sensor replacement, and each restore that undoes an import, is one `edit.N.json`. A month's file records how many edits existed when it was written, so an edit applies only to older files, and an entity id that is used again later is not renamed. The number of a missing edit is never given to a new one. The edits lie beside the months because restoring an older backup must not undo them.
*   **A restored backup** puts the hours it has back as they were, as new files where they differ. Archived hours that came from a CSV file and are not in the backup are undone by a `forget_imported` edit, since a wrong import is a common reason to restore; logged hours it lacks are kept. Importing a corrected CSV file replaces archived hours that came from a file.
*   **No file ever changes,** so any copy of a damaged file, from any backup, is a right one.
*   **One way to read.** `coordinator.async_on_full_log(func, days_back)` loads the files in an executor and calls the synchronous `func` with the combined log in place. It covers 365 days, as the longest retention without an archive does, or more when asked.
*   **The choice is a flag of its own,** `hourly_log_archive`, beside a number of days that is always 180. An older version after a downgrade calls `int()` on the number, so it cannot be a text. It also deletes what is beyond it, and the live log can hold 121 days, so 90 would lose hours that are not archived yet. The flag is absent until Archive has been chosen once; without it no archive file is looked for.
*   **Giving up the archive** fills the live log from the files up to the chosen number of days. Hours the live log holds beyond that number are archived once first, and wait in the log if that fails. The files are kept, but not read or added to after that.
*   **Files that cannot be used** (damaged, or in the format of a newer version) are left as they are, skipped and named in a repair notice.

**What this gives up:** a change to the shape of an hourly entry now also needs a conversion of archived entries when they are read, since the files are never rewritten. And code that looks back further than 90 days must go through `async_on_full_log`; a direct read of `_hourly_log` silently sees only the live part. Sensors and the guest-unit weight use the live log, as on a 90-day installation.

### Hourly Vectors (High-Fidelity History)
Previously, the system stored daily averages (Avg Temp, Total kWh). This caused 'aliasing' errors where a cold morning + warm afternoon averaged to a mild day, losing the thermodynamic context of the heating spikes.

The system now stores **Hourly Vectors** in the daily history: arrays of 24 hourly values for Temperature, Wind, TDD, and Actual kWh.
*   **Structure:** `{ "temp": [v0..v23], "actual_kwh": [v0..v23], ... }`
*   **Benefit:** Enables precise 'What-If' re-simulations and accurate model updates even years later, as the specific conditions for every hour are preserved.

### Schema Migration

`STORAGE_VERSION` is bumped whenever the persisted dict gains/drops a top-level key, changes a value's type, or restructures a nested map. Each bump owns one migration step (`_migrate_vN_to_vN_plus_1(data, ...)` in `storage.py`) registered in `StorageManager._async_migrate` and invoked by HA's `Store.async_migrate_func` on first load after upgrade.

Current chain:

| From | To | Function | What |
|------|----|----------|------|
| 1 | 2 | (retroactive) | `solar_correction_percent` support added |
| 2 | 3 | `_migrate_pre_v3` | Bundled pre-v3 cleanup (#874): temp-stratified → flat solar coefficients; `(s, e, impact)` → `(s, e, w, impact)` solar buffer; legacy float → `{"normal": float}` aux coefficients; `with_auxiliary_heating` bucket removal across 4 structures; `with_auxiliary_heating` → `aux_coefficients` translation; `hdd` → `tdd` rename; `load` → `actual_kwh` rename; leaky-integrator → EMA battery scaling; forecast-history `unknown` → `primary` rename |
| 3 | 4 | `_migrate_v3_to_v4` | Mode-stratified solar coefficients: flat `{s, e, w}` per unit becomes `{"heating": {...}, "cooling": {...}}` (cooling seeded from heating); the cold-start buffer likewise |
| 4 | 5 | `_migrate_v4_to_v5` | Tobit live-learner state (running statistics, master flag, scope list), seeded disabled; the 1.3.5 default-on happens at load time |
| 5 | 6 | `_migrate_v5_to_v6` | Empty 4D solar coefficient store and cold-start buffer |
| 6 | 7 | `_migrate_v6_to_v7` | Building-level direct-beam obstruction gate, all facades `None` |
| 7 | 8 | `_migrate_v7_to_v8` | Obstruction gate per unit; existing building-level values are dropped to force a refit |
| 8 | 9 | `_migrate_v8_to_v9` | A LOW and a HIGH boundary per facade (a v8 value becomes the HIGH one) |
| 9 | 10 | `_migrate_v9_to_v10` | Every `daily_history` day records the balance point its TDD was summed at, stamped from the day's own evidence |

Purely additive keys whose absent value is the empty default ship without a bump (for example `units_reporting` on hourly entries, the per-unit daily heating / cooling split, the `heat_source` state, the `invalid_periods` list).

Invariant: a migration function emits canonical v-target shape directly — `async_load_data` does not compensate for legacy shapes post-migration. The load path's `isinstance(val, dict)` filters will silently drop malformed migration output, so emitting `round(savings, 3)` where a `{"normal": …}` dict is expected results in data loss (this was #874's blocker).

Migrations must be idempotent and cover both the canonical and legacy input paths in tests.

---

## 6. Sensor Architecture & Logic

This section details the calculation logic for key sensors, clarifying the distinction between "Gross Thermodynamic Demand" (what the house needs) and "Net Electrical Load" (what the meter sees).

### A. Model Comparison Sensors
The Comparison Sensors (`Day`, `Week`, `Month`) answer the question: *"Are we using more energy than normal?"*

They operate on a **Dual-Layer Architecture**:

1.  **State (Primary): Weather-Normalized Comparison**
    *   **Logic:** `Model(Current_Weather) - Model(Reference_Weather)`
    *   **Purpose:** Isolates weather impact (Climatic Delta).
    *   **Explanation:** Calculates the theoretical energy difference driven purely by weather conditions compared to last year. If positive, the weather is forcing higher consumption. If negative, the weather is helping us save.

2.  **Attributes (Secondary): Real-World Comparison**
    *   **Logic:** `Hybrid_Total_Current - Actual_Total_Last_Year`
    *   **Purpose:** Shows the raw billing impact ("What will I pay?").
    *   **Hybrid Calculation:** `Past_Actuals + Today_Budget(Actual+Forecast) + Future_Forecast`.

### B. Thermal Stress Index (Expected Energy Sensor)
The `Energy Baseline Today` sensor calculates the **Thermal Stress Index**, defined as:
*   **Formula:** `(Gross_Thermodynamic_Forecast / Max_Historical_Load) * 100`
*   **Gross vs. Net:** This calculation uses the **Gross Forecast** (i.e., total heat demand *before* any auxiliary heating reduction).
*   **Why:** If you run a fireplace (Aux) on the coldest day of the year, your *electrical* load might be low, but the *thermal stress* on the building is Extreme. Using Gross Demand prevents the "Mild Weather Fallacy," ensuring the system correctly reports that the house is fighting hard against the cold.

### C. Potential Savings (Auxiliary Sensor)
The `AUX Savings Today` sensor quantifies the benefit of auxiliary heat sources (e.g., fireplace, diesel heater).

1.  **Theoretical Max:** The projected savings for the *entire day*.
    *   `Max_Savings = Global_Model_Base(24h) - Global_Model_Aux(24h)`
    *   This projection combines completed hours (cache) with future hours (forecast).
2.  **Live Status (Power Allocation):**
    *   The sensor attributes break down the current instantaneous power (kW) into:
        *   **Allocated:** Useful heat replacing electrical load.
        *   **Unassigned (Overflow):** Heat generated in excess of the model's demand (clamped).
    *   **Mean Power Calculation:** `(Accumulated_kWh / Minutes_Passed) * 60`. This transforms energy integrators into live power gauges for UI dashboards.

---

## 7. Design Principles (Kelvin Protocol)

These principles guide all development on this integration:

1.  **Thermodynamic Validity:** Never produce a result that violates physics (e.g., negative TDD, COP > 10).
2.  **Temporal Stability:**
    *   No linear projections from early data (e.g., don't multiply 1am usage by 24).
    *   No hard logic jumps based on time of day.
3.  **Fail-Forward:** If a sensor fails, the system falls back to the best available estimate (e.g., Reference Forecast -> Semantic Average -> 0), rather than crashing.
4.  **Metric-Driven Development:** Optimization tasks are prioritized by `Value = (Impact × Urgency) / Effort`.

### A. The Feed-Forward Mandate (Analytics vs. Control)

Heating Analytics is strictly a **Feed-Forward Analysis Engine**. It is architecturally prohibited from performing direct closed-loop control (e.g., writing setpoints or triggering relays).

- **Reason 1 — Feedback Loop Corruption:** If the model controls the heating that produces the data it learns from, the training signal becomes a function of the model's own decisions. This leads to *Model Drift*, where the system learns its own behaviour rather than the building's thermodynamics.
- **Reason 2 — Subjective Comfort:** Control requires subjective trade-offs between cost and comfort. This integration provides the Ground Truth (the physics), allowing the user to build their own "Moral" layer (automations) on top of it.
- **Implementation:** All outputs are provided as diagnostic sensors or service responses (`get_forecast`), intended as inputs for external logic (EMHASS, Node-RED, or standard HA Automations).

---

## 8. Known Limitations

### Thermal Hysteresis Across Season Transitions

The model treats identical outdoor temperatures as thermodynamically equivalent, regardless of the thermal history that preceded them. In practice, a house at +2 °C after a week below −10 °C behaves very differently from a house at +2 °C after cooling down from a mild period. This is **not confined to deep cold spells** — the same mechanism operates at every season transition, in both directions. The building's slow thermal mass carries a hidden state that lags outdoor air by days to weeks, so the same `(temp, wind)` bucket represents a different physical heat-loss regime in autumn (mass still warm) than in spring (mass still cold). A deep cold spell is simply the most acute instance, not the boundary of the phenomenon.

**Root causes:**

-   **Deep thermal mass lag.** Foundations, slabs, and structural elements have a thermal time constant of days to weeks, not hours. They continue acting as a heat sink (or, on the way into winter, storing heat) well after outdoor air has changed, drawing or releasing energy invisibly to the inertia window (hours, not days). A concrete instance: a slab or thermostat-controlled load (e.g. a heating cable) that cooled overnight can switch on during the morning of an otherwise-mild day — before the mass core has recovered — depositing real load into a *higher*-temperature bucket that is off for most of its samples, corrupting that bucket until it re-converges.
-   **Heat pump COP history.** During a cold spell the heat pump operated in its least efficient zone (low COP, frequent defrost cycles). This accumulated thermal debt is not captured in any current model variable.
-   **Direction-agnostic inertia model.** The exponential decay kernel (τ = 4 h by default) represents only the shallow, fast thermal mass (indoor air, wall surfaces). The same kernel is used regardless of whether temperatures are rising or falling — warming from cold and cooling from warm are treated as mirror images of the same physical process, which they are not.

**Observed symptom:** The bias is signed by the direction of thermal travel and recurs at every transition. Warming toward a milder regime (spring, or recovery after any multi-day cold snap) the model *underestimates* demand; cooling from a milder baseline (autumn, or the onset of a cold snap) it *overestimates* demand at the same outdoor temperatures. Each transition then produces a fresh drift as the affected buckets re-converge to the new regime. The asymmetry is most pronounced near +1 °C to +3 °C.

**Why it is not fixed yet:** A correct remedy would require either a multi-day thermal state variable (e.g., an exponentially smoothed 48–72 h temperature integrator) or asymmetric inertia coefficients conditioned on the direction of thermal travel. Both introduce meaningful implementation complexity, require sufficient historical data to calibrate, and — most importantly — carry a real risk of making predictions worse in the statistically dominant case (steady-state within a regime) in order to improve them during transitions. The transitions are **not rare**: they recur at every season boundary and every significant multi-day swing, in both directions. But the resulting bias is **self-limiting** — the affected buckets re-converge to the new regime over the following weeks via ordinary EMA learning, so the standing error at any moment is bounded rather than permanent. The pragmatic decision was to accept and document this limitation rather than risk destabilising everyday accuracy, until a measurement showed that the bias is material.

**What has been measured (one installation, December 2026).** On 134 clean days from January–May and December, in dark hours:

| Outdoor temperature | Used − expected, 3 h memory alone | With a 48 h memory added |
|---|---|---|
| More than 2 °C milder than the last days | +1.3 ± 0.3 kWh/day | −0.2 ± 0.1 |
| More than 2 °C colder than the last days | −1.4 ± 0.3 kWh/day | −0.1 ± 0.2 |

-   **The days-long part is real there, and has the signs described above.** About 30 % of the response to the outdoor temperature followed the last 2–4 days, in the spring and in the autumn separately (26 ± 4 % and 28 ± 7 % without a heat pump whose meter was wrong in October and November). A frost-protection heater outside the living area showed it too, in the hours cold enough for it to run (0.47 ± 0.16 below 1 °C). Nobody adjusts it, so habit is not the whole explanation, but it says most about the room it stands in.
-   **It needs no asymmetry.** One slow memory that treats warming and cooling alike removes the bias in both directions.
-   **It was not concentrated at +1 to +3 °C.** It was largest below 0 °C on the way up and above 4 °C on the way down.
-   **The part that lasts weeks is still open.** At equal temperatures the house used less in October than in March and April, but most of that was a heat pump whose meter read far too low in October. Without that unit the house used about a quarter less at 2–4 °C, on four days only, and about the same at 6–8 °C. Ground, foundation, sun and setpoints could all explain what is left, and one year cannot separate them. `second_memory` leaves such slow differences out on purpose.

`calibrate_inertia` now reports `second_memory` for any installation (`inertia_memory.py`). A change to the model waits for the 2026/27 winter and for other houses: every learned bucket is keyed on the inertia temperature, so a new kernel moves hours between buckets everywhere and needs a retrain.

Declaration-first per-entity load typing (explored and rejected in issue #1024) does **not** address this: the bucket is memoryless with respect to the slow thermal state regardless of how each load is labelled.

### Cooling at cold temperatures

The per-unit side is solved: since the mode-stratified per-unit buckets, a unit's cooling-mode samples go to a dedicated `cooling` bucket at every temperature, so an air conditioner idling in cooling mode on cold nights no longer writes standby consumption into the unit's heating buckets (the 1.3.3 guard that discarded those samples is gone).

The global model keeps one guard, the BP − 2 shield: when **every** active unit is in cooling mode and the outdoor temperature is more than 2 °C below the balance point, the hour is not written to the global buckets. Mixed hours, with any unit heating, are written normally.

**Edge cases the global guard does NOT cover:**

-   **Commercial or data-center cooling at cold temperatures.** A building that only cools, actively, at 5 °C produces real cooling demand that the global model then never learns. On residential installations this scenario is essentially absent.
-   **High balance-point installations.** With `balance_point = 20 °C` the threshold sits at 18 °C, which may be legitimate shoulder-season cooling temperature.
-   **Standby in mixed hours.** When one unit heats while another idles in cooling mode, the idle unit's standby consumption is part of the global write. Standby is 10–30 W against 1.5–2.0 kWh/h of heating, under 1 % seasonal bias on a typical residential install; tolerated.
