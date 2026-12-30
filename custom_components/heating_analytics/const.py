"""Constants for the Heating Analytics integration."""

DOMAIN = "heating_analytics"

# Default Configuration Values
DEFAULT_NAME = "Heating Analytics"
DEFAULT_WIND_GUST_FACTOR = 0.6
DEFAULT_DAILY_LEARNING_RATE = 0.005
DEFAULT_BALANCE_POINT = 17.0
DEFAULT_WIND_THRESHOLD = 8
DEFAULT_EXTREME_WIND_THRESHOLD = 10.8
DEFAULT_CSV_AUTO_LOGGING = False
DEFAULT_CSV_HOURLY_PATH = "/config/heating_analytics_hourly_log.csv"
DEFAULT_CSV_DAILY_PATH = "/config/heating_analytics_daily_log.csv"
DEFAULT_WIND_UNIT = "m/s"
DEFAULT_MAX_ENERGY_DELTA = 3.0

# Explanation Constants
DEFAULT_TEMP_EXTREME = 5.0      # °C delta
DEFAULT_TEMP_SIGNIFICANT = 2.5  # °C delta
DEFAULT_TEMP_MODERATE = 1.0     # °C delta

DEFAULT_WIND_RELEVANCE = 1.0    # m/s
DEFAULT_SOLAR_RELEVANCE = 0.5   # kWh

DEFAULT_CONTRADICTION_TEMP_DELTA = 2.0 # °C
DEFAULT_CONTRADICTION_WIND_DELTA = 2.5 # m/s
DEFAULT_CONTRADICTION_SOLAR_KWH = 1.5  # kWh

DEFAULT_SOLAR_SIGNIFICANT_KWH = 2.0  # Daily kWh delta
DEFAULT_SOLAR_MODERATE_KWH = 0.5     # Daily kWh delta

# Thermal Inertia Configuration (User Selectable)
CONF_THERMAL_INERTIA = "thermal_inertia"

DEFAULT_THERMAL_INERTIA_HOURS = 4

# Solar Defaults
DEFAULT_SOLAR_ENABLED = True
DEFAULT_SOLAR_CORRECTION = 100
ENERGY_GUARD_THRESHOLD = 0.01  # 10 Wh - Consistent guard against division by zero

# Share of thermal demand one regime must hold before the building-level
# thermal_regime label commits to it (#1051).  Deliberately well above a bare
# majority: the label decides whether one regime's sign conventions may be
# applied to the whole building, and at a 60/40 split they may not.
THERMAL_REGIME_DOMINANCE_SHARE = 0.8

# Default solar coefficients — starting point for per-unit EMA learning.
# Suitable for mixed installations (heat pumps + direct electric).
# The model will fine-tune per unit within 1-2 weeks of sunny weather.
DEFAULT_SOLAR_COEFF_HEATING = 0.35
DEFAULT_SOLAR_COEFF_COOLING = 0.40

# Solar thermal battery: exponential decay factor applied per hour.
# Models how solar energy absorbed by building mass is released over time.
# 0.50 → half-life ~1.0 h.  Per-installation calibration available via
# diagnose_solar with apply_battery_decay: true.
SOLAR_BATTERY_DECAY = 0.50

# Saturation-wasted thermal-feedback coefficient (#896).  Fraction of
# saturation-wasted solar (heating mode only) fed back into the solar
# thermal battery EMA on top of the applied solar.  When 0.0 (default),
# behaviour is bit-identical to the pre-#896 model.  When > 0.0, the
# EMA input becomes ``solar_impact + k × solar_wasted``, accounting for
# the portion of solar potential that exceeded VP demand and was clipped
# but still physically entered the building thermal mass.  Heating mode
# only — cooling-mode wasted is structurally zero (saturation returns
# wasted=0 for cooling) and gated additionally at the call site.
# Per-installation tuning via Advanced Options; expected useful range
# 0.3-0.5 for high-saturation installs based on issue research.  Field
# validation in progress.
CONF_BATTERY_THERMAL_FEEDBACK_K = "battery_thermal_feedback_k"
DEFAULT_BATTERY_THERMAL_FEEDBACK_K = 0.0

# --- Battery recommendation noise floor (#1066) ---
# Every battery sweep picks its winner with ``< best - 1e-6``.  That
# epsilon is a guard against float equality, and it is correct for
# *selection* — argmin should pick the minimum.  What was missing is a
# separate question: is the winning margin larger than the noise it was
# measured against?  Without one, a converged install reports
# ``review_recommended`` permanently over differences in the
# milliwatt-hour range, and a verdict that is always on stops being read.
#
# The replays are PAIRED — same hours, different parameter — so the
# statistic is the per-hour difference of squared residuals:
#
#     d_h = residual_baseline[h]^2 - residual_candidate[h]^2
#     t   = mean(d) / SE(d)
#
# Computed on the squared-residual scale rather than the RMSE scale
# deliberately: that is where the loss is defined and what the replay
# minimises.  RMSE improvement is still reported; it just no longer
# decides.  Unlike a bare kWh floor this scales with the data's own
# dispersion, so it does not need per-install validation to mean
# something.
#
# THIS IS A SCREEN, NOT A CALIBRATED p-VALUE.  The candidate under test
# is the ARGMIN over the sweep grid, tested on the very residuals that
# selected it.  How much that flatters the winner depends on how different
# the candidates are from one another, so it is measured, not assumed:
#
#   * Decay sweep: no selection penalty.  The ten decay candidates are
#     near-copies of each other (one EMA over the same sun), so choosing
#     among them is close to choosing among one.  Simulated with the real
#     grid, replay window and this statistic (AR(1) residuals, rho 0.6,
#     sigma 0.30 kWh, 800 noise-only and 400 real-effect logs per case):
#
#                                             t >= 2.0    t >= 4.15
#       live decay already right               0-2.6 %      0-0.1 %
#       real 10 % RMSE improvement, 30 days   39-42 %     under 1 %
#       real 10 % RMSE improvement, 60 days   79-82 %       1-4 %
#       real 20 % RMSE improvement, 30 days   87-90 %       3-6 %
#
#     4.15 is 2.0 + sqrt(2 ln 10), the penalty for ten INDEPENDENT
#     candidates, used until 1.3.17.  It removed about two false
#     recommendations in a hundred and nearly every true one.
#   * Feedback-k sweep (research only, never advice): keeps the
#     sqrt(2 ln m) penalty through ``n_candidates_considered``.
#
# What no bar on t catches: a systematic error that follows the sun, such
# as a wrong solar coefficient.  It looks like a decay error and is as
# significant as one.  The morning/evening agreement check and the user,
# who applies the value, are the guards there.
#
# Serial-correlation inflation applies to both sweeps.  The post-sunset
# residuals are POST_SUNSET_REPLAY_HOURS consecutive hours per day driven
# by a recursive EMA, so d_h is autocorrelated while var/n assumes
# independence.  SE is inflated by sqrt((1+r1)/(1-r1)) on the lag-1
# autocorrelation r1 when positive, the standard first-order correction.
BATTERY_RECOMMENDATION_MIN_T = 2.0
# Floor on paired hours before the screen may pass at all.  The bare
# n >= 2 guard is mathematically sufficient to compute a t statistic and
# nowhere near enough to trust one: at n = 2 the 95 % two-sided critical
# value is 12.7, so a fixed threshold is meaningless there.
BATTERY_RECOMMENDATION_MIN_PAIRED_HOURS = 10
# Post-sunset mean-residual magnitude above which the battery is judged
# to be decaying too fast / too slow.  Previously a bare ``0.05`` literal
# inline in the assessment expression.
BATTERY_RESIDUAL_BIAS_KWH = 0.05
# Minimum qualifying post-sunset hours before the bias flag may fire.
# Without it a handful of hours can produce a mean far from zero and the
# flag reads as a real bias rather than a thin-sample artefact.
BATTERY_BIAS_MIN_HOURS = 30
# Companion relative gate, applied IN ADDITION to the absolute kWh floor
# above — both must pass before the bias flag fires.
#
# The absolute floor alone means different things on different installs
# and in different seasons: 0.05 kWh against a 0.3 kWh post-sunset hour
# is a 17 % miss worth acting on, while the same 0.05 kWh against a 3 kWh
# midwinter hour is under 2 % and sits inside the base model's own noise.
# Firing on both as if they were the same finding is what made the flag
# permanent on a converged install.  Same principle as the Analysis
# Standards rule that an error is measured in its own regime — here the
# regime is the size of the hour.
#
# 0.10 is a starting point, not a calibrated value: a 10 % systematic
# miss on the post-sunset tail is the smallest deviation that survives
# being described to a user as worth a look.  ``relative_deviation`` is
# reported in ``diagnose_solar.battery_decay_health`` beside the mean, so
# an install that disagrees can read its own number and this can be
# re-tuned against evidence rather than argument.
#
# Because both gates must pass, raising this can only ever narrow what
# fires relative to the absolute-only behaviour it replaces.
BATTERY_RESIDUAL_BIAS_RELATIVE = 0.10

# Route the live solar read-path (prediction, base learning, the
# legacy battery, aux normalisation, display sensors) through the 4D
# pipeline (#962).  Default off — flag is a read-path route only.
# Toggle does NOT reset ``_solar_coefficients_per_unit``; the other
# pipeline continues to learn in parallel so rollback is symmetric.
#
# NOTE: the ``experimental_`` prefix in the key is **historical** and no
# longer describes the setting (#1062).  The condition is not maturity
# but input: 4D is superior wherever a real DNI/DHI source exists and
# inferior on the permanent ``kasten_synthetic`` branch, so this is a
# property of the user's weather provider, not a beta opt-in.  The
# user-facing strings say so; the key is deliberately left alone
# because renaming it buys nothing and costs a config-entry migration.
# Readiness (input support AND 4D having actually learned) is
# ``coordinator.evaluate_4d_readiness`` / ``diagnose_solar``'s
# ``four_d_readiness``.  See ``.claude/rules/solar-model.md > 4D shadow
# learner > Promotion`` for the gate.
CONF_EXPERIMENTAL_4D_PRIMARY = "experimental_4d_primary"
DEFAULT_EXPERIMENTAL_4D_PRIMARY = False

# Composite legacy floor for screen transmittance.  Used for facades configured
# WITHOUT explicit per-direction screen presence (CONF_SCREEN_SOUTH/EAST/WEST):
# represents the typical Nordic building where ~70-90 % of windows have screens
# and 10-30 % do not (north walls, utility rooms, skylights).  Raised from 0.20
# to 0.30 in v1.3.3 based on Nordic-residential analysis (issue #826):
# unscreened-window penalty dominates the floor and the previous 0.20 fit only
# fully-screened bespoke installations.
DEFAULT_SOLAR_MIN_TRANSMITTANCE = 0.30

# Per-direction floor for facades that ARE configured as screened
# (CONF_SCREEN_SOUTH/EAST/WEST = True).  Represents the area-weighted
# composite transmittance of a typical Nordic "screened" facade: zip
# screen + low-E triple glazing achieve ~0.05-0.10 transmittance on
# the screened portion of glass, but architectural conventions mean
# only ~70-85 % of a screened facade's glass area is actually behind
# motorised screens — terrace doors, kitchen windows, karnapp /
# utility windows on the same facade typically remain unscreened.
# Pre-1.3.3 used a single global floor of 0.30 (composite); 1.3.3
# split per-direction and accidentally set this constant to 0.08
# (pure material physics, equivalent to assuming 100 % screen
# coverage on a screened facade — physically unreachable in typical
# residential construction).  Restored to the area-weighted Nordic
# composite range 0.28-0.33 (Nordic-residential analysis with
# manufacturer-datasheet material physics + TEK17/BBR architectural
# constraints); 0.30 is the empirically validated production value
# that matches pre-1.3.3 behaviour.  Tunable in patch releases via
# summer diagnose_solar evidence.
SCREEN_DIRECT_TRANSMITTANCE = 0.30

CONF_WIND_UNIT = "wind_unit"
CONF_ENABLE_LIFETIME_TRACKING = "enable_lifetime_tracking"
CONF_SOLAR_ENABLED = "solar_enabled"
CONF_SOLAR_AZIMUTH = "solar_azimuth"
# Per-direction screen presence flags (#826).  True = facade has external
# motorised screens that respond to the global solar_correction slider; the
# direction's transmittance falls to SCREEN_DIRECT_TRANSMITTANCE when fully
# closed.  False = facade has no screens; transmittance is fixed at 1.0
# regardless of slider position.  Default True for all three on upgrade so the
# composite behaviour stays similar to pre-1.3.3 (single global floor).
CONF_SCREEN_SOUTH = "screen_south"
CONF_SCREEN_EAST = "screen_east"
CONF_SCREEN_WEST = "screen_west"
DEFAULT_SCREEN_SOUTH = True
DEFAULT_SCREEN_EAST = True
DEFAULT_SCREEN_WEST = True

# Per-entity scope for the screen config.  List of energy_sensor entity_ids
# whose solar coefficients learn and predict against the installation-level
# `screen_config` + `solar_correction_percent`.  Entities NOT in the list
# effectively get `screen_config=(False, False, False)` — their coefficients
# learn and predict against pure transmittance=1.0 regardless of the
# slider.  Purpose: a unit in a room with no screens (e.g. a second-floor
# heat pump serving a west-facing room without motorised screens) should
# not absorb an avg transmittance it never physically experiences.  Default
# on upgrade / fresh install: all energy sensors included (preserves
# pre-#xxx behaviour).
CONF_SCREEN_AFFECTED_ENTITIES = "screen_affected_entities"

# Per-entity scope for solar coefficient learning + prediction (#962).
# Mirrors the screen_affected / aux_affected pattern: explicit user list of
# energy sensors whose consumption responds to solar gain.  Entities outside
# the list are excluded from all five solar learning paths (NLMS, inequality,
# cold-start, batch-fit, apply-implied) AND from the read path
# (calculate_unit_coefficient returns zero-vector instead of falling back to
# DEFAULT_SOLAR_COEFF_HEATING decomposition).  None / missing → default to all
# energy_sensors (legacy behaviour, no behaviour change on upgrade).
CONF_SOLAR_AFFECTED_ENTITIES = "solar_affected_entities"

DEFAULT_SOLAR_AZIMUTH = 180

WIND_UNIT_MS = "m/s"
WIND_UNIT_KMH = "km/h"
WIND_UNIT_KNOTS = "knots"

# Conversion Constants
MS_TO_KMH = 3.6
MS_TO_KNOTS = 1.94384

# Learning Constants
PER_UNIT_LEARNING_RATE_CAP = 0.03   # 3% max EMA rate for base/aux per-unit learning
SOLAR_COEFF_CAP = 5.0               # Max solar coefficient (kW per full sun)
COLD_START_SOLAR_DAMPING = 0.75     # Dampen cold-start solar estimates; base model noise inflates early samples
NLMS_STEP_SIZE = 0.10               # NLMS mu for solar coefficient learning (converges in ~10 qualifying hours)
NLMS_REGULARIZATION = 0.05          # NLMS epsilon: step-size denominator floor (mu / (||s||^2 + eps)).  Attenuates updates when input power is weak; does NOT shrink the coefficient toward zero.
SOLAR_DEAD_ZONE_THRESHOLD = 15      # Consecutive zero-impact sunny hours before forcing coefficient reset
# Solar shutdown detection (#838): identifies VP units whose thermostat cut
# the compressor because sun-heated rooms exceeded setpoint.  Such hours
# inflate the NLMS coefficient (actual_impact = base - 0 = base) and
# contaminate the base model via solar_normalization_delta.  Detection uses
# only data available at the call site (no historical tracking).
SOLAR_SHUTDOWN_ACTUAL_FLOOR = 0.03   # kWh — below this, unit is effectively off
SOLAR_SHUTDOWN_RATIO = 0.15          # actual/expected below this = shutdown
# Fallback default for shutdown-detection base gate.  Individual units may
# override this via ``_per_unit_min_base_thresholds`` populated by
# ``_calibrate_per_unit_min_base_thresholds`` (#871).  The per-unit path
# lets small loads (termostat, varmekabel) and low-min-modulation heat
# pumps (Panasonic 3 kW, Toshiba at mild temps) participate in learning
# below this global floor when their own noise floor warrants it.
SOLAR_SHUTDOWN_MIN_BASE = 0.15       # kWh — fallback; per-unit overrides preferred
SOLAR_SHUTDOWN_MIN_MAGNITUDE = 0.3   # potential vector magnitude — must be sunny
# Minimum per-unit base demand for solar NLMS learning.  Below this, the
# actual_impact = base - actual residual is dominated by VP cycling noise,
# not solar signal.  Separate from SOLAR_SHUTDOWN_MIN_BASE (which gates
# shutdown detection) because the two serve different purposes even though
# the values happen to be the same default today.
# Fallback default; per-unit overrides populated from dark-hour p10 (#871)
# take precedence.
SOLAR_LEARNING_MIN_BASE = 0.15       # kWh — fallback; per-unit overrides preferred

# Per-unit min-base auto-calibration.  Computes a per-sensor
# noise floor from dark-hour (solar_factor < 0.05) actual consumption
# and uses it as the NLMS + inequality + shutdown-detection gate,
# replacing the global 0.15 fallback when sufficient data exists.
PER_UNIT_MIN_BASE_FLOOR = 0.03              # Absolute floor on calibrated threshold
# Absolute ceiling sized for residential heat pumps up to ~10-12 kW nameplate
# running continuously at minimum modulation (~800-1000 W) in cold weather.
# Larger than this suggests a non-VP load scoped onto the sensor or an
# always-on circuit — the ratio-guard below is the primary filter for that
# class; this ceiling is a safety net.
PER_UNIT_MIN_BASE_CEILING = 1.5
PER_UNIT_MIN_BASE_MIN_SAMPLES = 20          # Min dark-hour samples for p10 to be trusted
PER_UNIT_MIN_BASE_MIN_HOURS_OF_LOG = 14 * 24  # 14 days × 24h before calibration runs
PER_UNIT_MIN_BASE_MAX_RATE_OF_CHANGE = 0.5  # Max ±50 % change per recalibration
PER_UNIT_MIN_BASE_DARK_SOLAR_FACTOR = 0.05  # solar_factor below = dark hour
# Ratio-guard: reject when p10 is too close to the median.  A legitimate
# noise floor sits far below typical consumption (off-periods in the tail,
# active modulation in the mass).  When p10/median approaches 1.0 the
# sensor is measuring an always-on load — electric boiler mislabeled as
# heat-pump heating, sensor scoped to a shared circuit, etc. — and the
# p10 is not a noise floor at all.
PER_UNIT_MIN_BASE_MAX_P10_MEDIAN_RATIO = 0.9
LEARNING_BUFFER_THRESHOLD = 4
TARGET_TDD_WINDOW = 0.5  # Minimum TDD accumulation for seamless rolling window efficiency
MIN_EXTRAPOLATION_DELTA_T = 0.5  # Minimum Delta T (Degrees) required to trust extrapolation source

# SNR-weighted base-model learning (#866).
# When True, base-bucket EMA uses signal-to-noise weighting instead of
# solar_normalization_delta compensation.  Target becomes raw actual;
# step size is scaled by snr_weight(solar_factor, shutdown_state).
# Dark hours retain full rate; sunny hours contribute proportional to
# their signal quality.
SNR_WEIGHT_FLOOR = 0.1  # Minimum weight for sunny hours (avoids bucket starvation)
SNR_WEIGHT_K = 3.0      # Slope: w = max(FLOOR, 1 − K × solar_factor)

# Global base EMA: skip threshold for solar-saturated hours.
# When the estimated global net (base − solar_normalization_delta) is below
# this value the EMA update is suppressed.  At 0.0 only fully-clipped hours
# are skipped (global_net = 0); raise to e.g. 0.010 (≈ 10 W) to also skip
# near-saturated hours where the learning signal is similarly unreliable.
GLOBAL_BASE_SATURATION_SKIP_KWH = 0.0

# Global learning (base and aux) pauses for an hour when the units that did
# not report make up at least this share of the house's expected base that
# hour (``helpers.global_learning_paused``).  Their energy is missing from the
# total, so the bucket would learn a total that is low by this share.  Below
# it the bias stays under 10 % even if the sensor never returns, inside the
# 15 % ``diagnose_model`` accepts for a healthy bucket, and a small dead
# sensor does not stop the house from learning.
GLOBAL_LEARNING_MISSING_SHARE = 0.10

# Inequality learning for solar shutdown hours.
# Hours flagged as shutdown (by detect_solar_shutdown_entities) feed a
# parallel one-sided learner.  The learner enforces
# ``coeff · battery_filtered_potential ≥ INEQUALITY_MARGIN × base``
# via projected gradient with step ``INEQUALITY_STEP_SIZE``, distributing
# the deficit across non-zero components of the battery-filtered potential
# vector.  Non-negativity and ``SOLAR_COEFF_CAP`` clamps are preserved.
# Rationale: a shutdown hour carries physical information (solar gain was
# at least enough to cover base demand) that the equality-only NLMS path
# would otherwise discard.  On low-demand units the discard would create
# a permanent ceiling on west-coefficient convergence.
INEQUALITY_STEP_SIZE = 0.05   # Half of NLMS_STEP_SIZE — conservative for new mechanism
INEQUALITY_MARGIN = 0.9       # Constraint: coeff·potential ≥ MARGIN × base (10% buffer)

# Batch-fit solar coefficients (#884).  A periodic offline least-squares
# Periodic batch Tobit MLE fit over the modulating-regime hourly log
# (#884 LS introduction; #904 stage 2 swap to censoring-aware Tobit).
# Escapes the mild-weather catch-22 where NLMS and inequality both
# produce zero signal because expected base demand is near zero (e.g.
# west sun peaks during the warmest part of the day).  Saturation-
# clipped samples (HP fully off because the room got warm) are now
# kept as right-censored data with threshold ``T = ratio × base``,
# instead of being dropped as #884 did — Tobit's Mills-ratio
# likelihood term recovers slope information from the censoring
# point itself.  Per (entity, mode) — heating and cooling regimes
# are fit independently.  Damping factor revised after one season
# of data.
BATCH_FIT_DAMPING = 0.3              # new = α × tobit + (1 - α) × current
BATCH_FIT_SATURATION_RATIO = 0.95    # Censoring threshold: T_i = ratio × base_i

# Service name for the 4D shadow batch-fit (#954).  Strict shadow —
# writes only to ``_solar_coefficients_4d_per_unit``; no production
# read-path consumer yet.
SERVICE_BATCH_FIT_SOLAR_4D = "batch_fit_solar_4d"

# Tobit MLE solver (#904).  Type-I right-censored Gaussian regression
# for solar coefficients.  Used by ``compute_tobit_for_diagnose``
# (stage 0+1 shadow surface in ``diagnose_solar``) AND by
# ``batch_fit_solar_coefficients`` (stage 2 live solver swap).
# Sample-size gates are two-pronged: ``|U| ≥ TOBIT_MIN_UNCENSORED``
# pre-fit (σ identifiability) and ``n_eff ≥ TOBIT_MIN_NEFF`` post-fit
# (slope identifiability) — censored samples that sit far inside the
# censoring region carry near-zero λ(q) and add no slope info, so we
# cannot count raw |C| toward effective sample size.
TOBIT_MIN_UNCENSORED = 20            # |U| floor — σ identifiability gate
TOBIT_RUNNING_WINDOW = 200           # #904 stage 3 — sliding-window cap for the live learner's recent-sample buffer.  Bounded memory (≈200 × 32 bytes ≈ 6 KB per (entity, regime) at peak); covers ~30 days of qualifying hours for a typical heating-active VP.  Newton iteration on the current window each hour.

# Outlier robustness (#919)
OUTLIER_RESIDUAL_WINDOW = 50        # Window size for the robust residual filter
OUTLIER_K_THRESHOLD = 5.0           # Filter samples where |residual| > k * sigma_robust
OUTLIER_MIN_SAMPLES = 20            # Wait for enough baseline before filtering
OUTLIER_REJECTED_POOL_SIZE = 20
OUTLIER_PROMOTION_THRESHOLD = 10
HARD_OUTLIER_CAP_FACTOR = 10.0
HARD_OUTLIER_SANITY_MULTIPLIER = 10.0
TOBIT_MIN_NEFF = 40                  # |U| + Σ_C λ(q)(λ(q)−q) floor — slope identifiability
TOBIT_MAX_ITER = 30                  # Projected-Newton iter cap
TOBIT_CONV_TOL = 1e-6                # ‖step‖∞ on (c, log σ)
TOBIT_Q_CLIP = -5.0                  # Lower trust-region clip on q = (T − c·s)/σ (Greene §17.3)

# Plausibility-gate v2 (#918, 1.3.5 default-on) — automatic discriminator
# applied inside ``_update_unit_tobit_live`` after the Tobit fit succeeds.
# Replaces the manual ``tobit_live_entities`` allow-list as the primary
# gate so default-on Tobit can ship without asking users to opt-in
# per-entity.
#
# Rationale: Tobit's value-add is recovering large coefficients from
# censoring information, but only meaningful when the uncensored
# samples have SOME slope to enhance.  Pure-noise loads (small
# electric circuits, wine cellars, garage sockets) have no uncensored
# slope anywhere — their Tobit fit is censoring-pattern-driven only,
# producing non-physical coefficients.  Magnitude-ratio
# ``|OLS|/|Tobit|`` failed to discriminate (Toshiba VP: 0.30,
# noise-load gjæringskjeller: 0.36 — VP ratio is LOWER because
# Tobit's amplification factor is similar regardless of the
# underlying physical reality).  OLS-max-direction across S/E/W is
# the right discriminator: legitimate VPs always show some
# uncensored signal in some direction; noise loads do not.
#
# Calibration on maintainer install (2026-04-30, 10-day window):
# Toshiba 0.33, Mitsubishi 0.12, gjæringskjeller 0.04, vinkjeller
# 0.005, garage 0.007, yaser-socket 0.009.  Threshold 0.10 sits in
# the gap.  Bump rule: revisit after N≥3 multi-install observations
# of legitimate-VP false-positives (real solar response, OLS max <
# 0.10) OR noise-load false-negatives (no real solar response, OLS
# max ≥ 0.10).  Both directions logged at info-level when the
# plausibility-gate fires so multi-install evidence accumulates
# passively post-default-on.
PLAUSIBILITY_MIN_OLS_MAX_DIRECTION = 0.10   # Largest |OLS_d| across S/E/W must clear this for Tobit to pass
PLAUSIBILITY_MIN_TOBIT_MAGNITUDE = 0.05     # Skip plausibility-check when Tobit fit is itself near-zero (no harm: zero writes through)

# Plausibility-gate v2 — direction-agreement check.  Magnitude-only
# discrimination misses a real failure mode: Tobit's projected-Newton
# active-set can pin a direction at zero from a wrong warm-start (e.g.
# NLMS-cold-start delivers ``{s: 1.0, e: 0, w: 0}`` to Tobit while real
# signal has shifted to W-dominant), producing a wrong-direction
# magnitude that satisfies ``ols_max ≥ 0.10`` because OLS-on-uncensored
# correctly identifies the W-direction signal.  The cosine check
# requires Tobit's coefficient vector to point in roughly the same
# direction as OLS-on-uncensored — catches the warm-start direction
# pinning failure.  Threshold 0.5 ≈ 60° mismatch tolerance — lenient
# enough that random noise doesn't trip it on legitimate fits.  Not
# applied on cooling regime (cooling has no censoring → Tobit ≡ OLS
# exactly → cosine ≡ 1).
PLAUSIBILITY_MIN_DIRECTION_COSINE = 0.5

# Plausibility-gate v2 — general step-size limiter on Tobit's per-hour
# delta.  Cap each direction's per-hour change to 30 % of the prior
# coefficient's maximum component whenever ANY direction's proposed
# step exceeds that cap.  Triggered by step magnitude alone (not
# plausibility-block history): fires both on the post-block recovery
# path AND on any other hour where Tobit's Newton step would produce
# a large discontinuity (e.g. fast-changing data, late-converging
# warm-start).  On the worst-case post-block jump (NLMS-converged
# 0.55 → Tobit-fit 1.65 = 200 % single-hour step), the limiter spreads
# convergence over ~5 hours: 0.715 → 0.929 → 1.207 → 1.569 → 1.65.
# Skipped on cold-start (``prior_max < 0.05``) — there's no prior to
# cushion against and the bootstrap step would otherwise stay clamped
# at zero.  Applied uniformly across heating and cooling regimes.
PLAUSIBILITY_RATE_LIMIT_FRACTION = 0.30

# Apply-implied-coefficient guard parameters (#884 follow-up).  The
# diagnose_solar implied-LS fit is precise but can be noisy on
# data-sparse installations, especially for directions where solar
# rarely arrives (e.g. west on a south-facing house).  The apply
# service evaluates per-direction stability across the diagnose
# stability_windows: a sign-flip OR > MAX_SPREAD ratio between
# windows means that component is noise-dominated and gets skipped
# (current value preserved); stable components are written.  The
# ``force`` service flag overrides per-component skipping.
APPLY_IMPLIED_MAX_SPREAD = 3.0          # max(|w|) / min(|w|) > this → unstable
APPLY_IMPLIED_NEAR_ZERO = 0.05          # all |w| below this → stable (effectively zero)
APPLY_IMPLIED_MIN_QUALIFYING_HOURS = 30 # at least this many qualifying hours required

# Cloud Coverage Default (when weather entity has unknown state)
DEFAULT_CLOUD_COVERAGE = 50.0

# Mixed Mode Detection Bounds (aux fraction for learning eligibility)
MIXED_MODE_LOW = 0.20   # Below this = mostly normal heating
MIXED_MODE_HIGH = 0.80  # Above this = mostly aux heating

# Aux Cooldown / Decay Mechanism (Prevent Thermal Lag Sampling Bias)
COOLDOWN_MIN_HOURS = 2              # Minimum hours to lock learning after Aux turns off
COOLDOWN_MAX_HOURS = 6              # Maximum safety timeout for the lock
COOLDOWN_CONVERGENCE_THRESHOLD = 0.92 # Convergence ratio (Actual/Expected) to exit early

# Dual Interference Guard (kWh threshold for both solar and aux)
DUAL_INTERFERENCE_THRESHOLD = 0.1

# Forecast Confidence Thresholds
CONFIDENCE_MIN_SAMPLES = 7          # Below this = "low" confidence
CONFIDENCE_HIGH_SAMPLES = 14        # Above this + low error = "high"
CONFIDENCE_HIGH_ERROR_MAX = 2.0     # p50 error ceiling for "high"
CONFIDENCE_MEDIUM_ERROR_MAX = 4.0   # p50 error ceiling for "medium"
FORECAST_COMPARISON_FACTOR = 0.9    # 10% better threshold for source comparison

# Thermal Load Stress Index Thresholds (% of max historical load)
STRESS_INDEX_LIGHT = 30
STRESS_INDEX_MODERATE = 60
STRESS_INDEX_HEAVY = 90

# Typical Day Matching
TYPICAL_DAY_TEMP_TOLERANCE = 1.0    # +/- degrees C for temperature matching
TYPICAL_DAY_WIND_TOLERANCE = 2.0    # m/s deviation from global average
TYPICAL_DAY_MIN_SAMPLES = 3
TYPICAL_DAY_HIGH_CONFIDENCE = 7

# TDD Stability Guard
TDD_STABILITY_THRESHOLD = 0.05     # TDD/hour minimum (~1.2C delta)

# Deviation Detection
DEVIATION_MIN_OBSERVATIONS = 5
DEVIATION_MIN_KWH = 0.2
DEVIATION_TOLERANCE_NEW = 0.75      # High tolerance for new data (0 obs)
DEVIATION_TOLERANCE_MATURE = 0.30   # Standard tolerance at maturity
DEVIATION_MATURITY_COUNT = 20.0     # Observations for full maturity
# The unusual flag is raised once the score has stayed above its threshold for
# this long, and cleared when it falls below this share of it.  The score is
# recomputed every minute and wanders across a bare threshold: a simulated
# winter unit using 33 % too much flipped 7.9 times a day, 1.3 with these.
DEVIATION_FLAG_RAISE_MINUTES = 30
DEVIATION_FLAG_CLEAR_RATIO = 0.80

# Forecast Defaults (Safeguards for missing history)
DEFAULT_UNCERTAINTY_P50 = 1.0
DEFAULT_UNCERTAINTY_P95 = 2.0

# Week-horizon forecast accuracy.  The 7-day plan is snapshotted every
# midnight and later scored as a week SUM against daily_history actuals —
# measuring "what do we usually miss by for a week" directly instead of
# constructing it from day-ahead errors (which underrepresent days 2-7
# and ignore day-to-day error correlation).
WEEK_PLAN_RETENTION_DAYS = 120        # stored midnight 7-day plans (8 floats/day)
WEEK_HORIZON_STATS_WINDOW_DAYS = 90   # trailing percentile window — keeps errors in the current load regime
WEEK_HORIZON_MIN_WINDOWS = 14         # scorable windows before the range band is surfaced (~2 independent weeks of evidence; rolling windows overlap)

# Storage
STORAGE_VERSION = 10  # v10: balance point recorded on each daily_history day (see storage.py:_migrate_v9_to_v10)

# Solar-window obstruction gate (v9).  Each facade per entity carries
# two independent critical elevations: ``critical_elev_low`` (below
# which terrain / neighbouring buildings block direct beam) and
# ``critical_elev_high`` (above which an overhang / terrace blocks
# direct beam).  ``pot_dir_facade`` is zeroed in
# ``calculate_unit_potential_4d`` when ``sun_elev < low`` OR
# ``sun_elev > high``; diffuse is unaffected.  ``None`` per boundary
# = no gate on that side (default).  Two independent brute-force
# searches are run per facade by ``fit_solar_obstruction``: a low-
# horizon search (inverted gate — samples BELOW cutoff zeroed) and a
# high-horizon search (samples ABOVE cutoff zeroed, legacy behaviour).
# Shutdown-flagged hours constrain the feasible range (hard constraint:
# a shutdown sample at elevation E proves unobstructed sun at E, so
# ``low < E < high``) but do NOT participate in SSE scoring.
#
# MIN_ELEV_DEG lowered from 15° to 5° because real-world fits were
# clipping on the floor (multiple installs producing best_critical_elev
# = 15° simultaneously on west facades — pathognomonic for "search range
# truncates the true minimum").  The per-side sample-count gate
# (OBSTRUCTION_FIT_MIN_SAMPLES_PER_SIDE = 10) prevents the lower range
# from picking up noise on installs that have no low-elevation samples
# — candidates below the data's elev range fail the n_below gate.
# LOW / HIGH suffixes distinguish the two independent brute-force
# sweeps in the v9 solar-window fit.
OBSTRUCTION_FIT_LOW_MIN_ELEV_DEG = 5.0
OBSTRUCTION_FIT_LOW_MAX_ELEV_DEG = 40.0   # lower horizon typically ≤ 30-35°
OBSTRUCTION_FIT_HIGH_MIN_ELEV_DEG = 15.0  # upper horizon typically ≥ 20-25°
OBSTRUCTION_FIT_HIGH_MAX_ELEV_DEG = 70.0
OBSTRUCTION_FIT_STEP_DEG = 1.0
OBSTRUCTION_FIT_MIN_SAMPLES_PER_SIDE = 10
# Raised from 0.10 to 0.30 (#1020).  Genuine geometric step-functions
# produce SSE improvement in the 0.50-0.80 range when data covers them
# cleanly; the 0.10 floor allowed cosmetic-noise fits to pass.  0.30
# cuts out the marginal regime where artifacts dominate without
# losing real-geometry detection.  Combined with the multi-window
# stability gate, physical-plausibility prior, and suggestion-rather-
# than-auto-write default, this scopes the obstruction path to
# informed decisions rather than automatic convergence.
OBSTRUCTION_FIT_SSE_IMPROVEMENT_THRESHOLD = 0.30
OBSTRUCTION_FIT_DOMINANCE_RATIO = 0.5
# Physical-plausibility prior (#1020).  Terrain horizons above 20° are
# extremely rare (would require fjellvegg or close-neighbour wall);
# overhangs below 20° are architecturally unusual.  Fits landing
# outside these bounds are surfaced with ``applicable_reason =
# "physically_implausible"`` and never produce a suggested gate.
# Users with genuine outliers (rare) can still write manually via
# ``apply_obstruction_gate`` (also range-validated; use ``force`` if
# you really mean it — currently not implemented because no install
# in the wild has needed it).
OBSTRUCTION_LOW_PLAUSIBLE_RANGE = (2.0, 20.0)
OBSTRUCTION_HIGH_PLAUSIBLE_RANGE = (20.0, 60.0)
# Cooling-data floor for HIGH-gate auto-suggestion (#1020).  At
# northern latitudes with heating-only data, sun rarely climbs high
# enough to populate the HIGH regime — the fit will either find
# nothing or "find" a marginal artifact reflecting noise rather than
# geometry.  Below this floor of cooling-mode samples per facade,
# the HIGH sweep is skipped honestly with
# ``insufficient_cooling_for_high_regime``.  LOW sweep is unaffected
# (heating-mode data covers low elevations year-round).
OBSTRUCTION_FIT_MIN_COOLING_SAMPLES_FOR_HIGH = 50
# Multi-window stability gate (#1020).  The fit is re-run on three
# overlapping time windows; a boundary becomes ``applicable`` only
# when ≥ MIN_AGREEING of the windows produce a best_critical_elev
# within ±TOLERANCE_DEG of each other (and all values pass the
# plausibility prior).  Single-window agreement is insufficient —
# only consistency over time is artifact-immune.  Calibration-era
# transitions (e.g. the SCREEN_DIRECT_TRANSMITTANCE 0.08 → 0.30 fix)
# leave fingerprints that this gate naturally rejects without
# explicit era tracking.
OBSTRUCTION_STABILITY_WINDOWS = (30, 60, 90)
OBSTRUCTION_STABILITY_TOLERANCE_DEG = 3.0
OBSTRUCTION_STABILITY_MIN_AGREEING = 2
# Adaptive kNN-window parameters for the local SSE test.  Shared across
# both the low-horizon and high-horizon brute-force sweeps.  The window
# selects the ``K_PER_SIDE`` nearest samples below and above each
# candidate cutoff (by elevation distance).  This decouples the
# discontinuity test from samples far from the hypothesised edge — a
# sample at 65° elevation no longer participates in the score for an
# edge at 25°.  WINDOW_MAX_ANGULAR_DEG caps the angular span; if the
# K_PER_SIDE nearest samples on either side fall outside this span,
# the candidate is skipped.  K_PER_SIDE = 20 balances statistical
# power against locality; MIN_SAMPLES_PER_SIDE remains the absolute
# floor.
OBSTRUCTION_FIT_WINDOW_K_PER_SIDE = 20
OBSTRUCTION_FIT_WINDOW_MAX_ANGULAR_DEG = 25.0
# Absolute amplitude gate — defends against the relative-SSE-threshold
# being too permissive on entities with weak directional signals
# (diffuse-dominated units where sse_flat itself is in the noise-floor
# range).  Per-sample RMS reduction must exceed this value in kWh for
# the gate to be considered learnable, in addition to the relative
# improvement gate.  0.05 kWh/sample ≈ 50 Wh/hour, around 1-10 % of
# typical HP electrical input — below this is noise floor.
OBSTRUCTION_FIT_MIN_RMS_REDUCTION_KWH = 0.05
# Minimum shutdown-sample count required before the low/high cutoff
# constraint kicks in.  Shutdown detection has known noise — a single
# false-positive at an extreme elevation would otherwise permanently
# block the gate via raw ``min``/``max`` constraint.  Requiring at
# least N samples to support the constraint (and indexing into the
# sorted shutdown elevations from the N-th lowest / highest) shields
# the fit from individual outliers while preserving the hard
# constraint when the shutdown evidence is real.
OBSTRUCTION_FIT_SHUTDOWN_CONSTRAINT_MIN_N = 3
# Minimum gap between learned low and high cutoffs.  Without shutdown
# data, the two sweeps are independent and noisy small-sample fits
# can produce inverted or near-inverted windows that gate the entire
# facade.  The combined-window sanity check refuses to write when
# ``high - low < MIN_WINDOW_DEG``; conservative default of 10° rules
# out only physically implausible configurations.
OBSTRUCTION_FIT_MIN_WINDOW_DEG = 10.0
STORAGE_KEY = f"{DOMAIN}.storage"

# Solar model version (#904 stage 3 blocker 2 — manual reset hook).  Bump
# this whenever ``solar.py`` formulas / constants change in a way that
# affects the ``effective_solar_vector`` values we log at hour boundary.
# On Tobit live-learner load, if the stored model version differs from
# this constant the running sufficient-statistic is zeroed and rebuilt
# from cold-start (NLMS fallback fires until n_eff ≥ TOBIT_MIN_NEFF
# again).  Without this, Tobit would silently fit against logged
# vectors that no longer match the model it reconstructs against.
#
# Bump checklist (when in doubt, bump):
# - SolarCalculator azimuth-projection formula
# - Kasten cloud exponent or any cloud-factor constant
# - Air-mass formula or its base
# - Screen transmittance formula or constants (DEFAULT_SOLAR_MIN_TRANSMITTANCE,
#   SCREEN_DIRECT_TRANSMITTANCE, COMPOSITE_LEGACY_FLOOR)
# - Solar-vector decomposition (S/E/W projection logic)
# Not affected:
# - Coefficient-learning constants (NLMS step, regularization, etc.)
# - Tobit solver internals (TOBIT_MAX_ITER, TOBIT_CONV_TOL)
# - Storage / serialization changes that don't alter the logged value
SOLAR_MODEL_VERSION = 1

# Attributes
ATTR_EFFICIENCY = "efficiency_kwh_tdd"
ATTR_PREDICTED = "predicted_kwh"
ATTR_DEVIATION = "deviation_percent"
ATTR_TDD = "thermal_degree_days"
ATTR_FORECAST_TODAY = "forecast_today_kwh"
ATTR_CORRELATION_DATA = "correlation_data"
ATTR_LAST_HOUR_ACTUAL = "last_hour_actual_kwh"
ATTR_LAST_HOUR_EXPECTED = "last_hour_expected_kwh"
ATTR_LAST_HOUR_DEVIATION = "last_hour_deviation_kwh"
ATTR_LAST_HOUR_DEVIATION_PCT = "last_hour_deviation_pct"
ATTR_POTENTIAL_SAVINGS = "potential_savings"
ATTR_ENERGY_TODAY = "energy_today_kwh"
ATTR_EXPECTED_TODAY = "expected_today_kwh"
ATTR_TDD_DAILY_STABLE = "tdd_daily_stable"
ATTR_TDD_SO_FAR = "tdd_so_far_today"
ATTR_DEVIATION_BREAKDOWN = "deviation_breakdown"

# Temperature Stats Attributes
ATTR_TEMP_LAST_YEAR_DAY = "temp_last_year_day"
ATTR_TEMP_LAST_YEAR_WEEK = "temp_last_year_week"
ATTR_TEMP_LAST_YEAR_MONTH = "temp_last_year_month"
ATTR_TEMP_FORECAST_TODAY = "temp_forecast_today"
ATTR_TEMP_ACTUAL_TODAY = "temp_actual_today"
ATTR_TEMP_ACTUAL_WEEK = "temp_actual_week"
ATTR_TEMP_ACTUAL_MONTH = "temp_actual_month"

# TDD Stats Attributes
ATTR_TDD_YESTERDAY = "tdd_yesterday"
ATTR_TDD_LAST_7D = "tdd_last_7d_avg"
ATTR_TDD_LAST_30D = "tdd_last_30d_avg"

# Efficiency Stats Attributes
ATTR_EFFICIENCY_YESTERDAY = "efficiency_yesterday"
ATTR_EFFICIENCY_LAST_7D = "efficiency_last_7d_avg"
ATTR_EFFICIENCY_LAST_30D = "efficiency_last_30d_avg"
ATTR_EFFICIENCY_FORECAST_TODAY = "efficiency_forecast_today"

# Solar Attributes
ATTR_SOLAR_FACTOR = "solar_factor"
ATTR_SOLAR_IMPACT = "solar_impact_kwh"
ATTR_MIDNIGHT_FORECAST = "midnight_forecast_kwh"
ATTR_MIDNIGHT_UNIT_ESTIMATES = "midnight_unit_estimates"
ATTR_MIDNIGHT_UNIT_MODES = "midnight_unit_modes"
ATTR_FORECAST_UNCERTAINTY = "forecast_uncertainty"
ATTR_FORECAST_BLEND_CONFIG = "forecast_blend_config"
ATTR_FORECAST_ACCURACY_BY_SOURCE = "forecast_accuracy_by_source"
ATTR_FORECAST_DETAILS = "forecast_details"

# Internal (NOT an attribute): per-source accuracy fields consumed by
# HeatingForecastDetailsSensor.native_value. Lives as a sibling key on
# coordinator.data, deliberately outside ATTR_FORECAST_DETAILS — see the
# comment on the ATTR_FORECAST_DETAILS assembly in coordinator.py.
KEY_FORECAST_ACCURACY_INTERNAL = "forecast_accuracy_internal"

ATTR_SOLAR_POTENTIAL = "solar_potential_kw"
ATTR_RECOMMENDATION_STATE = "recommendation_state"

# Recommendation States
RECOMMENDATION_MAXIMIZE_SOLAR = "maximize_solar"
RECOMMENDATION_INSULATE = "insulate"
RECOMMENDATION_MITIGATE_SOLAR = "mitigate_solar"

# Sensor Names (Suffixes)
SENSOR_EFFICIENCY = "Efficiency"
SENSOR_WEATHER_PLAN_TODAY = "Weather Plan Today"
SENSOR_EFFECTIVE_WIND = "Effective Wind"
SENSOR_CORRELATION_DATA = "Correlation Data"
SENSOR_LAST_HOUR_ACTUAL = "Last Hour Actual"
SENSOR_LAST_HOUR_EXPECTED = "Last Hour Expected"
SENSOR_LAST_HOUR_DEVIATION = "Last Hour Deviation"
SENSOR_ENERGY_TODAY = "Energy Consumption Today"
SENSOR_ENERGY_BASELINE_TODAY = "Energy Baseline Today"
SENSOR_ENERGY_ESTIMATE_TODAY = "Energy Estimate Today"
SENSOR_FORECAST_DETAILS = "Forecast Details"
SENSOR_THERMAL_STATE = "Thermal State"

# Cloud Coverage Map (Fallback for text states)
CLOUD_COVERAGE_MAP = {
    "clear-night": 0,
    "sunny": 0,
    "partlycloudy": 50,
    "cloudy": 85,
    "rainy": 95,
    "pouring": 100,
    "fog": 100,
    "hail": 100,
    "lightning": 95,
    "lightning-rainy": 95,
    "snowy": 100,
    "snowy-rainy": 100,
    "windy": 50,
    "windy-variant": 50,
    "exceptional": 50,
}


def convert_from_ms(value: float, unit: str) -> float:
    """Convert value from m/s to unit."""
    if unit == WIND_UNIT_KMH:
        return value * MS_TO_KMH
    if unit == WIND_UNIT_KNOTS:
        return value * MS_TO_KNOTS
    return value

def convert_to_ms(value: float, unit: str) -> float:
    """Convert value from unit to m/s."""
    if unit == WIND_UNIT_KMH:
        return value / MS_TO_KMH
    if unit == WIND_UNIT_KNOTS:
        return value / MS_TO_KNOTS
    return value

# Wind Stats Attributes
ATTR_WIND_LAST_YEAR_DAY = "wind_last_year_day"
ATTR_WIND_LAST_YEAR_WEEK = "wind_last_year_week"
ATTR_WIND_LAST_YEAR_MONTH = "wind_last_year_month"
ATTR_WIND_ACTUAL_TODAY = "wind_actual_today"
ATTR_WIND_ACTUAL_WEEK = "wind_actual_week"
ATTR_WIND_ACTUAL_MONTH = "wind_actual_month"

# New Model Comparison Sensor Names
SENSOR_MODEL_COMPARISON_DAY = "Model Comparison Day"
SENSOR_MODEL_COMPARISON_WEEK = "Model Comparison Week"
SENSOR_MODEL_COMPARISON_MONTH = "Model Comparison Month"
SENSOR_WEEK_AHEAD_FORECAST = "Week Ahead Forecast"
SENSOR_PERIOD_COMPARISON = "Period Comparison"
SENSOR_DAILY_LEARNING = "Daily Learning"

ATTR_SOLAR_PREDICTED = "solar_predicted_kwh"
ATTR_DAILY_FORECAST = "daily_forecast"
ATTR_WEEKLY_SUMMARY = "weekly_summary"
ATTR_FORECAST_RANGE_MIN = "forecast_range_min"
ATTR_FORECAST_RANGE_MAX = "forecast_range_max"
ATTR_AVG_TEMP_FORECAST = "avg_temperature"
ATTR_AVG_WIND_FORECAST = "avg_wind_speed"
ATTR_COLDEST_DAY = "coldest_day"
ATTR_WARMEST_DAY = "warmest_day"
ATTR_TYPICAL_WEEK_KWH = "typical_week_kwh"
ATTR_VS_TYPICAL_KWH = "vs_typical_kwh"
ATTR_VS_TYPICAL_PCT = "vs_typical_pct"
ATTR_PEAK_DAY = "peak_day"
ATTR_LIGHTEST_DAY = "lightest_day"
ATTR_WEEK_START_DATE = "week_start_date"
ATTR_WEEK_END_DATE = "week_end_date"

# Source Selection Constants
CONF_OUTDOOR_TEMP_SOURCE = "outdoor_temp_source"
CONF_WIND_SOURCE = "wind_source"
CONF_WIND_GUST_SOURCE = "wind_gust_source"
CONF_SECONDARY_WEATHER_ENTITY = "secondary_weather_entity"
CONF_FORECAST_CROSSOVER_DAY = "forecast_crossover_day"
CONF_AUX_AFFECTED_ENTITIES = "aux_affected_entities"
CONF_INDOOR_TEMP_SENSOR = "indoor_temp_sensor"
CONF_THERMAL_MASS = "thermal_mass_kwh_per_degree"
DEFAULT_THERMAL_MASS = 0.0
CONF_DAILY_LEARNING_MODE = "daily_learning_mode"
CONF_TRACK_C = "track_c_enabled"
CONF_MPC_ENTRY_ID = "mpc_entry_id"
CONF_MPC_MANAGED_SENSOR = "mpc_managed_sensor"

SOURCE_SENSOR = "sensor"
SOURCE_WEATHER = "weather"

DEFAULT_FORECAST_CROSSOVER_DAY = 4

# Modes
MODE_HEATING = "heating"
MODE_COOLING = "cooling"
MODE_OFF = "off"
MODE_GUEST_HEATING = "guest_heating"
MODE_GUEST_COOLING = "guest_cooling"
MODE_DHW = "dhw"

GUEST_MODES = frozenset({MODE_GUEST_HEATING, MODE_GUEST_COOLING})

# Modes excluded from global model learning (Track B/C).
# Cooling participates in the global model since #801 introduced
# saturation-aware solar normalization that correctly handles mixed
# heating+cooling regimes via per-unit mode-signed solar deltas.
MODES_EXCLUDED_FROM_GLOBAL_LEARNING = frozenset({
    MODE_OFF,
    MODE_DHW,
}) | GUEST_MODES

# How much of a unit the global model contains (helpers.guest_model_weight) is
# measured on the hours within this many degrees of the hour in question, or
# on every logged hour when fewer than this many of them are that close.
GUEST_WEIGHT_TEMP_BAND = 2
GUEST_WEIGHT_MIN_HOURS = 24

# Canonical wind-bucket key for per-unit cooling-mode samples.  All
# cooling-mode per-unit learning writes land here regardless of actual
# wind, and per-unit cooling-mode prediction reads from here.  Never
# produced by coordinator._get_wind_bucket() (which only returns
# "normal" / "high_wind" / "extreme_wind" for heating), so the heating
# and cooling sample spaces stay cleanly separated inside the same
# [entity][temp_key][wind_bucket] structure.
COOLING_WIND_BUCKET = "cooling"

CONF_HOURLY_LOG_RETENTION_DAYS = "hourly_log_retention_days"
DEFAULT_HOURLY_LOG_RETENTION_DAYS = 90
HOURLY_LOG_RETENTION_OPTIONS = [90, 180, 365]
# The Archive choice (#1167, hourly_archive.py).  A flag of its own beside
# the number of days, which an older version still reads after a downgrade:
# it must be a number, and not below the 121 days the live log can hold, or
# that version deletes hours that are not archived yet.  The key is absent
# until Archive has been chosen once; from then on there may be files.
CONF_HOURLY_LOG_ARCHIVE = "hourly_log_archive"
ARCHIVE_RETENTION_DAYS_FALLBACK = 180
# A month is moved to the archive once all of it is older than this.
ARCHIVE_LIVE_DAYS = 90
# How far back services read when not asked for more: what the longest
# retention without an archive (365 days) holds.
ARCHIVE_DEFAULT_READ_DAYS = 365
# And at most, whatever is asked for: a year is about 40 MB in memory.
ARCHIVE_MAX_READ_DAYS = 730

# --- Heat-source type per unit (heat_source.py) ---
# Classes named after what the data can show.  Inferred: a unit that both
# heats and cools is a reversible heat pump; otherwise the curvature of its
# heating energy against degree-hours (the relative COP slope κ of
# calibrate_balance_point) says whether its COP depends on the outdoor
# temperature.  κ ≈ 0 is direct electric *or* ground source — a constant COP
# only rescales U, so energy data cannot tell those apart.
HEAT_SOURCE_UNKNOWN = "unknown"
HEAT_SOURCE_REVERSIBLE_HEAT_PUMP = "reversible_heat_pump"
HEAT_SOURCE_OUTDOOR_DEPENDENT_COP = "outdoor_dependent_cop"
HEAT_SOURCE_FLAT_COP = "flat_cop"
# Set by the user (or, for the MPC-managed sensor, by the MPC integration).
HEAT_SOURCE_DIRECT_ELECTRIC = "direct_electric"
HEAT_SOURCE_GROUND_SOURCE = "ground_source"
HEAT_SOURCE_AIR_TO_WATER = "air_to_water"
HEAT_SOURCE_AIR_TO_AIR = "air_to_air"
HEAT_SOURCE_TYPES = (
    HEAT_SOURCE_REVERSIBLE_HEAT_PUMP,
    HEAT_SOURCE_OUTDOOR_DEPENDENT_COP,
    HEAT_SOURCE_FLAT_COP,
    HEAT_SOURCE_DIRECT_ELECTRIC,
    HEAT_SOURCE_GROUND_SOURCE,
    HEAT_SOURCE_AIR_TO_WATER,
    HEAT_SOURCE_AIR_TO_AIR,
)
# The types a user can set, in the config flow or with
# ``set_heat_source_type`` — the devices.  The three inferred classes name a
# curve, not a device, and are never set by hand.
HEAT_SOURCE_USER_TYPES = (
    HEAT_SOURCE_DIRECT_ELECTRIC,
    HEAT_SOURCE_GROUND_SOURCE,
    HEAT_SOURCE_AIR_TO_WATER,
    HEAT_SOURCE_AIR_TO_AIR,
)
# ``set_heat_source_type`` value that clears the user's type.
HEAT_SOURCE_AUTO = "auto"
# Config entry: the user's type per energy sensor, ``{entity_id: type}``.
CONF_HEAT_SOURCE_TYPES = "heat_source_types"
# Config-flow fields (UI only, never stored): one entity list per user
# type, turned into CONF_HEAT_SOURCE_TYPES by ``_build_final_data``.
HEAT_SOURCE_FORM_FIELDS = {
    f"heat_source_{heat_source_type}_units": heat_source_type
    for heat_source_type in HEAT_SOURCE_USER_TYPES
}
# The shape of the heating curve each type implies (``None``: unknown).
HEAT_SOURCE_CURVE = {
    HEAT_SOURCE_REVERSIBLE_HEAT_PUMP: "outdoor",
    HEAT_SOURCE_OUTDOOR_DEPENDENT_COP: "outdoor",
    HEAT_SOURCE_AIR_TO_WATER: "outdoor",
    HEAT_SOURCE_AIR_TO_AIR: "outdoor",
    HEAT_SOURCE_FLAT_COP: "flat",
    HEAT_SOURCE_DIRECT_ELECTRIC: "flat",
    HEAT_SOURCE_GROUND_SOURCE: "flat",
}
# A curve class needs the whole supported κ set on one side: at or below
# 0.01 is flat, at or above 0.02 depends on the outdoor temperature (an
# air-to-air unit sits at ≈ 0.03–0.04).  In between, and a set spanning
# both, is unknown.  The set comes from calibrate_balance_point's
# profile-likelihood table, so thin or noisy data widens it into unknown.
HEAT_SOURCE_FLAT_MAX_COP_SLOPE = 0.01
HEAT_SOURCE_OUTDOOR_MIN_COP_SLOPE = 0.02
# The curve must also hold without the coldest 20 % of the unit's days.  A
# heat pump at its capacity limit on the coldest days (undersized, or
# helped by heat on another meter) flattens exactly where κ is measured and
# fits as flat; in simulation 6/6 such units classified flat without this
# check and 0/6 with it (all unknown).  Limit: a cap on 15–25 % of all
# days was always caught (16/16), a cap on 30 % — the whole winter, as an
# exact plateau — slipped through 2 times in 4.  30 % would catch that
# too but costs coverage on short windows (200 days: 1 heat pump in 4
# classified instead of 4 in 4); 90 autumn days already cost 5 in 6 → 1
# in 6 at 20 %.
HEAT_SOURCE_COLD_TRIM_SHARE = 0.20
# Reversible heat pump: at least this many days with at least this much
# heating-mode energy on days colder than the balance point, *and* as many
# with cooling-mode energy on days warmer than it.  Mode time alone is no
# evidence (a panel heater left in cooling mode still heats); energy in
# cooling mode on warm days is.
HEAT_SOURCE_REVERSIBLE_MIN_DAYS = 5
HEAT_SOURCE_REVERSIBLE_MIN_KWH = 0.5
# Hysteresis: a first classification needs one run passing every check
# above; replacing a class needs the other class in this many consecutive
# runs, and a run that cannot classify never clears one.
HEAT_SOURCE_SWITCH_RUNS = 2
# The background classification runs after midnight at most this often.
HEAT_SOURCE_RUN_INTERVAL_DAYS = 7

# retrain_from_history dry run: the most recent days of the retrain window
# whose hours are predicted on the current and on the retrained model.
# 30 days is ~720 hours, two ``calculate_total_power`` calls each.
RETRAIN_DRY_RUN_PREDICTION_DAYS = 30

# --- Internal feature flags (not exposed in config flow) ---
# #793: Use COP-weighted smearing for Track B instead of flat q/24.
# When True and COP params are available (from MPC or future manual config),
# Track B distributes daily energy across 24 hours using per-hour COP weights
# instead of flat daily average. Provides Track A/C resolution without thermal sensors.
ENABLE_TRACK_B_COP_SMEARING = False

# --- DNI/DHI ladder source mix (diagnose_solar.dni_dhi_source_mix) ---
# The per-install gate for ``experimental_4d_primary``.  4D is superior
# wherever a real DNI/DHI source exists and inferior on the
# ``kasten_synthetic`` branch (one scalar cannot become two independent
# signals; the Erbs split trades a ~1 % constant bias for a kT-dependent
# one) — so the only question a per-install gate must answer is whether
# this install resolves through a real source.
#
# Dominance bar for "real source": share of DAYLIGHT hours resolving via
# ``native`` or ``erbs_from_ghi``.  Set high because the failure mode is
# asymmetric — enabling 4D on a predominantly-Kasten install degrades the
# model, while leaving it off on a borderline install costs only the
# improvement.  An install genuinely fed by a weather provider with
# DNI/DHI sits near 1.0; anything mixed is a sign the provider drops the
# fields intermittently.
DNI_DHI_REAL_SOURCE_DOMINANCE_MIN = 0.80
# Minimum labelled daylight hours before a verdict is offered.  Two
# daylight days is far too thin to characterise a provider that drops
# fields under some conditions; ~1 week of daylight hours is the floor.
DNI_DHI_SOURCE_MIX_MIN_HOURS = 50

# --- DNI/DHI outage repair issue (#1070) ---
# Alert, not a routing decision.  Deliberately does NOT reuse the two
# constants above: ``supports_4d_primary`` is a 30-day / 80 % / 50-hour
# gate because routing an install is a slow, considered choice.  This is
# the opposite question — "did my provider stop publishing irradiance in
# the last day or two?" — and a 30-day window would take weeks to notice.
# Two different questions, two different windows.
#
# Counted in DAYLIGHT hours, not wall-clock hours.  Mandatory, not
# hygiene: ``derive_dni_dhi_source_label`` never emits ``"no_sun"``, so a
# night hour is labelled ``kasten_synthetic`` on any install with
# cloud-coverage data and a wall-clock window would fire every night on a
# perfectly healthy install.  Same trap ``_compute_dni_dhi_source_mix``
# guards with ``solar_factor > 0``; the same filter is reused.
#
# Seasonal consequence at ~60 °N, and it is the intended behaviour: 24
# daylight hours is ~1.3 days in June (~18 h daylight) and ~4 days in
# December (~6 h).  The window measures *evidence*, not elapsed time.  Do
# not "fix" this into wall-clock hours.
REPAIR_DNI_DHI_OUTAGE_WINDOW_HOURS = 24
# Outer bound on how far back the walk may reach, in calendar days.  NOT
# the window — the window is still counted in daylight hours above.  This
# only stops the walk: without it a log predating the ``dni_dhi_source``
# field (unlabelled entries consume no window budget) is walked end to end
# on every hour boundary, and near the winter solstice at high latitude
# the 24-hour window would reach back weeks, turning a "last day or two"
# alert into a stale one.  14 days covers the ~4-day December window at
# 60 °N with wide margin; above ~65 °N near the solstice (and in polar
# night) the window cannot fill in time and the verdict is
# ``insufficient_data`` — the honest answer, since a repair raised on
# fortnight-old evidence says nothing about the provider today.
REPAIR_DNI_DHI_OUTAGE_MAX_AGE_DAYS = 14
# Asymmetric by design, so a provider that drops the fields intermittently
# cannot create and delete the repair on alternating days.  Between the
# two shares the state is sticky: neither raised nor cleared, whatever it
# already was persists.
#
# The raise bar is a slack allowance, not a statistical claim.  A provider
# that stops publishing collapses to exactly 0.0 — the failure is sharp,
# not gradual — so 0.10 exists only to tolerate a single stray hour
# slipping through a genuine outage.  Neither number has been validated
# against a real outage on a real install; they are starting points.
REPAIR_DNI_DHI_OUTAGE_RAISE_BELOW = 0.10
REPAIR_DNI_DHI_OUTAGE_CLEAR_AT = 0.50
# No verdict at all until the window is fully populated.  Without this a
# freshly-configured 4D install raises the repair on its first day, before
# any evidence exists that anything is wrong.
REPAIR_DNI_DHI_OUTAGE_MIN_HOURS = 24
# Issue ID registered with HA's issue registry.  Stable across restarts —
# the registry persists, and re-registering the same ID is idempotent.
REPAIR_ISSUE_DNI_DHI_OUTAGE = "dni_dhi_outage_4d_active"

# Repair issue for an energy sensor that has gone away.  Consecutive logged
# hours without a report before it is raised.  An entity Home Assistant does
# not know at all does not come back by itself; an unavailable one often does
# (a panel that is offline every night), so it gets a full day.
REPAIR_SENSOR_MISSING_HOURS = 2
REPAIR_SENSOR_UNAVAILABLE_HOURS = 24
REPAIR_ISSUE_SENSOR_LOST = "energy_sensor_lost"

# Repair issue for a unit set to Off that keeps using electricity.  A day
# counts when its hours of at least HOUR_KWH add up to DAY_KWH: standby of
# 10-20 W is 0.24-0.48 kWh a day, so a daily limit alone would flag it.
# Raised after DAYS such days in a row.  Only days with at least MIN_HOURS
# logged hours, all of them in Off, are evidence either way.
REPAIR_OFF_UNIT_HOUR_KWH = 0.05
REPAIR_OFF_UNIT_DAY_KWH = 0.2
REPAIR_OFF_UNIT_DAYS = 3
REPAIR_OFF_UNIT_MIN_HOURS = 22
REPAIR_ISSUE_OFF_UNIT = "off_unit_in_use"

# Notice for a wrong-readings mark without an end, this long after it was made.
# A repair takes days; the unit is not learned for as long as the mark is open.
REPAIR_OPEN_MARK_DAYS = 14
REPAIR_ISSUE_OPEN_MARK = "invalid_mark_open"

# Hourly archive.  Writing is tried again at every full hour: a notice comes
# when a later attempt than the first failed too, not after two failures
# within the same minutes (an import followed by the hour's own attempt).
REPAIR_ARCHIVE_WRITE_SECONDS = 50 * 60
REPAIR_ISSUE_ARCHIVE_WRITE = "archive_write_failed"
REPAIR_ISSUE_ARCHIVE_UNREADABLE = "archive_unreadable"

# --- calibrate_balance_point (#1045) --------------------------------------
# Change-point fit of daily heating energy against degree-hours on the
# model's own temperature axis (inertia temperature reconstructed from
# ``daily_history`` hourly vectors):
# ``E = b + U·DH(cp − Δ·S/S_ref)`` per hour of the day, where ``S`` is the
# day's mean ``solar_factor``.  Sun lowers the day's effective balance
# point by ``Δ`` °C on a clear (``S_ref``) day, so ``cp`` is the balance
# point of a day without sun — what the regime boundary, the BP-2 shield
# and Track C's heating/cooling split read the balance point as.  Daily
# resolution integrates out thermal-mass lag and the within-day solar
# storage that made hourly fits unreliable; ``daily_history`` is never
# trimmed, so the fit is available all year.
#
# Sweep ceiling; intersected with the data-feasible range (the K-th
# smallest / largest daily mean temperature).  0.5 °C matches the
# resolution a user can meaningfully act on.
BP_CALIBRATION_SWEEP_MIN_C = 8.0
BP_CALIBRATION_SWEEP_MAX_C = 24.0
BP_CALIBRATION_SWEEP_STEP_C = 0.5
# Solar shift of the balance point on a clear day, swept 0 … max.  0 is
# the no-solar model, so the fit nests it.
BP_CALIBRATION_SOLAR_SHIFT_MAX_C = 12.0
BP_CALIBRATION_SOLAR_SHIFT_STEP_C = 0.5
# Share of the previous day's sun still acting today (heat stored in the
# building's mass), swept over these values.  0 is the same-day model, so
# the fit nests it.  Without this term a building that stores solar gain
# fits a balance point about 1 °C too low in simulation (30 % carry-over),
# the error the daily model exists to remove.
BP_CALIBRATION_SOLAR_CARRYOVER_GRID = (0.0, 0.25, 0.5)
# Coarse steps of the two-stage search: every change point is profiled
# over a coarse (shift, carry-over, COP-slope) grid, then refined at the
# fine steps around its coarse optimum.  A full fine grid in pure Python
# would take tens of seconds.
BP_CALIBRATION_SOLAR_SHIFT_COARSE_STEP_C = 2.0
# Heat-pump efficiency: electrical energy is heat demand / COP, and COP
# rises with outdoor temperature, so energy against degree-hours is
# convex and a straight arm crosses the floor too early — on an air-source
# install by several °C (simulation: COP 1.8 → 5.0 over −10 … 17 °C puts a
# linear fit at 8 °C for a true 17 °C).  The arm is fitted on
# ``(base − T) / (1 + κ·T)``: relative COP rising by κ per °C (1 at 0 °C).
# κ = 0 is the linear arm (direct electric heating), so the fit nests it.
BP_CALIBRATION_COP_SLOPE_MAX = 0.05
BP_CALIBRATION_COP_SLOPE_STEP = 0.005
BP_CALIBRATION_COP_SLOPE_COARSE_STEP = 0.02
# The upper end is a physical limit, not a search convenience: relative COP
# ``1 + κ·T`` at κ = 0.05 rises 3.5-fold from −10 to +15 °C, beyond an
# air-to-air heat pump's ~2–2.5 (κ ≈ 0.03–0.04).  A fit that reaches it is
# absorbing curvature from something other than COP (a thermostatic
# direct-electric load with a higher setpoint, defrost, infiltration) and
# is reported as ``nuisance_at_limit`` — do not raise the limit to let it
# through; on a real install that moved the suggestion from withheld to
# 21.5 °C at κ = 0.06.
#
# Floor on the relative COP ``1 + κ·T`` so very cold hours at a steep κ
# cannot divide by ~0.
BP_CALIBRATION_COP_FLOOR = 0.25
# A day with more hours than this at or above the high-wind threshold is
# skipped (wind loss steepens the arm).  Falls back to the daily mean
# wind when the hourly vector is missing.
BP_CALIBRATION_MAX_HIGH_WIND_HOURS = 6
# COP slopes reported in ``change_point_by_cop_slope``, and over which the
# change point must be stable: cp and κ trade off (a steeper COP curve
# moves the change point up), so a cp that holds only at one κ is not
# identified.  Stability is required over the slopes the data itself
# supports (profile SSE within the interval's threshold).
BP_CALIBRATION_COP_TABLE_STEP = 0.01
# More outliers than this share of days means the model does not describe
# the data (e.g. sun-driven cooling in spring): the fit is reported with
# status ``poor_fit`` instead of ``fitted``.
BP_CALIBRATION_MAX_OUTLIER_SHARE = 0.15
# The carry-over acts only through the solar shift: below this shift it
# moves each day's balance point by a fraction of a degree, is not
# identified, and resting on its limit is not evidence of anything.
BP_CALIBRATION_CARRYOVER_MIN_SHIFT_C = 2.0
# Heteroscedasticity.  Heating energy's noise grows with demand (cold days
# scatter ~10× more than the flat arm), and the information about the COP
# slope comes from exactly those days — an equal-variance χ² threshold then
# rejects the true slope about half the time.  One feasible-GLS step fits a
# variance model ``σ² = s0² + s1²·ŷ²`` to the first pass's residuals and
# refits with weights ``1/σ²``.  ``s0²`` is floored at this share of the
# mean squared residual so near-zero fitted days cannot take all weight,
# and weights are capped at this ratio (max / min).
BP_CALIBRATION_VARIANCE_FLOOR_SHARE = 0.05
BP_CALIBRATION_MAX_WEIGHT_RATIO = 100.0
# ``S_ref``: this quantile of the window's daily mean solar_factor stands
# for "a clear day", so the reported shift reads in °C.
BP_CALIBRATION_SOLAR_REFERENCE_QUANTILE = 0.95
# Days of daily_history the fit looks back over.  A full year always
# contains a heating season, whenever the service is run.
BP_CALIBRATION_LOOKBACK_DAYS = 365
# Only complete days count: every hour of the local day logged (23 on the
# spring-forward day; the fall-back day's 25 hours fill 24 slots).  After
# downtime the missed hours' meter delta lands in the next logged hour, so
# dividing by the logged hours would overstate a gappy day by ~4 % per
# missing hour, and dividing by 24 would understate it when the spike guard
# dropped the delta instead.
# Minimum usable days before the fit runs at all, and days required on
# EACH side of a candidate (daily mean below / above the day's balance
# point).  A change point with a handful of days on one side is fitted to
# those days' noise.
BP_CALIBRATION_MIN_DAYS = 60
BP_CALIBRATION_MIN_DAYS_PER_SIDE = 15
# One robust pass: days whose residual exceeds this many robust standard
# deviations (1.4826·MAD) are dropped and the fit repeated.  Catches days
# the daily record cannot label — a whole-home shutdown, a party, a
# metering glitch — without a rule per cause.
BP_CALIBRATION_OUTLIER_K = 4.0
# Stability: the change point fitted on even and on odd ISO weeks must
# agree.  Interleaved halves cover the same seasons with little shared
# data, which nested windows (a longer window contains the shorter) do
# not.
BP_CALIBRATION_STABILITY_TOLERANCE_C = 1.0
# A change smaller than this is never suggested, however narrow the
# interval: it is below the agreement the method itself requires, and a
# multi-day effect the daily model does not capture (thermal mass carrying
# yesterday into today) biases the fit by up to about this much in
# simulation (0.5–1 °C low with 25–40 % day-to-day carry-over).
BP_CALIBRATION_MIN_SUGGESTED_CHANGE_C = 1.0
# ``cp + b/U`` further than this from ``cp`` means the proportional-TDD
# assumption (consumption ∝ |BP − T|, used by extrapolation, Track B and
# Track C weighting) is materially wrong for this install whichever BP is
# chosen.  Reported, not acted on.
BP_CALIBRATION_PROPORTIONAL_GAP_WARN_C = 1.0

# A daily_history day whose per-unit breakdown accounts for less than this
# share of its metered energy has no trustworthy heating/cooling split —
# typically a day imported from CSV, whose hourly rows carry no per-unit
# breakdown, so the split would read as zero heating on a day with real
# consumption.
DAILY_UNIT_ATTRIBUTION_MIN_SHARE = 0.9

# --- calibrate_inertia: is there a second, slower thermal memory? ---
# Measurement only (inertia_memory.py).  Limits checked by simulating houses
# on the hourly weather of one real installation, with noise as large as its
# own.  Without a slow memory (also with night setback, a curved heat-pump
# response, drifting consumption or a poor outdoor sensor) one was reported
# in 2 % of 90-day and 1 % of 11-month logs.  A slow part of 30 % was found
# in about 4 of 10 and 8 of 10; one of 15 % in 1 of 10 and 3 of 10.
# 12-20 h are there for a heavy outer wall (insulated timber logs: about
# 15 h).  Adding them, checked on the real winter hours with their own
# residuals shuffled in whole weeks: false reports went from 0 to 1 %, and a
# 30 % part at 16 h was found in 55 % of the draws instead of 46 %, at its
# right share instead of 21 %.  One at 48 h is read as before.
INERTIA_MEMORY_FAST_TAUS = (1, 2, 3, 4, 6, 8, 12)
INERTIA_MEMORY_SLOW_TAUS = (12, 16, 20, 24, 36, 48, 72, 96)
INERTIA_MEMORY_REFERENCE_TAU = 3
INERTIA_MEMORY_BLOCK_DAYS = 28
INERTIA_MEMORY_FOLDS = 5
# Share of the last week's hours that must be logged.
INERTIA_MEMORY_MIN_COVERAGE = 0.9
INERTIA_MEMORY_MIN_HOURS = 400
INERTIA_MEMORY_MIN_WEEKS = 8
# Usable days a week needs to count as one of them.
INERTIA_MEMORY_MIN_WEEK_DAYS = 4
INERTIA_MEMORY_MIN_DAY_HOURS = 6
# A second memory is reported when it is this certain, holds at least this
# share of the temperature response, and predicts held-out weeks better.
INERTIA_MEMORY_MIN_T = 3.0
INERTIA_MEMORY_MIN_SHARE = 0.15
