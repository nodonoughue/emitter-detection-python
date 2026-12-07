# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.2.5] - 2026-12-07

### Fixed
- `utils.snr.compute_snr_per_sensor` now returns `ERP - path_loss - mds_dbw` (it added `mds_dbw`). `mds_dbw` is the
  received power at which the SNR is 0 dB (a negative dBW level such as -120), so the old sign made every SNR
  hundreds of dB too low (a 1 km, 1 GHz, 30 dBW link gave -182 dB instead of +58 dB). **Behavior change:** all
  SNR-based covariances (`aoa_cov_from_snr`, `tdoa_cov_from_snr`, `fdoa_cov_from_snr`, `compute_cov`) move
  accordingly; code that compensated by passing a positive `mds_dbw` must now pass the physical (negative) level.
- `tdoa.model.toa_error_cross_corr` now returns a variance in s^2, the cross-correlation bound
  `1 / (8 pi^2 B_rms^2 SNR B T)`. It returned `1 / (8 pi SNR B T B_rms)`, which has units of seconds (for
  B = 10 MHz, T = 1 us, 10 dB: sigma 3.9 ns instead of 11.7 us). **Behavior change:** TDOA covariances from SNR
  shrink by about three orders of magnitude in sigma, and the cross-correlation curves of
  `make_figures/chapter11.py` (figure 5) change accordingly; its label positions were placed for the old values.
- `tdoa.model.toa_error_peak_detection` docstring now states the result is in chips^2 (it said s^2); new optional
  `chip_s` argument converts it to s^2.
- `tdoa.model.tdoa_cov_from_snr` default RMS bandwidth is now `B / sqrt(3)` (spectrally flat, as in the textbook), was
  `B / sqrt(12)`; default TOA sigma drops by 2x.
- `prop.model.get_path_loss` with atmospheric absorption and no atmosphere supplied now works for any number of
  links. It built the atmosphere from the unique transmitter/receiver heights, so it returned a wrong shape for 1 or
  2 links at one altitude and raised `ValueError` for 3 or more; `compute_snr_per_sensor` uses it by default. The
  atmosphere is now evaluated per link at the mean of its transmitter and receiver heights.

## [1.2.4] - 2026-12-03

### Added
- `DirectionFinder(aperture_el_m=...)` and `triang.model.aoa_cov_from_snr(aperture_el_m=..., do_2d_aoa=...)`:
  SNR-based covariance for 2-D AOA (azimuth and elevation). With `do_2d_aoa=True` the covariance is
  2N x 2N in measurement order (N azimuth variances, then N elevation variances); the elevation block uses
  the same interferometer model with the elevation baseline (default: the azimuth baseline).

### Changed
- `compute_crlb_gaussian` handles unobservable dimensions and equality constraints by reduced
  parameterization (Stoica and Ng, 1998). Unobservable directions need not be axis-aligned; they receive
  variance `unobservable_dim_err` and a `RuntimeWarning` is issued. New `rcond` parameter. Fixes erroneous
  results when an unobservable dimension is later fixed by an equality constraint.
- Track initiation caps unobservable-direction variance at 1e6 when computing the initial CRLB.
- GitHub Actions workflows updated to avoid deprecation warnings. `pyproject.toml` bumped to 1.2.3
  (1.2.2 and 1.2.3 were not tagged).

### Fixed
- `DirectionFinder.compute_cov` returned an N x N covariance when `do_2d_aoa=True` (2N measurements), so
  SNR-based covariances could not be used with 2-D AOA. It now returns 2N x 2N. One-dimensional AOA results
  are unchanged.
- `compute_crlb` on a `HybridPassiveSurveillanceSystem` built only from SNR-capable subordinates ignored
  their SNR covariances and failed ("no raw covariance matrix is defined"). It now uses the hybrid's
  `compute_cov`. Hybrids with static covariances are unchanged.
- Divide-by-zero in the progress/time-remaining printout (`print_progress`) when no progress has elapsed.

## [1.2.1] - 2026-09-24

### Added
- README section "Optional SNR-based Covariance Matrix Support" documenting the SNR parameters and
  call-time overrides.
- `compute_cov`, `compute_snr`, and `compute_crlb` on passive surveillance systems accept call-time SNR
  parameter overrides (e.g., `erp_dbw=45.0`), merged with any parameters supplied at construction. Supplying
  overrides forces the SNR path; `erp_dbw`, `mds_dbw`, and `freq_hz` must be resolvable or a `ValueError` is raised.

### Changed
- GitHub Actions workflows updated for current action versions; `pyproject.toml` version set to 1.2.0.

## [1.2.0] - 2026-09-08

Tagged `v1.2`; `pyproject.toml` still read 1.1.0 at this tag.

### Added
- `ewgeo.utils.snr.compute_snr_per_sensor()`: per-sensor received SNR [dB] from a link budget (ERP, MDS,
  frequency, range). Free-space loss for 2-D positions; `'enu'` and `'ecef'` coordinate systems use
  `get_path_loss()` (free-space vs. two-ray, optional atmospheric absorption), with `enu_ref_lla` for accurate
  MSL altitudes.
- `tdoa_cov_from_snr`, `fdoa_cov_from_snr`, and `aoa_cov_from_snr` (in each package's `model.py`): convert per-sensor SNR to a diagonal
  measurement covariance in the appropriate units.
- Passive surveillance systems (TDOA, FDOA, AOA, hybrid) can be built with SNR parameters so that the
  covariance is recomputed at each source position (`compute_cov`, `compute_snr`).
- `tests/test_snr_errors.py`.

### Changed
- `compute_crlb_gaussian` accepts a callable covariance, evaluated at each candidate source position.
- `prop.model.get_path_loss()` is vectorized and accepts array receiver heights.

## [1.1.0] - 2026-06-04

### Added
- `MeasurementModel` accepts equality constraints, which speeds up `state_from_measurement` when something is
  known about the targets (e.g., all air-breathing or all on the surface).
- Iterative solvers accept sensor position, velocity, and bias overrides.
- Measurement annotations on Example 9.1.

### Changed
- Track IDs are integers rather than strings; the tracker maintains the next available ID.
- Cosmetic updates to the track plot helpers.

### Fixed
- Jacobian dimension bug in the iterative solvers.
- Runtime warning in coordinate conversion when `lat = 0` is supplied.

## [1.0.1] - 2026-04-28

### Added
- `__init__.py` at the package root.

### Changed
- GitHub Actions workflow updated for the Node.js 20 to 24 migration; `pyproject.toml` updated for release.

## [1.0.0] - 2026-04-28

Tagged `1.0.0`; `pyproject.toml` still read 0.1.0 at this tag.

### Added
- Non-linear state spaces and motion models: `CartesianStateSpace` (the base `StateSpace` is now abstract),
  `PolarKinematicStateSpace`, `ConstantTurnMotionModel`, `ConstantTurnRateAccelerationMotionModel`,
  `BallisticMotionModel`. Motion models expose `is_linear`; `predict()` uses a KF step for linear models and an
  EKF step otherwise. `ukf_predict` added.
- Track initiators work with non-linear state spaces, and take `max_target_velocity` and
  `max_target_acceleration` to bound initial uncertainty and state estimates.
- Optional velocity and acceleration limits on `Track`, enforced by the tracker on each update
  (`State.constrain_motion`); inequality-constraint support, including `ineq_constraints` on `MotionModel`.
- Kalman filter control parameter for a ballistic model with fixed acceleration.
- `CovarianceMatrix` properties for RMSE and trace; `StateSpace.is_equal`.
- `MeasurementModel.ekf_update` class method.
- Partial implementation of Practical Geolocation (2022) video 4.1 code (terrain data not yet handled), and a
  cartopy map-overlay version of Example 4.2.
- Chapter 8 examples for ballistic and constant-turn motion models; video outputs; isometric view for Example
  8.3; Examples 8.3 and 8.4 added to `make_figures`.
- New tests for CRLB behavior, triang LOBs, and constrained solvers.

### Changed
- EKF/KF `update`/`predict` accept and return `State` and `Measurement` objects instead of raw arrays.
- Tracks carry a `MotionModel` directly. Initiators accept a `MotionModel` instead of a `StateSpace`;
  associators no longer take a motion model; `MeasurementModel` no longer takes a `state_space`.
- Covariance matrices may be supplied as plain NumPy arrays; GD and LS solvers expose `cov` as a keyword argument.
- CRLB for unobservable dimensions improved, with new `precision` and `unobservable_dim_err` parameters.
- Example figures are always written to `<project_root>/figures`, regardless of working directory.
- Chapter 7-9 examples simplified and aligned with the MATLAB versions.

### Fixed
- Association gate: distance is now squared Mahalanobis, and the missed-detection hypothesis distance comes from
  `chi2inv` of the gate probability.
- Spurious errors when a covariance matrix is slightly non-symmetric after EKF updates.
- Constant-jerk derivation inconsistency in initiators and motion models; initial acceleration covariance.
- Solver constraint handling: all repeated equality/inequality constraints are now honored.
- GD and LS solvers with uncertainty parameters; triang bugs with trailing dimensions.
- `log10(0)` runtime warnings; several pytest warnings.

## [0.1.0] - 2026-03-12

### Added
- `ewgeo.tracker` — full multi-target tracking subsystem:
  - Kalman filter state representation (`State`, `StateSpace`, `Track`)
  - Motion models: Constant Velocity, Constant Acceleration, Constant Jerk
  - Associators: Nearest-Neighbor (NN), Global Nearest-Neighbor (GNN), Probabilistic Data
    Association (PDA)
  - Initiators: Single-Point, Two-Point (velocity estimate), Three-Point (accel estimate)
  - M-of-N promoter and missed-detection deleter
  - `Tracker` orchestration class with optional live plotting
  - Comprehensive pytest test suite (`tests/test_tracker_*.py`)
- `pyproject.toml`: `[project.optional-dependencies] dev` group and
  `[tool.pytest.ini_options]` section for zero-config `pytest` runs
- `CHANGELOG.md` (this file)

### Changed
- `PassiveSurveillanceSystem` subclasses (`TDOAPassiveSurveillanceSystem`,
  `FDOAPassiveSurveillanceSystem`, `HybridPassiveSurveillanceSystem`) moved to dedicated
  `system.py` files within each geolocation subpackage
- Docstrings added or corrected throughout: `tracker/`, `utils/covariance.py`,
  `utils/search_space.py`, `utils/unit_conversions.py`, `utils/utils.py`,
  `atm/reference.py`, `array_df/solvers.py`, `atm/model.py`
- `tracker/__init__.py`: replaced wildcard imports with explicit named imports
- `make_figures/atm_itu_validation.py`: moved from `src/ewgeo/atm/test.py` so it is
  no longer shipped as part of the installed package

### Fixed
- `ConstantJerkMotionModel.make_transition_matrix` and
  `make_process_covariance_matrix` docstrings incorrectly said "constant acceleration"
- `utils/geo.py:find_intersect` — `:param psi1` description referenced wrong variable
- `utils/utils.py:make_prior` — `:return fim_prior` incorrectly described return value
  as a callable; it is a constant ndarray
- README: `ewgeo.array` → `ewgeo.array_df`; "Appendix Carlo" → "Appendix C";
  added missing `ewgeo.tracker` entry

## [0.0.1] - initial release

- Port of MATLAB companion code for *Emitter Detection and Geolocation for Electronic
  Warfare* (Artech House, 2019) and *Practical Geolocation for Electronic Warfare using
  MATLAB* (Artech House, 2022)
- Modules: `aoa`, `array_df`, `atm`, `detector`, `fdoa`, `hybrid`, `noise`, `prop`,
  `tdoa`, `triang`, `utils`
