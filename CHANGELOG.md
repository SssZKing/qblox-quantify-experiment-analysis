# Changelog

Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.3.0] - 2026-12-11

Upgrading from 0.2: `qqea.compat` is removed (see Removed), and `settings.pump_latency()` now raises when an old
`latency` key disagrees with `iSWAP_DELAY` (see Changed).

### Added
- `qqea.fitting.xeb`: two-qubit cross-entropy benchmarking -- random circuits of physical pi/2 layers, vectorised ideal
  simulation, least-squares F(m) and its decay, speckle purity (incoherent part), and a fit of the applied gate
  U(theta_p, theta_1, theta_2, phi_ZZ) (iSWAP family with a conditional phase; idle, sqrt-iSWAP and iSWAP alike).
- `qqea.schedules.xeb`: XEB schedules with the tomography builders' timing (buffer before each layer, both qubits'
  pulses together, lead + slot, readout right after the last layer, APPEND), an optional external pump-gate marker per
  slot, and `circuit_string` for the GST acquisition path (bracketed layers: an unbracketed layer is run as two
  sequential layers).
- `CalibrationNodes.ro_freq_excitation_calibration`: the readout frequency from fidelity and readout-induced excitation
  in one sweep. The window is relative to the resonator frequency; per frequency a |g> readout, a second readout of the
  same shot and an |e> readout. It picks the best-fidelity frequency whose P(second = 1 | first = 0), and that of its
  neighbours, stays below a limit. Analysis, selection and plot (fidelity and SNR, excitation) in `qqea.fitting.readout`
  (`ro_freq_excitation_analysis`, `ro_freq_excitation_select`, `ro_freq_excitation_fit`); schedule and runner
  `readout_freq_excitation_schedule` / `readout_freq_excitation` in `qqea.experiments.runners` (the sweep is split to fit
  the APPEND bin memory); JSON-line scan log.
- `CalibrationNodes.readout_excitation_calibration` with `readout_excitation_sched` and `readout_excitation_select`: a
  readout-port tone against frequency with a no-tone reference; moves the readout frequency only when the current one
  excites the qubit, and rejects a scan whose reference is not read as |0> (`max_reference_p1`).
- `zz_static_fit` and `CalibrationNodes.zz_static_calibration`: static ZZ from a pump-off conditional Ramsey,
  quality-gated.
- `qqea.experiments.hp83732b.HP83732B`: full SCPI driver (ALC, vernier DAC, protection, status registers, `relevel`,
  `get_errors`, `health`); switching pulse mode re-levels; the `rf_output` alias and `on()` / `off()` are kept.
- Fitting: `rb_simple_fit(..., return_err=True)` bootstrap errors; `DRAG_fit` works from one quadrature
  (`r2_threshold`); `all_zero_or_one` guard in `t1_and_t2_fit` (repeats) and `ramsey_chevron_fit`.
- Calibration nodes: optional TWPA pump re-levelling before the resonator and readout calibrations (`relevel_pump`);
  `ro_freq_optimization` scan log (`log=True` or a path).

### Changed
- One pump latency for every pump path: `settings.iSWAP_DELAY` (marker edge to pump on chip) serves the marker-gated and
  the DG645 path alike, and `ISWAP_DG645` describes only the train (width, gap). An old `latency` key is accepted only if
  it equals `iSWAP_DELAY`; otherwise `settings.pump_latency()` raises `ValueError`.
- `qqea.tomography.state.mle_rho`: default `max_nfev` 3000 -> 20000, and a `RuntimeWarning` when the solver stops
  without converging (it returned the last iterate silently).
- The T1 / echo decay nodes refuse all-0/1 thresholded data; the coherence node's default delays extend to 247.5 us.

### Removed
- `qqea.compat` (the drop-in `pycqed_randomized_benchmarking.utils` layer). Import the builders from `qqea.schedules`
  and set the run-time knobs on `qqea.schedules.settings`; the README's table maps the old names.

## [0.2.0] - 2026-12-03

### Added
- `qqea.schedules.settings`: run-time knobs of the two-qubit builders (iSWAP timing, DG645 pump trains, context phases,
  active reset, readout stagger), read at call time; `settings.pump_latency()`.
- `qqea.compat.rb_utils`: drop-in replacement for the old `pycqed_randomized_benchmarking.utils` (knob assignments and
  patches reach the builders).
- `qqea.schedules.tomo_design.TomoDesign`: process tomography from explicit `Rxy(theta, phi)` rotation sets (tetrahedral,
  Pauli, readout flips); the design is written to the dataset as the `tomo_design` record (v1).
- `qqea.schedules.elements`: the e-f pulse calibration on the element (`rxy12`; `add_rxy12`, `TransmonElementEF`).
- Single-qubit builders `SNAIL_swap_dg645_sched`, `SNAIL_swap_dg645_timing_sched`, `active_reset_test_sched` and
  `run_schedule_direct`.
- `qqea.tomography.gst` (dataset, model, analysis, composite runs, context split), `qqea.tomography.qst`,
  `qqea.tomography.qpt` (legacy driver and analysis; `design`, `mle` and the `fidelity` command line for any rotation
  design, with any target unitary and a ZZ-dressed target).
- `qqea.fitting.block_correlation`: block-correlation Ramsey analysis of an idle block.
- `qqea.experiments.dg645`: QCoDeS driver for the SRS DG645 and the DG645-gated pump helpers (pump gate, width settable,
  pump train); output amplitude, its limit and per-output trims are arguments and the levels are always checked.
- Tests: compile equivalence with the lab's previous two-qubit and single-qubit modules (timing tables, Q1ASM,
  waveforms, acquisitions), design and preset-consistency tests, repository hygiene test.

### Changed
- The two-qubit schedule module is split into topic modules (`gates`, `phase`, `rb`, `iswap`, `tomography`, `gst`,
  `active_reset_blocks`, `twpa`, `edges`); `qqea.schedules.two_qubit` still re-exports them.
- Single-qubit builders with a gate-level readout add a plain `Measure` (and a 4 ns idle); the TWPA marker comes from
  the compile pass `qqea.schedules.twpa.install_twpa_measure`.
- One pump latency for marker placement and every RF time of the DG645 path.
- AC-Stark phases are read only from the iSWAP edge.
- An empty correction array for a schedule without iSWAP means no correction.
- `qqea.tomography.gst` is a subpackage (`gst.py` moved to `gst/dataset.py`).

### Removed
- Module constants holding device calibrations (AC-Stark phases, e-f pulse amplitude and duration).
- Device values, dataset ids, local paths and dated notes from code, comments and tests; the device snapshot fixture is
  read through `QQEA_DEVICE_SNAPSHOT`.

### Known issues (kept as in the previous lab modules)
- Two-qubit RB with two or fewer sequence lengths fails; `RBAnalysis` assumes one qubit.
- `pump_t1_and_t2_sched` case 2 raises `NameError`; `pump_heterodyne_spec_sched_nco` with more than one pump amplitude
  fails on duplicate labels.

## [0.1.0]

First reorganized package: `qqea.schedules`, `qqea.experiments`, `qqea.fitting`, `qqea.tomography`.
