# Changelog

Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow [Semantic Versioning](https://semver.org/).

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
