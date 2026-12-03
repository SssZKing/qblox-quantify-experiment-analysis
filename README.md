# qblox-quantify-experiment-analysis

Python modules for running two-qubit transmon experiments on a Qblox cluster with quantify and analysing the results. They cover schedules, calibration nodes, fitting helpers, randomized benchmarking, state and process tomography, and gate set tomography.

## Packages

One package, `qqea` (short for qblox-quantify-experiment-analysis), with four subpackages split by role:

```
src/qqea/
    schedules/                    building experiment schedules
        single_qubit.py           spectroscopy, Rabi, Ramsey, T1/T2, readout, DRAG, f-state, SNAIL/pump
        two_qubit.py              re-exports the two-qubit modules below, plus RBAnalysis
        settings.py               run-time knobs read at call time: iSWAP timing, DG645 trains, context phases, active reset
        gates.py                  iSWAP gate, Clifford index to operations
        phase.py                  iSWAP virtual-Z phase corrections, context phases, iSWAP times (incl. DG645 trains)
        rb.py                     randomized benchmarking and simultaneous RB
        iswap.py                  iSWAP characterisation: pulsed pump, pump-probe, phase tracking, RPE
        tomography.py             state and process tomography schedules
        tomo_design.py            tomography designs as explicit Rxy(theta, phi) rotation sets (tetrahedral, Pauli, readout flips)
        gst.py                    gate set tomography schedules from pyGSTi circuits, DG645 run grouping
        active_reset_blocks.py    block start / readout / run of tomography and GST (passive or active reset)
        active_reset.py           active reset engines: quantify ConditionalOperation, hand-written Q1ASM
        twpa.py                   TWPA pump marker for readout, per-qubit on/off switch, compile pass
        edges.py                  CompositeiSWAPEdge, the iSWAP edge for the quantum device
        elements.py               rxy12: per-qubit e-f pulse calibration on the element (add_rxy12, TransmonElementEF)
        clifford/                 Clifford group and RB sequences, adapted from PycQED (MIT)
    experiments/                  running experiments
        calibration_nodes.py      CalibrationNodes: resonator/qubit/gate calibration routines
        nodes/                    the node methods by topic: single_qubit, readout, iswap_stark, roadmap
        runners.py                DRAG and readout-optimization runs that drive the cluster directly
        saving.py                 save raw retrieve_acquisition() data as a quantify dataset
        datadir.py                set_datadir_from_env(): data directory from QBLOX_DATADIR
        hp83732b.py               qcodes driver for the HP 83732B signal generator (TWPA pump)
        dg645.py                  qcodes driver for the SRS DG645 delay generator; DG645-gated pump gate / train helpers
        simulated_data.py         simulated datasets for dry runs
        dry_run.py                run the nodes on a dummy cluster (qblox_dev only)
    fitting/                      analysis: fitting and plotting
        readout.py                g/e discrimination, readout freq/amp/duration optimization, weights
        single_qubit.py           Ramsey chevron, conditional Ramsey, Rabi amplification, T1/T2, DRAG
        two_qubit.py              iSWAP chevron, theta_p, RPE
        rb.py                     rb_simple_fit and RBAnalysis
        models.py                 extra lmfit models (beating decay, multi-Lorentzian, iSWAP exchange)
        iswap_exchange.py         iSWAP population exchange in T1, Tphi, t_iSWAP; iSWAP gate-error budget
        block_correlation.py      block-correlation Ramsey: SPAM-free PTM eigenvalue magnitudes of an idle block
        plotting.py, units.py, dataset_info.py, saving.py
        fits.py                   the old helpers namespace, re-exporting all of the above
    compat/                       old lab import paths on top of qqea
        rb_utils.py               drop-in pycqed_randomized_benchmarking.utils (knob and patch forwarding)
    tomography/                   analysis: tomography
        state.py                  two-qubit density matrices: linear inversion, MLE
        process.py                process tomography: linear inversion, CPTP MLE, SPAM correction, fidelities
        iswap.py                  5-parameter iSWAP model and angle extraction
        gst/                      gate set tomography
            dataset.py            Quantify GST datasets to pyGSTi
            model.py              iSWAP_RPE target model, germ sets per theta_p
            analysis.py           standard + context fit, design check, resolve_phi_zz (edge / model / auto target)
            composite.py          gauge-invariant k = 1 / 2 / 4 run composites, budget, population transfer
            context_split.py      first-vs-later extra error, first-pulse split by neighbouring qubit
        qpt/                      process tomography
            design.py             any rotation design (reads the `tomo_design` record), all outcomes; USC / w_opt / EBPT
                                  linear maps, Eq. 15 fit, eigenvalue F, analyze(U_target=..., dress=...) for any target
            mle.py                readout- and ZZ-aware MLE for designs
            fidelity.py           command line: python -m qqea.tomography.qpt.fidelity
            driver.py, analysis.py  legacy 36 x 36 P(00) runs (npz), readout-aware pooled + per-run MLE, summarize
        qst/                      state tomography after X90 + N iSWAPs (tomo_iswapN), MLE / fidelity helpers
        plotting.py               3D chi-matrix plots
        tomography.py             the old flat tomography_tools namespace
```

Imports from `qqea.schedules.two_qubit` keep working; it re-exports every two-qubit builder.

Schedule builders no longer end in `_TWPA` (`rabi_sched_TWPA` is now `rabi_sched`), and there are no aliases under the old names. Some names now match builders in `quantify_scheduler.schedules`, so prefer `from qqea.schedules import single_qubit as sq` over star imports.

Whether a qubit's readout triggers the TWPA pump is a per-qubit setting. Every qubit pumps unless told otherwise:

```python
from qqea.schedules.twpa import set_twpa_pump
set_twpa_pump(qubit2, False)
```

The builders that read out with a gate-level `Measure` (single-qubit, RB, iSWAP, tomography, GST, the hardware runners) add a plain `Measure` and get the TWPA marker from a compile pass, which has to be installed once per `QuantumDevice` instance (builders with a pulse-level readout, such as the spectroscopy ones, add their own marker):

```python
from qqea.schedules.twpa import install_twpa_measure
install_twpa_measure(quantum_device)
```

The iSWAP edge now ships in the package: `from qqea.schedules.edges import CompositeiSWAPEdge`.

### Run-time knobs

Every two-qubit builder reads its knobs from `qqea.schedules.settings` when it is called (`iSWAP_DELAY`, `ISWAP_LEAD`, `ISWAP_SETTLE`, `ISWAP_CONSECUTIVE_GAP`, `ISWAP_CONTEXT_PHASE`, `PUMP_OFF_DBM`, `ISWAP_DG645`, `ACTIVE_RESET`, `READOUT_TRIGGER_STAGGER`; the AC-Stark phases are not knobs, they are read only from the iSWAP edge; the comments in `settings.py` record what each one does and why). Set them on the module, never through `from ... import`:

```python
from qqea.schedules import settings
settings.ISWAP_LEAD = 16e-9
settings.ACTIVE_RESET = {"engine": "q1asm", "rounds": 4, "wait": 2e-6, "post": 5e-6, "settle": 0.2e-6,
                         "quantum_device": quantum_device, "cluster": cluster}
settings.reset()            # back to the defaults
```

`qqea.schedules.two_qubit.ISWAP_LEAD = x` does the same.

### Process tomography from a rotation design

`process_tomography_pre_build` / `process_tomography_schedule` take an optional `design`
(`qqea.schedules.tomo_design.TomoDesign`): per-qubit lists of `Rxy(theta, phi)` rotations for preparation and
measurement instead of the 6-rotation Clifford set. The gate under test, its iSWAP timing and the Rz corrections are
unchanged (every preparation layer has the same length, so every iSWAP gets the same correction), and the returned
dataset carries the design as the JSON attribute `tomo_design`, which `qqea.tomography.qpt.design` reads.

```python
from qqea.schedules.tomo_design import TomoDesign
design = TomoDesign.from_presets("tetra4", "pauli3", flip=(0, 1))     # 16 x 9 settings; cycle flip over runs
exps = range(design.n_settings)
cp = process_tomography_pre_build(qubits, 5760, exps, quantum_device, identity_reference=True, design=design)
data = process_tomography_schedule(qubits, 5760, exps, identity_reference=True, quantum_device=quantum_device,
                                   instrument_coordinator=ic, correction_phase=cp, design=design)
```

`TomoDesign.legacy()` reproduces the Clifford-index schedule exactly (tested).

### Old scripts: `qqea.compat.rb_utils`

`qqea.compat.rb_utils` is a drop-in replacement for the lab module `pycqed_randomized_benchmarking.utils`: it has every name the old module had, `_gu.ACTIVE_RESET = {...}` (any knob) sets `qqea.schedules.settings`, and a patch such as `_gu._gst_setup = f` or `_gu._run_block_schedule = f` reaches the builders as it did on the old module. `qqea.compat.install_pycqed_utils()` makes `import pycqed_randomized_benchmarking.utils` load it.

Old imports map to new ones as follows:

| Old import | New import |
| --- | --- |
| `TWPA_schedule` | `qqea.schedules.single_qubit` |
| `pycqed_randomized_benchmarking.utils` | `qqea.schedules.two_qubit` (or `qqea.compat.rb_utils`, drop-in) |
| `active_reset_q1asm` | `qqea.schedules.active_reset` |
| `twpa_marker` | `qqea.schedules.twpa` |
| `pycqed_randomized_benchmarking.clifford_group` | `qqea.schedules.clifford.clifford_group` |
| `calibration_nodes` | `qqea.experiments.calibration_nodes` |
| `HP83732B` | `qqea.experiments.hp83732b` |
| `DG645` | `qqea.experiments.dg645` (pump helpers: `amplitude`, `max_amplitude`, `trims` are arguments) |
| `simulated_data` | `qqea.experiments.simulated_data` |
| `helpers` | `qqea.fitting.fits` |
| `analyzer` | `qqea.fitting.models` |
| `tomography_tools` | `qqea.tomography` (or `qqea.tomography.tomography` for `import *` code) |

## Install

Recommended: create a separate env that copies the lab PC `qblox_env` exactly (Python 3.9.18, Windows) and installs this repo into it. `qblox_env` itself is not touched.

```
conda env create -f environment.yml
conda activate qblox_dev
```

Or, inside an existing env that already has the packages, install only these modules:

```
pip install -e . --no-deps
```

The dependency versions in `pyproject.toml` are pinned to the ones in `qblox_env` (quantify-scheduler 0.23.1, quantify-core 0.9.1, qblox-instruments 0.16.0, qcodes 0.46.0, pygsti 0.9.14.3, qutip 5.0.2, numpy 1.26.4).

## Versions

Semantic versioning: `qqea.__version__` is the single source (`pyproject.toml` reads it). Changes per release are in
[CHANGELOG.md](CHANGELOG.md); releases are tagged `vX.Y.Z` on `main`.

## License

MIT, see [LICENSE](LICENSE). `qqea/schedules/clifford/` is adapted from [PycQED](https://github.com/DiCarloLab-Delft/PycQED_py3) and keeps its own MIT notice in `src/qqea/schedules/clifford/LICENSE.txt`.

## Usage

```python
from qqea.schedules.single_qubit import rabi_sched
from qqea.schedules.two_qubit import randomized_benchmarking_schedule
from qqea.experiments.calibration_nodes import CalibrationNodes
from qqea.fitting.fits import t1_and_t2_fit
from qqea.tomography import calculate_density_matrix, mle_chi_from_p00
```

## Device data

This repository holds code only: no device parameters, measured values, dataset ids, local paths or dated lab notes.
Device values reach the code at run time (the quantum device, its elements and edges, and their snapshots), and the tests
that need a real device or the lab's old modules find them through environment variables:

| variable | used by | points to |
| --- | --- | --- |
| `QQEA_DEVICE_SNAPSHOT` | `tests/schedules` | a trimmed device snapshot (JSON) kept with the device |
| `QQEA_LIVE_PACKAGES` | the live-equivalence tests | the folder of the lab's previous modules |
| `QQEA_FORBIDDEN_WORDS` | `tests/test_package_hygiene.py` | `;`-separated device and user names that must not appear |

Without them those tests are skipped. `tests/test_package_hygiene.py` also fails on local user paths and calendar dates
in the sources.

## Tests

In `qblox_dev` (never `qblox_env`), after `pip install -e . --no-deps`:

```
pip install pytest
python -m pytest tests
```

They need qutip, scipy, xarray, pyGSTi and quantify. The old `Python-Packages` folder and the notebooks that put it on
`sys.path` are not affected.

`tests/schedules/test_equivalence_live.py` builds every two-qubit schedule with the lab's live `Python-Packages` code and with qqea, compiles both against the same offline device (a device snapshot kept with the device, not in this repository: set `QQEA_DEVICE_SNAPSHOT` to its path; no instruments; without it these tests are skipped) and requires identical timing tables, Q1ASM programs, iSWAP times and Rz corrections. The live code's folder is given by `QQEA_LIVE_PACKAGES`; without it the test is skipped. Without installing the package: `PYTHONPATH=src python -m pytest tests/schedules`.
