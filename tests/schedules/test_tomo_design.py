"""Process tomography from explicit rotation designs (qqea.schedules.tomo_design + the design path of the QPT builders).

* the cardinal6 design builds exactly the legacy Clifford-index schedule (compiled timing table incl. operation hashes,
  Q1ASM, waveforms) and the same iSWAP Rz corrections;
* a tetrahedral x Pauli design with a readout-flip pattern compiles, gives every iSWAP the same time since its block's
  phase reset (so every block gets the same correction), plays Rxy(109.47 deg) with amplitude amp180 * theta / 180, and
  the runner attaches the ``tomo_design`` record (v1, the format of qqea.tomography.qpt.design);
* record round trip, setting order, validation.
"""

from __future__ import annotations

import json
import math
import types

import numpy as np
import pytest

from qqea.schedules import phase, tomography
from qqea.schedules.tomo_design import PRESETS, TETRA_THETA, TomoDesign
from tests.schedules.test_equivalence_live import FakeIC, assert_same_compiled, compile_

QPT_EXPERIMENTS = [0, 7, 43, 100, 215, 1000, 1295]


def _schedule(d, experiments, design, identity_reference=True, correction=None):
    q = [d.q1, d.q2]
    cfg = tomography._qpt_setup(q, 5760, experiments, identity_reference, design=design)
    return cfg, tomography._qpt_build(cfg, 5760, identity_reference, "ThresholdedAcquisition", "append", 1,
                                      iswap_phases=correction, pad_identity=True)


def test_record_round_trip_and_v1_keys():
    d = TomoDesign.from_presets("tetra4", "pauli3", flip=(0, 1))
    rec = json.loads(d.record(["qubit1", "qubit2"]))
    assert set(rec) == {"version", "kind", "qubits", "prep", "meas", "outcomes", "flip", "order", "reference", "preset"}
    assert rec["version"] == 1 and rec["order"] == "prep_major" and rec["reference"] == "interleaved"
    assert rec["flip"] == {"qubit1": 0, "qubit2": 1}
    assert rec["meas"]["qubit1"] == [list(r) for r in PRESETS["pauli3"]]
    assert rec["meas"]["qubit2"] == [list(r) for r in PRESETS["pauli3_flip"]]
    assert abs(rec["prep"]["qubit1"][1][0] - math.degrees(math.acos(-1 / 3))) < 1e-12
    assert TomoDesign.from_record(json.dumps(rec)) == d
    assert (d.n_prep_settings, d.n_meas_settings, d.n_settings) == (16, 9, 144)


def test_setting_order_matches_the_legacy_clifford_order():
    d = TomoDesign.legacy()
    card = PRESETS["cardinal6"]
    for k in range(36):
        assert d.prep_angles(k) == (card[k // 6], card[k % 6])          # first qubit slowest, as tomo_sequence
    assert d.split(43) == (1, 7)
    with pytest.raises(IndexError):
        d.prep_angles(36)


def test_cardinal_design_builds_the_legacy_schedule(device):
    _, legacy = _schedule(device, QPT_EXPERIMENTS, None)
    _, direct = _schedule(device, QPT_EXPERIMENTS, TomoDesign.legacy())
    assert_same_compiled(compile_(legacy, device.qd), compile_(direct, device.qd))
    q = [device.q1, device.q2]
    cp_legacy = tomography.process_tomography_pre_build(q, 5760, QPT_EXPERIMENTS, device.qd, identity_reference=True)
    cp_direct = tomography.process_tomography_pre_build(q, 5760, QPT_EXPERIMENTS, device.qd, identity_reference=True,
                                                        design=TomoDesign.legacy())
    assert np.array_equal(cp_legacy, cp_direct)


def test_every_cardinal_rotation_pair_matches_legacy(device):
    """All 36 preparation layers (and so all measurement layers) against the Clifford path, single blocks."""
    exps = [p * 36 for p in range(36)] + list(range(36))
    _, legacy = _schedule(device, exps, None, identity_reference=False)
    d = TomoDesign.legacy()
    d = TomoDesign(prep=d.prep, meas=d.meas, outcomes=d.outcomes, flip=d.flip, preset=d.preset, reference="none")
    _, direct = _schedule(device, exps, d, identity_reference=False)
    assert_same_compiled(compile_(legacy, device.qd), compile_(direct, device.qd))


def test_tetra_pauli_design_gives_every_iswap_the_same_time(device):
    design = TomoDesign.from_presets("tetra4", "pauli3", flip=(0, 1))
    exps = list(range(design.n_settings))
    cfg, sched = _schedule(device, exps, design)
    compiled = compile_(sched, device.qd)
    t = phase.compute_iswap_t1(sched, device.qd)
    assert len(t) == design.n_settings == cfg["n_iswap_total"]
    assert np.ptp(t) < 1e-12, (min(t), max(t))
    cp = tomography.process_tomography_pre_build([device.q1, device.q2], 5760, exps, device.qd,
                                                 identity_reference=True, design=design)
    assert cp.shape == (design.n_settings, 2) and np.ptp(cp, axis=0).max() < 1e-9
    # the same blocks with the legacy cardinal set start their iSWAP at the same time after the reset
    t_legacy = phase.compute_iswap_t1(_schedule(device, [0, 43], None)[1], device.qd)
    assert abs(t[0] - t_legacy[0]) < 1e-12
    # tetrahedral pulse: Rxy(109.47, phi) with amplitude amp180 * theta / 180
    amp180 = device.q1.rxy.amp180()

    def pulses(sched):
        from quantify_scheduler.schedules.schedule import ScheduleBase

        for op in sched.operations.values():
            if isinstance(op, ScheduleBase):
                yield from pulses(op)
            else:
                yield from op.data.get("pulse_info", [])

    g = [p["G_amp"] for p in pulses(compiled) if "G_amp" in p and p.get("port") == "qubit1:mw"]
    # quantify's Rxy stores theta rounded to 1e-8 deg (109.47122063), hence the 1e-9 tolerance
    assert any(abs(x - amp180 * TETRA_THETA / 180) < 1e-9 for x in g), sorted(set(round(x, 6) for x in g))


def test_runner_attaches_the_design_record(device):
    design = TomoDesign.from_presets("tetra4", "pauli3", flip=(1, 0))
    exps = list(range(design.n_settings))
    q = [device.q1, device.q2]
    cp = tomography.process_tomography_pre_build(q, 5760, exps, device.qd, identity_reference=True, design=design)
    ic = FakeIC()
    data = tomography.process_tomography_schedule(q, 5760, exps, identity_reference=True, instrument_coordinator=ic,
                                                  quantum_device=device.qd, correction_phase=cp, design=design)
    rec = json.loads(data.attrs["tomo_design"])
    assert rec["qubits"] == ["qubit1", "qubit2"] and rec["flip"] == {"qubit1": 1, "qubit2": 0}
    assert TomoDesign.from_record(rec) == design
    assert data[0].size == 2 * design.n_settings          # gate + interleaved reference per setting


def test_design_validation(device):
    q = [device.q1, device.q2]
    with pytest.raises(ValueError):
        tomography._qpt_setup(q, 5760, [0, 144], True, design=TomoDesign.from_presets("tetra4", "pauli3"))
    with pytest.raises(ValueError):
        tomography._qpt_setup(q, 5760, [0], False, design=TomoDesign.from_presets("tetra4", "pauli3"))
    with pytest.raises(ValueError):
        TomoDesign.from_presets("tetra4", "cardinal6", flip=(1, 0))
