"""qqea.schedules.settings: the run-time knobs every schedule builder reads at call time."""

from __future__ import annotations

import numpy as np
import pytest

from qqea.schedules import active_reset_blocks, settings, tomography, two_qubit

LIVE_DEFAULTS = {
    "iSWAP_DELAY": 120e-9,
    "ISWAP_LEAD": 40e-9,
    "ISWAP_SETTLE": 0.0,
    "ISWAP_CONSECUTIVE_GAP": 100e-9,
    "ISWAP_CONTEXT_PHASE": None,
    "PUMP_OFF_DBM": -60.0,
    "ISWAP_DG645": None,
    "ACTIVE_RESET": None,
    "READOUT_TRIGGER_STAGGER": 16e-9,
}
# AC_STARK_PHASE_Q0 / _Q1 are not knobs in qqea: the phases are read only from the iSWAP edge.


def test_knobs_have_the_live_defaults():
    assert set(settings.KNOBS) == set(LIVE_DEFAULTS)
    assert settings.current() == LIVE_DEFAULTS
    assert settings.defaults() == LIVE_DEFAULTS


def test_reset_restores_defaults_even_after_in_place_changes():
    settings.ACTIVE_RESET = {"rounds": 3}
    settings.ISWAP_LEAD = 16e-9
    settings.reset()
    assert settings.current() == LIVE_DEFAULTS


def test_two_qubit_forwards_knobs():
    two_qubit.ISWAP_SETTLE = 8e-9
    assert settings.ISWAP_SETTLE == 8e-9
    settings.iSWAP_DELAY = 100e-9
    assert two_qubit.iSWAP_DELAY == 100e-9


def test_active_reset_changes_what_the_builders_see(device):
    qubits = [device.q1, device.q2]
    cfg = tomography._tomo_setup(qubits, 5760)

    def labels():
        sched = tomography._tomo_build(cfg, 5760, "ThresholdedAcquisition", "append", 1, None)
        return [s["label"] for s in sched.schedulables.values()]

    assert not any(lbl.startswith("AR") for lbl in labels())
    settings.ACTIVE_RESET = {"rounds": 2, "wait": 2e-6}
    assert active_reset_blocks._ar_engine() == "quantify"
    lab = labels()
    assert "AR0 0 meas qubit1" in lab and "AR0 1 cond X qubit2" in lab
    settings.ACTIVE_RESET = None
    assert not any(lbl.startswith("AR") for lbl in labels())


def test_iswap_lead_moves_the_compiled_iswaps(device):
    from qqea.schedules.iswap import iswap_pulsed_pump_schedule
    from qqea.schedules.phase import compute_iswap_t1

    t_default = compute_iswap_t1(iswap_pulsed_pump_schedule([device.q1, device.q2], [2]), device.qd)
    settings.ISWAP_LEAD = 16e-9
    t_short = compute_iswap_t1(iswap_pulsed_pump_schedule([device.q1, device.q2], [2]), device.qd)
    # the X90 before the train is unchanged; each of the two iSWAPs starts 24 ns earlier than the one before
    assert np.allclose(np.array(t_default) - np.array(t_short), [24e-9, 48e-9], atol=1e-13)


def test_ac_stark_constants_are_not_knobs():
    assert not hasattr(settings, "AC_STARK_PHASE_Q0") and "AC_STARK_PHASE_Q0" not in settings.KNOBS
    from qqea.schedules import phase
    with pytest.raises(ValueError):
        phase._iswap_rz_corrections([1e-6], 0.0, None)
