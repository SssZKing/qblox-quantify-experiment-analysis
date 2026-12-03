"""qqea.schedules.settings and the drop-in module qqea.compat.rb_utils (old pycqed_randomized_benchmarking.utils)."""

from __future__ import annotations

import sys

import numpy as np
import pytest

from qqea.compat import rb_utils
from qqea.schedules import active_reset_blocks, gst, settings, tomography, two_qubit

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


def test_compat_forwards_get_and_set_of_knobs():
    ar = {"rounds": 2, "wait": 2e-6}
    rb_utils.ACTIVE_RESET = ar
    assert settings.ACTIVE_RESET is ar
    assert "ACTIVE_RESET" not in vars(rb_utils)          # never a stale copy in the module namespace
    settings.ISWAP_LEAD = 16e-9
    assert rb_utils.ISWAP_LEAD == 16e-9
    from qqea.compat.rb_utils import ISWAP_LEAD          # from-import reads the current value
    assert ISWAP_LEAD == 16e-9
    assert hasattr(rb_utils, "ISWAP_DG645") and "ISWAP_DG645" in dir(rb_utils)
    with pytest.raises(AttributeError):
        rb_utils.NOT_A_NAME  # noqa: B018
    assert getattr(rb_utils, "_gst_setup_orig", None) is None


def test_two_qubit_forwards_knobs_too():
    two_qubit.ISWAP_SETTLE = 8e-9
    assert settings.ISWAP_SETTLE == 8e-9
    settings.iSWAP_DELAY = 100e-9
    assert two_qubit.iSWAP_DELAY == 100e-9


def test_compat_active_reset_changes_what_the_builders_see(device):
    qubits = [device.q1, device.q2]
    cfg = tomography._tomo_setup(qubits, 5760)

    def labels():
        sched = tomography._tomo_build(cfg, 5760, "ThresholdedAcquisition", "append", 1, None)
        return [s["label"] for s in sched.schedulables.values()]

    assert not any(lbl.startswith("AR") for lbl in labels())
    rb_utils.ACTIVE_RESET = {"rounds": 2, "wait": 2e-6}
    assert active_reset_blocks._ar_engine() == "quantify"
    lab = labels()
    assert "AR0 0 meas qubit1" in lab and "AR0 1 cond X qubit2" in lab
    rb_utils.ACTIVE_RESET = None
    assert not any(lbl.startswith("AR") for lbl in labels())


def test_compat_iswap_lead_moves_the_compiled_iswaps(device):
    from qqea.schedules.iswap import iswap_pulsed_pump_schedule
    from qqea.schedules.phase import compute_iswap_t1

    t_default = compute_iswap_t1(iswap_pulsed_pump_schedule([device.q1, device.q2], [2]), device.qd)
    rb_utils.ISWAP_LEAD = 16e-9
    t_short = compute_iswap_t1(iswap_pulsed_pump_schedule([device.q1, device.q2], [2]), device.qd)
    # the X90 before the train is unchanged; each of the two iSWAPs starts 24 ns earlier than the one before
    assert np.allclose(np.array(t_default) - np.array(t_short), [24e-9, 48e-9], atol=1e-13)


def test_compat_patch_of_a_helper_reaches_the_builders(device):
    calls = []
    orig = rb_utils._gst_setup

    def patched(*args, **kwargs):
        cfg = orig(*args, **kwargs)
        calls.append(cfg)
        cfg["idle_duration"] = 52e-9
        return cfg

    if not hasattr(rb_utils, "_gst_setup_orig"):
        rb_utils._gst_setup_orig = orig
    rb_utils._gst_setup = patched
    try:
        assert gst._gst_setup is patched and rb_utils._gst_setup is patched
        with pytest.raises(RuntimeError, match="instrument_coordinator"):
            rb_utils.GST_schedule([device.q1, device.q2], [], quantum_device=device.qd)
        out = rb_utils.GST_pre_build([device.q1, device.q2], [], device.qd)
        assert out.shape == (0, 2) and len(calls) == 1
    finally:
        rb_utils._gst_setup = rb_utils._gst_setup_orig
        del rb_utils._gst_setup_orig
    assert gst._gst_setup is orig and rb_utils._gst_setup is orig


def test_compat_patch_of_run_block_schedule_reaches_tomography(device):
    seen = []
    orig = rb_utils._run_block_schedule
    rb_utils._run_block_schedule = lambda sched, cfg, n, ic, qd, timeout: seen.append((n, timeout)) or "ran"
    try:
        assert tomography._run_block_schedule is not orig and gst._run_block_schedule is not orig
        out = rb_utils.tomography_schedule([device.q1, device.q2], 0, instrument_coordinator=object(),
                                           quantum_device=device.qd)
    finally:
        rb_utils._run_block_schedule = orig
    assert out == "ran" and seen == [(9, 60)]
    assert tomography._run_block_schedule is orig and gst._run_block_schedule is orig
    assert active_reset_blocks._run_block_schedule is orig


def test_compat_exposes_the_old_names():
    names = [
        # builders and helpers
        "randomized_benchmarking_schedule", "simultaneous_randomized_benchmarking_schedule", "iswap_pulsed_pump_schedule",
        "iswap_tail_1q_schedule", "pump_probe_ramsey_schedule", "pump_probe_swap_schedule", "iswap_virtual_z_schedule",
        "_detuning_residual", "_iswap_pump_amp", "_ac_stark_phases", "_iswap_pulse_duration", "iswap_context_phases",
        "_iswap_rz_corrections", "compute_iswap_t1", "iswap_RPE_f", "iswap_RPE_theta_sum", "iswap_RPE_d",
        "iswap_delay_schedule", "iSWAP", "index_to_operation", "RBAnalysis", "_tomo_setup", "_tomo_build",
        "tomography_pre_build", "tomography_schedule", "_qpt_setup", "_qpt_build", "process_tomography_pre_build",
        "process_tomography_schedule", "pygsti_circuit_to_gate_decomposition", "pygsti_circuit_to_operation",
        "_is_iswap_entry", "_iswap_run_starts", "gst_iswap_runs", "_gst_setup", "_gst_build", "GST_pre_build",
        "GST_schedule", "_AR_TEMPLATE_CACHE", "_ar_engine", "_ar_templates", "_block_reset", "_block_measure",
        "_block_schedule_end", "_run_block_schedule",
        # constants and imported names the old module had
        "TWPA_DELAY", "TWPA_RINGUP", "TWPA_TAIL", "add_active_reset", "RESET_ACQ_CHANNEL_OFFSET",
        "TwoQubitClifford", "SingleQubitClifford", "common_cliffords", "randomized_benchmarking_sequence", "np", "plt",
        "Schedule", "Measure", "Reset", "Rz", "MarkerPulse", "ResetClockPhase", "MIN_TIME_BETWEEN_OPERATIONS", "pygsti",
        *settings.KNOBS,
    ]
    missing = [n for n in names if not hasattr(rb_utils, n)]
    assert not missing
    assert rb_utils._AR_TEMPLATE_CACHE is active_reset_blocks._AR_TEMPLATE_CACHE
    assert set(settings.KNOBS) <= set(rb_utils.__all__)


def test_star_import_gets_the_knobs():
    ns = {}
    exec("from qqea.compat.rb_utils import *", ns)  # noqa: S102
    assert ns["ISWAP_LEAD"] == settings.ISWAP_LEAD and ns["iSWAP"] is rb_utils.iSWAP


def test_install_pycqed_utils_serves_the_compat_module():
    from qqea.compat import install_pycqed_utils

    keys = [k for k in sys.modules if k == "pycqed_randomized_benchmarking" or k.startswith("pycqed_randomized_benchmarking.")]
    saved = {k: sys.modules[k] for k in keys}
    try:
        for k in keys:
            del sys.modules[k]
        install_pycqed_utils()
        import pycqed_randomized_benchmarking.utils as _gu

        assert _gu is rb_utils
        _gu.ACTIVE_RESET = {"rounds": 1, "wait": 1e-6}
        assert settings.ACTIVE_RESET == {"rounds": 1, "wait": 1e-6}
        from pycqed_randomized_benchmarking.utils import gst_iswap_runs

        assert gst_iswap_runs is gst.gst_iswap_runs
    finally:
        for k in [k for k in sys.modules if k == "pycqed_randomized_benchmarking" or k.startswith("pycqed_randomized_benchmarking.")]:
            del sys.modules[k]
        sys.modules.update(saved)


def test_ac_stark_constants_are_gone_and_setting_them_fails():
    assert not hasattr(settings, "AC_STARK_PHASE_Q0") and "AC_STARK_PHASE_Q0" not in settings.KNOBS
    with pytest.raises(AttributeError):
        rb_utils.AC_STARK_PHASE_Q0 = 12.0
    from qqea.schedules import phase
    with pytest.raises(ValueError):
        phase._iswap_rz_corrections([1e-6], 0.0, None)
