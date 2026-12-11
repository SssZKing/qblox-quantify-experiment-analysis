"""The lab's live ``pycqed_randomized_benchmarking/utils.py`` against qqea: identical schedules.

Every case builds the same schedule twice -- with the LIVE lab modules (``utils.py``, ``TWPA_schedule.py``,
``active_reset_q1asm.py``, ``twpa_marker.py`` from the Python-Packages folder, imported by path into this process with
bytecode writing off; nothing there is modified) and with qqea (the ``qqea.schedules`` functions, gathered under the
old module's names by the ``qq`` fixture) -- compiles both to Q1ASM against the same offline quantum device
(the device fixture of ``conftest.py``, kept outside the repository) and requires:

* identical timing tables (operation, abs_time, duration, port, clock, acquisition flag of every row),
* identical Q1ASM programs, waveforms and acquisition tables of every sequencer,
* identical iSWAP times (``compute_iswap_t1``), Rz-correction arrays, printed warnings and raised errors,
* for the run functions (``tomography_schedule``, ``process_tomography_schedule``, ``GST_schedule``): identical
  instrument-coordinator call sequences, identical compiled programs as uploaded, identical returned datasets and, for the
  q1asm active-reset engine, identical trigger-network settings on the (fake) cluster.

The run-time knobs are set to the same value on the live module and in ``qqea.schedules.settings`` for each case.
The folder of the live code is given by ``QQEA_LIVE_PACKAGES`` (no default: local paths are not named in this package);
without it the tests are skipped.
"""

from __future__ import annotations

import contextlib
import importlib
import io
import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest

LIVE_ROOT = Path(os.environ["QQEA_LIVE_PACKAGES"]) if os.environ.get("QQEA_LIVE_PACKAGES") else None
pytestmark = pytest.mark.skipif(
    LIVE_ROOT is None or not (LIVE_ROOT / "pycqed_randomized_benchmarking" / "utils.py").exists(),
    reason=f"live lab code not available ({LIVE_ROOT}); set QQEA_LIVE_PACKAGES",
)

QUBITS2 = "q12"   # marker for "both qubits" in the case table

GST_CIRCUITS = [
    "Gxpi2:0Giswap:0:1Giswap:0:1Gypi2:1@(0,1)",
    "[Gxpi2:0Gypi2:1]Giswap:0:1Gi:0Giswap:0:1@(0,1)",
    "{}@(0,1)",
    "Giswap:0:1Giswap:0:1Giswap:0:1[Gxmpi2:0Gympi2:1]@(0,1)",
    "[Gi:0Gi:1]Gxpi2:1Giswap:0:1[Gi:0Gi:1]Giswap:0:1@(0,1)",
]
QPT_EXPERIMENTS = [0, 7, 43, 100, 215, 1000, 1295]
DG645 = {"latency": 100e-9, "width": 200e-9, "gap": 40e-9}   # test values; the width must match the edge only for iSWAPs


def dg645(d):
    """DG645 train settings for the test device: one pulse per iSWAP, as long as the edge's iSWAP pulse."""
    return {**DG645, "width": float(d.edge.iswap.pulse_duration())}
CONTEXT = {"max_gap": 150e-9, "train": [(17.0, 15.0), (25.0, 21.0)]}


# ---------------------------------------------------------------------------------------------------------------------
# live modules, fakes, comparison helpers
# ---------------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def live():
    """The live lab modules, imported from LIVE_ROOT without writing bytecode; sys.path is restored afterwards."""
    old_path, old_dwb = list(sys.path), sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(LIVE_ROOT))
    try:
        mods = types.SimpleNamespace(
            utils=importlib.import_module("pycqed_randomized_benchmarking.utils"),
            TS=importlib.import_module("TWPA_schedule"),
            arq=importlib.import_module("active_reset_q1asm"),
            twpa_marker=importlib.import_module("twpa_marker"),
        )
    finally:
        sys.path[:] = old_path
        sys.dont_write_bytecode = old_dwb
    for m in vars(mods).values():
        assert Path(m.__file__).resolve().is_relative_to(LIVE_ROOT.resolve()), m.__file__
    return mods


@pytest.fixture(scope="module")
def qq():
    """The qqea schedule functions under the names of the lab's utils.py (the modules it was split into). Knobs are set in
    qqea.schedules.settings by the harness (``knobs``), so they are not part of this namespace."""
    from qqea.schedules import settings

    class _NS(types.SimpleNamespace):
        # knob names read / write qqea.schedules.settings (cases assign e.g. m.iSWAP_DELAY on both sides)
        def __getattribute__(self, name):
            if name in settings.KNOBS:
                return getattr(settings, name)
            return object.__getattribute__(self, name)

        def __setattr__(self, name, value):
            if name in settings.KNOBS:
                setattr(settings, name, value)
            else:
                object.__setattr__(self, name, value)

    ns = _NS()
    for m in ("gates", "phase", "rb", "iswap", "tomography", "gst", "active_reset_blocks"):
        for k, v in vars(importlib.import_module("qqea.schedules." + m)).items():
            if not (k.startswith("__") and k.endswith("__")) and k not in settings.KNOBS:
                setattr(ns, k, v)
    return ns


class FakeIC:
    """Instrument coordinator stand-in: records the calls and the compiled schedule, returns fake acquisitions."""

    def __init__(self):
        self.calls, self.compiled = [], None

    def stop(self):
        self.calls.append("stop")

    def prepare(self, compiled):
        self.calls.append("prepare")
        self.compiled = compiled

    def start(self):
        self.calls.append("start")

    def wait_done(self, timeout_sec):
        self.calls.append(("wait_done", timeout_sec))

    def retrieve_acquisition(self):
        import xarray as xr

        self.calls.append("retrieve_acquisition")
        table = self.compiled.timing_table.data
        acq = table[table["is_acquisition"]]
        data = {}
        for ch, port in enumerate(("qubit1:res", "qubit2:res")):
            n = int((acq["port"] == port).sum())
            data[ch] = xr.DataArray(np.arange(n) + 1000 * ch, dims=[f"acq_index_{ch}"])
        return xr.Dataset(data, attrs={"source": "FakeIC"})


class FakeSequencer:
    def __init__(self, log, name):
        self._log, self._name, self._values = log, name, {}
        self.parameters = {"thresholded_acq_trigger_en": None}

    def __getattr__(self, attr):
        if attr.startswith("_"):
            raise AttributeError(attr)

        def call(*args):
            self._log.append((self._name, attr, args))
            if args:
                self._values[attr] = args[0]
                return None
            return self._values.get(attr, False)

        return call

    def get_sequencer_status(self):
        return types.SimpleNamespace(state="IDLE")


class FakeCluster:
    """Cluster stand-in for active_reset_q1asm.run_with_feedback: modules 2, 4, 7 with six logging sequencers each."""

    def __init__(self):
        self.log = []
        self.modules = []
        for slot in (2, 4, 7):
            mod = types.SimpleNamespace(short_name=f"module{slot}", present=lambda: True)
            mod.sequencers = [FakeSequencer(self.log, f"module{slot}.seq{i}") for i in range(6)]
            self.modules.append(mod)


def compile_(sched, qd):
    from quantify_scheduler.backends import SerialCompiler

    return SerialCompiler(name="equivalence").compile(schedule=sched, config=qd.generate_compilation_config())


def timing_rows(compiled):
    # operation_hash is computed from the full operation data, so it also catches parameter differences the rounded
    # repr in the "operation" column hides (e.g. an Rz angle 1e-9 deg off)
    df = compiled.timing_table.data
    return sorted(
        (round(float(r.abs_time), 15), str(r.operation), round(float(r.duration), 15), str(r.port), str(r.clock),
         bool(r.is_acquisition), int(r.operation_hash))
        for r in df.itertuples()
    )


def sequencer_programs(compiled):
    out = {}
    for cluster, cdata in compiled.compiled_instructions.items():
        if not isinstance(cdata, dict):
            continue
        for module, mdata in cdata.items():
            if not isinstance(mdata, dict) or "sequencers" not in mdata:
                continue
            for seq_name, seq in mdata["sequencers"].items():
                s = seq.sequence
                out[(cluster, module, seq_name)] = (
                    s["program"],
                    sorted((k, v["index"], list(v["data"])) for k, v in s["waveforms"].items()),
                    sorted((k, v["index"], v["num_bins"]) for k, v in s.get("acquisitions", {}).items()),
                )
    return out


def assert_same_compiled(a, b):
    ta, tb = timing_rows(a), timing_rows(b)
    assert len(ta) == len(tb), (len(ta), len(tb))
    bad = [(x, y) for x, y in zip(ta, tb) if x != y]
    assert not bad, bad[:3]
    pa, pb = sequencer_programs(a), sequencer_programs(b)
    assert pa.keys() == pb.keys()
    for key in pa:
        assert pa[key] == pb[key], key


def assert_same(name, a, b, qd):
    """Compare two artifacts of the same kind."""
    from quantify_scheduler import Schedule

    if isinstance(a, Schedule):
        assert isinstance(b, Schedule), name
        assert (a.name, a.repetitions) == (b.name, b.repetitions), name
        assert_same_compiled(compile_(a, qd), compile_(b, qd))
    elif isinstance(a, np.ndarray):
        assert isinstance(b, np.ndarray) and a.shape == b.shape and np.array_equal(a, b), (name, a, b)
    elif isinstance(a, FakeIC):
        assert a.calls == b.calls, (name, a.calls, b.calls)
        if a.compiled is not None:
            assert_same_compiled(a.compiled, b.compiled)
    elif isinstance(a, FakeCluster):
        assert a.log == b.log, name
    elif hasattr(a, "identical"):   # xarray
        assert a.identical(b), (name, a, b)
    else:
        assert a == b, (name, a, b)


@contextlib.contextmanager
def knobs(live_utils, values):
    from qqea.schedules import settings

    saved = {k: getattr(live_utils, k) for k in values}
    try:
        for k, v in values.items():
            setattr(live_utils, k, v)
            setattr(settings, k, v)
        yield
    finally:
        for k, v in saved.items():
            setattr(live_utils, k, v)
        settings.reset()


def run_side(live_utils, module, case, d):
    env = types.SimpleNamespace(ic=FakeIC(), cluster=FakeCluster())
    values = case.get("knobs", {})
    values = values(d, env) if callable(values) else values
    out, err, buf = None, None, io.StringIO()
    with knobs(live_utils, values):
        try:
            with contextlib.redirect_stdout(buf):
                out = case["build"](module, d, env)
        except Exception as e:  # noqa: BLE001 - errors are compared
            err = e
    return out, err, buf.getvalue(), env


def check_case(live, qq, device, case):
    out_l, err_l, txt_l, env_l = run_side(live.utils, live.utils, case, device)
    out_q, err_q, txt_q, env_q = run_side(live.utils, qq, case, device)
    if err_l is not None or err_q is not None:
        assert type(err_l) is type(err_q) and str(err_l) == str(err_q), (err_l, err_q)
        assert case.get("raises"), f"unexpected error {err_l!r}"
    else:
        assert not case.get("raises"), "expected an error"
    assert txt_l == txt_q
    if out_l is not None:
        assert set(out_l) == set(out_q)
        for key in out_l:
            assert_same(key, out_l[key], out_q[key], device.qd)
    assert_same("ic", env_l.ic, env_q.ic, device.qd)
    assert_same("cluster", env_l.cluster, env_q.cluster, device.qd)
    return out_l


def qubits(d, which=QUBITS2):
    return [d.q1, d.q2] if which == QUBITS2 else d.q1


def gst_circuits(names=GST_CIRCUITS):
    import pygsti

    return [pygsti.circuits.Circuit(s) for s in names]


# ---------------------------------------------------------------------------------------------------------------------
# case builders
# ---------------------------------------------------------------------------------------------------------------------
def _with_t1(m, d, sched):
    return {"sched": sched, "t1": np.array(m.compute_iswap_t1(sched, d.qd))}


def _t1_with_delay(m, d, delay):
    sched = m.iswap_pulsed_pump_schedule([d.q1, d.q2], [1, 1])
    m.iSWAP_DELAY = delay
    return m.compute_iswap_t1(sched, d.qd)


def qst_case(op=5760, n=2, **kw):
    def build(m, d, env):
        q = qubits(d, QUBITS2 if n == 2 else "q1")
        cp = m.tomography_pre_build(q, op, d.qd, **kw)
        data = m.tomography_schedule(q, op, instrument_coordinator=env.ic, quantum_device=d.qd,
                                     correction_phase=cp if len(cp) else None, **kw)
        return {"cp": cp, "data": data}
    return build


def qpt_case(op=5760, n=2, identity_reference=True, correct=True, experiments=QPT_EXPERIMENTS, pass_empty=False,
             **kw):
    def build(m, d, env):
        q = qubits(d, QUBITS2 if n == 2 else "q1")
        cp = m.process_tomography_pre_build(q, op, experiments, d.qd, identity_reference=identity_reference, **kw)
        data = m.process_tomography_schedule(q, op, experiments, identity_reference=identity_reference,
                                             instrument_coordinator=env.ic, quantum_device=d.qd,
                                             correction_phase=cp if correct and (len(cp) or pass_empty) else None,
                                             **kw)
        return {"cp": cp, "data": data}
    return build


def gst_case(circuits=None, correct=True):
    def build(m, d, env):
        cs = gst_circuits(circuits or GST_CIRCUITS)
        cp = m.GST_pre_build([d.q1, d.q2], cs, d.qd)
        data = m.GST_schedule([d.q1, d.q2], cs, instrument_coordinator=env.ic, quantum_device=d.qd,
                              correction_phase=cp if correct else None)
        runs = [m.gst_iswap_runs(c) for c in cs]
        decomp = [m.pygsti_circuit_to_gate_decomposition(c) for c in cs]
        return {"cp": cp, "data": data, "runs": runs, "decomp": decomp}
    return build


def ar_quantify(d, env):
    return {"ACTIVE_RESET": {"rounds": 2, "wait": {"qubit1": 3e-6, "qubit2": 2e-6}, "settle": 1e-6, "lead": 5e-6,
                             "post": 5e-6}}


def ar_q1asm(d, env, **extra):
    ar = {"engine": "q1asm", "rounds": 2, "wait": 2e-6, "settle": 0.2e-6, "post": 5e-6, "quantum_device": d.qd,
          "cluster": env.cluster}
    ar.update(extra)
    return {"ACTIVE_RESET": ar}


def ar_q1asm_retuned(d, env):
    return ar_q1asm(d, env, reset_ro_freq={"qubit2": d.q2.clock_freqs.readout() - 0.16e6}, rounds=4)


CASES = {
    # ---------------------------------------------------------------- randomized benchmarking
    "rb_2q": {"build": lambda m, d, env: {"sched": m.randomized_benchmarking_schedule(
        [d.q1, d.q2], lengths=[1, 3, 6, 0, 0], seeds=[11, 12, 13, 0, 0])}},
    "rb_1q": {"build": lambda m, d, env: {"sched": m.randomized_benchmarking_schedule(
        d.q1, lengths=[1, 5, 20, 0, 0], seeds=[1, 2, 3, 0, 0], repetitions=3)}},
    "rb_simultaneous": {"build": lambda m, d, env: {"sched": m.simultaneous_randomized_benchmarking_schedule(
        [d.q1, d.q2], lengths=[2, 8, 0, 0], seeds=[0, 7, 0, 0])}},
    "rb_wrong_qubits": {"raises": True, "build": lambda m, d, env: m.simultaneous_randomized_benchmarking_schedule(
        d.q1, [1, 0, 0], [1, 0, 0])},
    # ---------------------------------------------------------------- iSWAP characterisation
    "pulsed_pump": {"build": lambda m, d, env: _with_t1(m, d, m.iswap_pulsed_pump_schedule([d.q1, d.q2], [0, 1, 4]))},
    "pulsed_pump_spaced_lead16": {"knobs": {"ISWAP_LEAD": 16e-9, "ISWAP_SETTLE": 20e-9}, "build": lambda m, d, env:
                                  _with_t1(m, d, m.iswap_pulsed_pump_schedule([d.q1, d.q2], [1, 3], iswap_spacing=40e-9))},
    "tail_1q_pump": {"build": lambda m, d, env: {"sched": m.iswap_tail_1q_schedule([d.q1, d.q2], [1, 3], gap=8e-9)}},
    "tail_1q_reference": {"build": lambda m, d, env: {"sched": m.iswap_tail_1q_schedule(
        [d.q1, d.q2], [1, 3], pump=False, reference_duration=40e-9 + 200e-9)}},
    "tail_1q_missing_reference": {"raises": True, "build": lambda m, d, env: m.iswap_tail_1q_schedule(
        [d.q1, d.q2], [1], pump=False)},
    "pump_probe_ramsey": {"build": lambda m, d, env: {"sched": m.pump_probe_ramsey_schedule(
        [d.q1, d.q2], [0, 40e-9, 1e-6], probe=1, window=200e-9, final_axis="y")}},
    "pump_probe_ramsey_off_lead16": {"knobs": {"ISWAP_LEAD": 16e-9}, "build": lambda m, d, env: {
        "sched": m.pump_probe_ramsey_schedule([d.q1, d.q2], [0, 120e-9], pump=False)}},
    "pump_probe_ramsey_off_grid": {"raises": True, "build": lambda m, d, env: m.pump_probe_ramsey_schedule(
        [d.q1, d.q2], [3e-9])},
    "pump_probe_swap": {"build": lambda m, d, env: _with_t1(m, d, m.pump_probe_swap_schedule(
        [d.q1, d.q2], [0, 200e-9, 400e-9], pre_duration=1e-6, gap=100e-9))},
    "pump_probe_swap_no_pre": {"build": lambda m, d, env: {"sched": m.pump_probe_swap_schedule(
        [d.q1, d.q2], [200e-9], pre=False, excite=0)}},
    "pump_probe_swap_excite_first": {"build": lambda m, d, env: _with_t1(m, d, m.pump_probe_swap_schedule(
        [d.q1, d.q2], [200e-9], pre_duration=200e-9, gap=0.0, excite_before_pre=True))},
    "virtual_z": {"build": lambda m, d, env: {"sched": m.iswap_virtual_z_schedule(
        [d.q1, d.q2], [0, 2, 3], angle=30.0, gate_idx=16)}},
    "delay": {"build": lambda m, d, env: {"sched": m.iswap_delay_schedule([d.q1, d.q2], 3, [0, 40e-9, 200e-9])}},
    # ---------------------------------------------------------------- RPE (virtual-Z corrections from a compile pass)
    "rpe_f_uncorrected": {"build": lambda m, d, env: {"sched": m.iswap_RPE_f([d.q1, d.q2], [0, 1, 3])}},
    "rpe_f": {"build": lambda m, d, env: _with_t1(m, d, m.iswap_RPE_f([d.q1, d.q2], [0, 1, 3], quantum_device=d.qd,
                                                                         final_axis="y"))},
    # qqea places the DG645 marker by the one pump latency (settings.pump_latency()); the lab utils.py
    # used iSWAP_DELAY for the marker and the DG645 latency for the RF time. With iSWAP_DELAY set
    # to the DG645 latency the lab code places it the unified way, so that is the reference here (see also
    # test_dg645_marker_lands_iswap_lead_after_the_previous_op).
    "rpe_f_dg645": {"knobs": lambda d, env: {"ISWAP_DG645": dg645(d), "ISWAP_LEAD": 16e-9, "iSWAP_DELAY": DG645["latency"]},
                    "build": lambda m, d, env: _with_t1(m, d, m.iswap_RPE_f([d.q1, d.q2], [1, 2], quantum_device=d.qd))},
    "rpe_theta_sum": {"build": lambda m, d, env: _with_t1(m, d, m.iswap_RPE_theta_sum(
        [d.q1, d.q2], [0, 1, 2], quantum_device=d.qd, warmup_iswaps=2, train_padding=8e-9, iswap_spacing=12e-9))},
    "rpe_theta_sum_knobs": {"knobs": {"ISWAP_LEAD": 16e-9, "ISWAP_SETTLE": 20e-9, "iSWAP_DELAY": 100e-9},
                            "build": lambda m, d, env: _with_t1(m, d, m.iswap_RPE_theta_sum(
                                [d.q1, d.q2], [1, 2], quantum_device=d.qd, final_axis="y"))},
    "rpe_d": {"build": lambda m, d, env: _with_t1(m, d, m.iswap_RPE_d([d.q1, d.q2], [1, 2], 100e-9,
                                                                         quantum_device=d.qd))},
    "rpe_d_settle": {"knobs": {"ISWAP_SETTLE": 100e-9}, "build": lambda m, d, env: _with_t1(
        m, d, m.iswap_RPE_d([d.q1, d.q2], [2], 100e-9, quantum_device=d.qd))},
    "dg645_marker_not_a_train": {"raises": True, "knobs": {"ISWAP_DG645": DG645, "iSWAP_DELAY": DG645["latency"]}, "build": lambda m, d, env:
                                 m.compute_iswap_t1(m.pump_probe_swap_schedule([d.q1, d.q2], [100e-9]), d.qd)},
    # schedule built with the default iSWAP_DELAY, times read with another: both checks of compute_iswap_t1
    "t1_negative": {"raises": True, "knobs": {"iSWAP_DELAY": 120e-9}, "build": lambda m, d, env:
                    _t1_with_delay(m, d, -400e-6)},
    "t1_overrun": {"raises": True, "knobs": {"iSWAP_DELAY": 120e-9}, "build": lambda m, d, env:
                   _t1_with_delay(m, d, 400e-6)},
    # ---------------------------------------------------------------- state tomography
    "qst_2q": {"build": qst_case()},
    "qst_2q_warmup": {"build": qst_case(warmup_iswaps=2, warmup_gap=40e-9)},
    "qst_2q_warmup_pulse": {"build": qst_case(warmup_iswaps=1, warmup_duration=400e-9, pad_identity=False)},
    "qst_2q_gap_only": {"build": qst_case(warmup_gap=200e-9)},
    "qst_1q": {"build": qst_case(op=16, n=1)},
    "qst_uncorrected_warning": {"build": lambda m, d, env: {"data": m.tomography_schedule(
        [d.q1, d.q2], 5760, instrument_coordinator=env.ic, quantum_device=d.qd)}},
    "qst_two_iswaps": {"raises": True, "build": lambda m, d, env: m.tomography_pre_build(
        [d.q1, d.q2], TWO_ISWAP_CLIFFORD, d.qd)},
    "qst_bad_gap": {"raises": True, "build": lambda m, d, env: m.tomography_pre_build(
        [d.q1, d.q2], 5760, d.qd, warmup_gap=6e-9)},
    "qst_ar_quantify": {"knobs": ar_quantify, "build": qst_case(warmup_iswaps=1)},
    "qst_ar_q1asm": {"knobs": ar_q1asm, "build": qst_case(warmup_iswaps=1)},
    # ---------------------------------------------------------------- process tomography
    "qpt_identity_reference": {"build": qpt_case()},
    "qpt_no_reference_pad_off": {"build": qpt_case(identity_reference=False, pad_identity=False)},
    "qpt_1q": {"build": qpt_case(op=3, n=1, identity_reference=False, experiments=[0, 5, 13, 35])},
    # live quirk kept: the empty correction array of a gate without iSWAP is consumed per gate -> StopIteration
    "qpt_uncorrected_pump_on": {"raises": True, "build": qpt_case(correct=False)},
    "qpt_wrong_correction_length": {"raises": True, "build": lambda m, d, env: m.process_tomography_schedule(
        [d.q1, d.q2], 5760, QPT_EXPERIMENTS, instrument_coordinator=env.ic, quantum_device=d.qd,
        correction_phase=np.zeros((3, 2)))},
    "qpt_ar_quantify_stagger": {"knobs": lambda d, env: {**ar_quantify(d, env), "READOUT_TRIGGER_STAGGER": 0.1e-6},
                                "build": qpt_case()},
    "qpt_ar_q1asm": {"knobs": ar_q1asm, "build": qpt_case()},
    "qpt_ar_q1asm_retuned": {"knobs": ar_q1asm_retuned, "build": qpt_case(identity_reference=False)},
    # ---------------------------------------------------------------- GST
    "gst": {"build": gst_case()},
    "gst_no_gap": {"knobs": {"ISWAP_CONSECUTIVE_GAP": 0.0}, "build": gst_case()},
    "gst_context": {"knobs": {"ISWAP_CONTEXT_PHASE": CONTEXT}, "build": gst_case()},
    "gst_dg645": {"knobs": {"ISWAP_DG645": DG645, "ISWAP_LEAD": 16e-9, "iSWAP_DELAY": DG645["latency"]}, "build": gst_case()},
    "gst_dg645_context": {"knobs": {"ISWAP_DG645": DG645, "ISWAP_LEAD": 16e-9, "iSWAP_DELAY": DG645["latency"],
                                    "ISWAP_CONTEXT_PHASE": {"max_gap": 60e-9, "train": [(17.0, 15.0)]}},
                          "build": gst_case()},
    "gst_uncorrected_warning": {"build": gst_case(correct=False)},
    "gst_ar_quantify": {"knobs": ar_quantify, "build": gst_case()},
    "gst_ar_q1asm_dg645": {"knobs": lambda d, env: {**ar_q1asm(d, env), "ISWAP_DG645": DG645, "ISWAP_LEAD": 16e-9,
                                                    "iSWAP_DELAY": DG645["latency"],
                                                    "ISWAP_CONTEXT_PHASE": CONTEXT},
                           "build": gst_case()},
    "gst_wrong_correction_length": {"raises": True, "build": lambda m, d, env: m.GST_schedule(
        [d.q1, d.q2], gst_circuits(), instrument_coordinator=env.ic, quantum_device=d.qd,
        correction_phase=np.zeros((1, 2)))},
}

TWO_ISWAP_CLIFFORD = None


def _two_iswap_clifford():
    from qqea.schedules.clifford.clifford_group import TwoQubitClifford

    for idx in range(11520):
        if sum(g.count("iSWAP") for _, g in TwoQubitClifford(idx).gate_decomposition()) == 2:
            return idx
    raise AssertionError("no two-iSWAP Clifford")


@pytest.mark.parametrize("name", list(CASES))
def test_live_and_qqea_build_identical_schedules(live, qq, device, name):
    global TWO_ISWAP_CLIFFORD
    if TWO_ISWAP_CLIFFORD is None:
        TWO_ISWAP_CLIFFORD = _two_iswap_clifford()
    check_case(live, qq, device, CASES[name])


def _compare_sides(device, side_l, side_q):
    out_l, err_l, txt_l, env_l = side_l
    out_q, err_q, txt_q, env_q = side_q
    assert err_l is None and err_q is None, (err_l, err_q)
    assert txt_l == txt_q
    assert set(out_l) == set(out_q)
    for key in out_l:
        if key != "cp":
            assert_same(key, out_l[key], out_q[key], device.qd)
    assert_same("ic", env_l.ic, env_q.ic, device.qd)


def test_qpt_empty_correction_array_means_no_correction(live, qq, device):
    """The empty array *_pre_build returns for a gate without iSWAP (no correction phases needed) is accepted as
    None. The lab utils.py raised StopIteration here; compare with its None run."""
    side_l = run_side(live.utils, live.utils, {"build": qpt_case(op=3, correct=False)}, device)
    side_q = run_side(live.utils, qq, {"build": qpt_case(op=3, pass_empty=True)}, device)
    _compare_sides(device, side_l, side_q)
    err_live = run_side(live.utils, live.utils, {"build": qpt_case(op=3, pass_empty=True)}, device)[1]
    assert isinstance(err_live, StopIteration), err_live          # the lab behaviour this replaces


def test_dg645_marker_lands_iswap_lead_after_the_previous_op(qq, device):
    """With the DG645 path on, the pump RF (marker edge + iSWAP_DELAY, the one pump latency) starts exactly ISWAP_LEAD
    after the operation before the gate, and compute_iswap_t1 returns that time (one pump latency for placement and
    RF times)."""
    from qqea.schedules import settings

    settings.ISWAP_DG645 = {k: v for k, v in dg645(device).items() if k != "latency"}
    settings.ISWAP_LEAD = 16e-9
    settings.iSWAP_DELAY = DG645["latency"]
    assert settings.pump_latency() == DG645["latency"]
    sched = qq.iswap_RPE_f([device.q1, device.q2], [1], quantum_device=device.qd)
    table = compile_(sched, device.qd).timing_table.data.sort_values("abs_time")
    marker = table[table["port"] == "snail:switch"].iloc[0]
    t_rf = float(marker.abs_time) + DG645["latency"]
    before = table[(table["abs_time"] + table["duration"] <= t_rf + 1e-12) & (table["port"].str.endswith(":mw", na=False))]
    prev_end = float((before["abs_time"] + before["duration"]).max())
    assert abs(t_rf - prev_end - settings.ISWAP_LEAD) < 1e-12, (t_rf, prev_end)
    t1 = qq.compute_iswap_t1(sched, device.qd)
    resets = table[table["operation"].str.match(r"ResetClockPhase\(clock='[^']*\.01'")]
    t_ref = float(resets[resets["abs_time"] <= t_rf]["abs_time"].max())
    assert abs(t1[0] - (t_rf - t_ref)) < 1e-12


def test_qpt_idle_reference_with_the_pump_off(live, qq, device):
    """correction_phase=None is accepted only with the edge's pump power at or below PUMP_OFF_DBM."""
    amp = device.edge.iswap.pulse_amp()
    device.edge.iswap.pulse_amp(-100)
    try:
        check_case(live, qq, device, {"build": qpt_case(correct=False)})
    finally:
        device.edge.iswap.pulse_amp(amp)


def test_ac_stark_fallback_and_correction_helpers(live, qq, device):
    t = [1.2e-6, 1.6e-6, 1.85e-6, 2.3e-6]
    # qqea has no module fallback for the AC-Stark phases (edge only), so compare with explicit values
    for ac in ((0.0, 0.0), (11.5, -128.0)):
        ctx = live.utils.iswap_context_phases(t, 200e-9, CONTEXT)
        assert ctx == qq.iswap_context_phases(t, 200e-9, CONTEXT)
        assert live.utils._iswap_rz_corrections(t, 123.4e3, ac, ctx) == qq._iswap_rz_corrections(t, 123.4e3, ac, ctx)
    with pytest.raises(ValueError):
        qq._iswap_rz_corrections(t, 0.0, None, [(0.0, 0.0)])
    assert live.utils._detuning_residual([device.q1, device.q2], device.qd) == \
        qq._detuning_residual([device.q1, device.q2], device.qd)
    assert live.utils._ac_stark_phases([device.q2, device.q1], device.qd) == \
        qq._ac_stark_phases([device.q2, device.q1], device.qd)
    assert live.utils._iswap_pulse_duration([device.q1, device.q2], device.qd) == \
        qq._iswap_pulse_duration([device.q1, device.q2], device.qd)


@pytest.mark.parametrize("name", ["rb_2q", "qst_ar_q1asm", "gst_ar_quantify", "pump_probe_ramsey"])
def test_twpa_marker_pass_matches_the_live_pass(live, qq, device, name):
    """The TWPA marker compile pass ported to qqea.schedules.twpa adds the same markers as the live twpa_marker.py."""
    from qqea.schedules import twpa

    case = CASES[name]
    scheds = []
    for module, pass_module in ((live.utils, live.twpa_marker), (qq, twpa)):
        env = types.SimpleNamespace(ic=FakeIC(), cluster=FakeCluster())
        values = case.get("knobs", {})
        values = values(device, env) if callable(values) else values
        with knobs(live.utils, values), contextlib.redirect_stdout(io.StringIO()):
            pass_module.install_twpa_measure(device.qd)
            try:
                out = case["build"](module, device, env)
                compiled = env.ic.compiled if "data" in out else compile_(out["sched"], device.qd)
            finally:
                pass_module.uninstall_twpa_measure(device.qd)
        scheds.append(compiled)
    rows = timing_rows(scheds[0])
    assert any(r[3].startswith("qubit") and r[3].endswith(":switch") for r in rows), "no TWPA marker was added"
    assert_same_compiled(*scheds)
