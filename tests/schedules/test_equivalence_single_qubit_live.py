"""The lab's live ``TWPA_schedule.py`` against qqea: identical single-qubit schedules.

Every case builds a schedule with the LIVE builder (``TWPA_schedule.py`` from the folder given by
``QQEA_LIVE_PACKAGES``, imported by path through the ``live`` fixture of ``test_equivalence_live.py``; nothing there is
modified) and with the qqea builder of the same name without the ``_TWPA`` suffix (``qqea.schedules.single_qubit``),
from the same arguments, and compiles both to Q1ASM against the offline quantum device of ``conftest.py``. Each side
compiles with its own TWPA marker pass installed (the live ``twpa_marker.install_twpa_measure`` /
``qqea.schedules.twpa.install_twpa_measure``). Required:

* identical schedule name and repetitions and identical calls to the (fake) pump / TWPA-pump sources,
* identical timing tables (operation, abs_time, duration, port, clock, acquisition flag, operation hash of every row),
* identical Q1ASM programs, waveforms and acquisition tables of every sequencer,
* a TWPA marker on a ``qubit*:switch`` port (so the pass really ran, or the builder added its own marker).

The readout / DRAG runners (``qqea.experiments.runners``) and ``run_schedule_direct`` are compared through a fake
instrument coordinator: identical call sequences, compiled programs and returned data.

Arguments that differ on purpose: the e-f pulse amplitude is an argument in qqea (``e2f_amp``, no package default) and a
module constant of the live module, set to the same test value here; the DG645 latency of the DG645 builders defaults to
``settings.pump_latency()`` in qqea and to a module constant of the live module; the readout-trigger stagger is the
``settings.READOUT_TRIGGER_STAGGER`` knob in qqea and a module constant of the live module.
"""

from __future__ import annotations

import contextlib
import inspect
import io
import types

import numpy as np
import pytest

from .test_equivalence_live import (  # noqa: F401 - live is a fixture
    DG645,
    LIVE_ROOT,
    FakeCluster,
    FakeIC,
    assert_same_compiled,
    compile_,
    live,
    timing_rows,
)

pytestmark = pytest.mark.skipif(
    LIVE_ROOT is None
    or not (LIVE_ROOT / "TWPA_schedule.py").exists()
    or not (LIVE_ROOT / "pycqed_randomized_benchmarking" / "utils.py").exists(),
    reason=f"live lab code not available ({LIVE_ROOT}); set QQEA_LIVE_PACKAGES",
)

E2F_AMP = 0.3                       # test value for the e-f pulse amplitude (both sides)


# ---------------------------------------------------------------------------------------------------------------------
# fakes and helpers
# ---------------------------------------------------------------------------------------------------------------------
class FakeSource:
    """Microwave source stand-in (SNAIL pump, TWPA pump): records every parameter call."""

    def __init__(self, log, name):
        self._log, self._name = log, name

    def __getattr__(self, attr):
        if attr.startswith("_"):
            raise AttributeError(attr)

        def call(*args):
            self._log.append((self._name, attr, repr(args)))

        return call


class RecordingIC(FakeIC):
    """FakeIC that keeps every compiled schedule it was given (runners that run more than one schedule)."""

    def __init__(self):
        super().__init__()
        self.all_compiled = []

    def prepare(self, compiled):
        super().prepare(compiled)
        self.all_compiled.append(compiled)


class FailingIC(RecordingIC):
    def wait_done(self, timeout_sec):
        super().wait_done(timeout_sec)
        raise RuntimeError("wait_done failed")


@contextlib.contextmanager
def twpa_pass(pass_module, qd):
    with contextlib.redirect_stdout(io.StringIO()):
        pass_module.install_twpa_measure(qd)
    try:
        yield
    finally:
        with contextlib.redirect_stdout(io.StringIO()):
            pass_module.uninstall_twpa_measure(qd)


@contextlib.contextmanager
def extra_clocks(qd, port_clocks):
    """Temporarily give the hardware config the modulation settings of ``like`` for each new ``port-clock`` key
    (``port_clocks``: {new_key: like_key}), e.g. extra readout clocks on a resonator port."""
    import copy

    saved = qd.hardware_config()
    cfg = copy.deepcopy(saved)
    mod = cfg["hardware_options"]["modulation_frequencies"]
    for new, like in port_clocks.items():
        mod[new] = dict(mod[like])
    qd.hardware_config(cfg)
    try:
        yield
    finally:
        qd.hardware_config(saved)


def has_twpa_marker(compiled) -> bool:
    return any(r[3].startswith("qubit") and r[3].endswith(":switch") for r in timing_rows(compiled))


def live_function(ts, name):
    return getattr(ts, name + "_TWPA", None) or getattr(ts, name)


def assert_same_data(a, b):
    if isinstance(a, tuple):
        assert isinstance(b, tuple) and len(a) == len(b)
        for x, y in zip(a, b):
            assert_same_data(x, y)
    else:
        assert a.identical(b), (a, b)


# ---------------------------------------------------------------------------------------------------------------------
# builder cases: "fn" = qqea name, "kw"(d, src) = arguments of both sides (src.snail / src.twpa: fake sources),
# "qq_kw" = qqea-only arguments, "live_attrs"(lv) = live module constants, "knobs"(lv) = qqea settings knobs
# (lv: the live modules)
# ---------------------------------------------------------------------------------------------------------------------
T = np.linspace(0, 20e-6, 5)
T_PUMP = np.array([40e-9, 200e-9, 1e-6])
AMPS = np.linspace(-0.5, 0.5, 4)
SWEEP = np.linspace(-1e6, 1e6, 3)
E2F = {"qq_kw": {"e2f_amp": E2F_AMP}, "live_attrs": lambda lv: {"E2F_G_AMP": E2F_AMP}}


def _ro(d, q=1):
    return getattr(d, f"q{q}").clock_freqs.readout()


def _f01(d, q=1):
    return getattr(d, f"q{q}").clock_freqs.f01()


def _spec(d, q=1, **extra):
    """Arguments of the heterodyne-type spectroscopy builders (pulse-level readout on qubit<q>:res)."""
    qb = getattr(d, f"q{q}")
    return dict(pulse_amp=0.05, pulse_duration=2e-6, frequencies=_ro(d, q) + SWEEP,
                acquisition_delay=qb.measure.acq_delay(), integration_time=1.5e-6, port=f"qubit{q}:res",
                clock=f"qubit{q}.ro", **extra)


def _dressed(d):
    return dict(multiplexing_freq=[_ro(d) - 0.5e6, _ro(d), _ro(d) + 0.5e6])


# the dressed-state readout clocks of multiplex_IQ / RO_raw_trace share the LO of the qubit1 readout
DRESSED_CLOCKS = {f"qubit1:res-qubit1.dres_{s}": "qubit1:res-qubit1.ro" for s in "gef"}


CASES = {
    # ---------------------------------------------------------------- pulse-level readouts (hand-written TWPA marker)
    "time_of_flight_calibration-square": dict(fn="time_of_flight_calibration", kw=lambda d, src: dict(
        port="qubit1:res", clock="qubit1.ro", pulse_duration=1e-6, pulse_amp=0.1, acq_duration=1e-6,
        time_of_flight=200e-9)),
    "time_of_flight_calibration-drag-delay": dict(fn="time_of_flight_calibration", kw=lambda d, src: dict(
        port="qubit2:res", clock="qubit2.ro", pulse_duration=1e-6, pulse_amp=0.1, acq_duration=1.2e-6,
        time_of_flight=200e-9, TWPA_delay=-40e-9, pulse_type="DRAG")),
    "sweep_optimal_TWPA": dict(fn="sweep_optimal_TWPA", kw=lambda d, src: dict(
        TWPA_pump=src.twpa, TWPA_freq=7.9e9, TWPA_power=-5.0, **_spec(d))),
    "heterodyne_spec_sched_nco": dict(fn="heterodyne_spec_sched_nco", kw=lambda d, src: _spec(d)),
    "multiplexed_heterodyne_spec_sched_nco": dict(fn="multiplexed_heterodyne_spec_sched_nco", kw=lambda d, src: dict(
        pulse_amp=0.05, pulse_duration=2e-6, frequencies_qubit1=_ro(d, 1) + SWEEP, frequencies_qubit2=_ro(d, 2) + SWEEP,
        frequencies_idx=np.arange(3), acquisition_delay=d.q1.measure.acq_delay(), integration_time=1.5e-6,
        ports=["qubit1:res", "qubit2:res"], clocks=["qubit1.ro", "qubit2.ro"])),
    "two_tone_spec_sched_nco": dict(fn="two_tone_spec_sched_nco", kw=lambda d, src: dict(
        spec_pulse_amp=0.05, spec_pulse_duration=2e-6, spec_pulse_port="qubit1:mw", spec_pulse_clock="qubit1.01",
        spec_pulse_frequencies=_f01(d) + 5 * SWEEP, ro_pulse_amp=d.q1.measure.pulse_amp(), ro_pulse_duration=2e-6,
        ro_pulse_delay=200e-9, ro_pulse_port="qubit1:res", ro_pulse_clock="qubit1.ro", ro_pulse_frequency=_ro(d),
        ro_acquisition_delay=d.q1.measure.acq_delay(), ro_integration_time=1.5e-6, init_duration=10e-6)),
    "dressed_e_cavity": dict(fn="dressed_e_cavity", kw=lambda d, src: _spec(d, qubit="qubit1")),
    "f_state_cavity": dict(fn="f_state_cavity", kw=lambda d, src: _spec(d, qubit="qubit1"), **E2F),
    "multiplex_IQ": dict(fn="multiplex_IQ", kw=lambda d, src: dict(
        qubit=d.q1, prepared_states=[0, 1, 2], **_dressed(d)), clocks=DRESSED_CLOCKS, **E2F),
    "RO_raw_trace": dict(fn="RO_raw_trace", kw=lambda d, src: dict(
        qubit=d.q1, trace_time=1e-6, prepared_states=[0, 1, 2], **_dressed(d)), clocks=DRESSED_CLOCKS, **E2F),
    "pump_heterodyne_spec_sched_nco": dict(fn="pump_heterodyne_spec_sched_nco", kw=lambda d, src: dict(
        pump_frequency=5.0e9, pump_amp=-10.0, pump_duration=1e-6, snail_drive=src.snail, **_spec(d))),
    # live quirk kept: the inner frequency loop reuses the labels of the outer pump loop -> one pump point only
    "pump_heterodyne_spec_sched_nco-two-pump-points": dict(fn="pump_heterodyne_spec_sched_nco", raises=True,
                                                           kw=lambda d, src: dict(
        pump_frequency=5.0e9, pump_amp=np.array([-10.0, -5.0]), pump_duration=1e-6, snail_drive=src.snail, **_spec(d))),
    # ---------------------------------------------------------------- gate-level Measure (marker from the compile pass)
    "multiplexed_two_tone_spec_sched_nco": dict(fn="multiplexed_two_tone_spec_sched_nco", kw=lambda d, src: dict(
        qubits=[d.q1, d.q2], pulse_amp=0.05, pulse_duration=2e-6, frequencies_qubit1=_f01(d, 1) + 5 * SWEEP,
        frequencies_qubit2=_f01(d, 2) + 5 * SWEEP, frequencies_idx=np.arange(3), ro_pulse_delay=200e-9,
        init_duration=20e-6)),
    "rabi_sched": dict(fn="rabi_sched", kw=lambda d, src: dict(
        pulse_amp=AMPS, pulse_duration=d.q1.rxy.duration(), frequency=_f01(d), qubit=d.q1)),
    "rabi_amplification": dict(fn="rabi_amplification", kw=lambda d, src: dict(
        pulse_amp=d.q1.rxy.amp180() * np.array([0.98, 1.0, 1.02]), pulse_duration=d.q1.rxy.duration(), pi_number=3,
        frequency=_f01(d), qubit=d.q1)),
    "ramsey_sched": dict(fn="ramsey_sched", kw=lambda d, src: dict(times=T, qubit=d.q1, artificial_detuning=1e6)),
    "stark_ramsey_sched": dict(fn="stark_ramsey_sched", kw=lambda d, src: dict(
        times=T, qubit=d.q1, stark_amp=0.1, stark_freq=_f01(d) - 30e6, artificial_detuning=1e6)),
    "coupled_ramsey_sched": dict(fn="coupled_ramsey_sched", kw=lambda d, src: dict(
        times=T, qubit=d.q1, qubit_c=d.q2, condition=True, artificial_detuning=1e6)),
    "coupled_ramsey_sched-unconditioned": dict(fn="coupled_ramsey_sched", kw=lambda d, src: dict(
        times=T, qubit=d.q2, qubit_c=d.q1, condition=False, acq_protocol="ThresholdedAcquisition")),
    "coupled_phase_ramsey_sched": dict(fn="coupled_phase_ramsey_sched", kw=lambda d, src: dict(
        phases=np.linspace(0, 360, 4), qubit=d.q1, qubit_c=d.q2)),
    "echo_sched": dict(fn="echo_sched", kw=lambda d, src: dict(times=T, qubit=d.q2)),
    "t1_sched": dict(fn="t1_sched", kw=lambda d, src: dict(times=T, qubit=d.q1)),
    "t1_and_t2-case1": dict(fn="t1_and_t2", kw=lambda d, src: dict(times=T, qubit=d.q1, case=1)),
    "t1_and_t2-case2": dict(fn="t1_and_t2", kw=lambda d, src: dict(
        times=T, qubit=d.q1, case=2, artificial_detuning=1e5)),
    "t1_and_t2-case3": dict(fn="t1_and_t2", kw=lambda d, src: dict(
        times=T, qubit=d.q2, case=3, artificial_detuning=1e5)),
    "multi_qubit_t1_and_t2-case1": dict(fn="multi_qubit_t1_and_t2", kw=lambda d, src: dict(
        times=T, qubit_specifier=[d.q1, d.q2], case=1)),
    "multi_qubit_t1_and_t2-case3": dict(fn="multi_qubit_t1_and_t2", kw=lambda d, src: dict(
        times=T, qubit_specifier=[d.q1, d.q2], case=3, artificial_detuning=1e5)),
    "multiplexed_readout_calibration_sched": dict(fn="multiplexed_readout_calibration_sched", kw=lambda d, src: dict(
        qubits=[d.q1, d.q2], prepared_states=[0, 1])),
    "readout_calibration_sched": dict(fn="readout_calibration_sched", kw=lambda d, src: dict(
        qubit=d.q1, prepared_states=[0, 1, 2]), **E2F),
    "readout_calibration_sched-thresholded": dict(fn="readout_calibration_sched", kw=lambda d, src: dict(
        qubit=d.q2, prepared_states=[0, 1], acq_protocol="ThresholdedAcquisition")),
    "allxy_sched": dict(fn="allxy_sched", kw=lambda d, src: dict(qubit=d.q2)),
    "f_state_spec_sched_nco": dict(fn="f_state_spec_sched_nco", kw=lambda d, src: dict(
        spec_pulse_amp=0.05, spec_pulse_duration=2e-6, spec_pulse_port="qubit1:fs", spec_pulse_clock="qubit1.12",
        spec_pulse_frequencies=d.q1.clock_freqs.f12() + 5 * SWEEP, qubit=d.q1)),
    "f_state_rabi_sched": dict(fn="f_state_rabi_sched", kw=lambda d, src: dict(
        pulse_amp=AMPS, pulse_duration=200e-9, frequency=d.q1.clock_freqs.f12(), qubit=d.q1)),
    "f_state_t1-case1": dict(fn="f_state_t1", kw=lambda d, src: dict(times=T, qubit=d.q1, case=1)),
    "f_state_t1-case2": dict(fn="f_state_t1", kw=lambda d, src: dict(times=T, qubit=d.q1, case=2), **E2F),
    "rabi_population-case1": dict(fn="rabi_population", kw=lambda d, src: dict(
        qubit=d.q1, case=1, angles=np.linspace(0, 180, 4)), **E2F),
    "rabi_population-case2": dict(fn="rabi_population", kw=lambda d, src: dict(
        qubit=d.q1, case=2, angles=np.linspace(0, 180, 4)), **E2F),
    "cavity_charging": dict(fn="cavity_charging", kw=lambda d, src: dict(
        qubit=d.q1, pulse_amp=np.array([0.0, 0.05]), frequency=_ro(d), port="qubit1:res", clock="qubit1.ro")),
    # ---------------------------------------------------------------- SNAIL pump (marker-gated)
    "SNAIL_swap_sched-iSWAP": dict(fn="SNAIL_swap_sched", kw=lambda d, src: dict(
        pulse_frequency=5.0e9, pulse_amp=np.array([-10.0, -5.0]), pulse_duration=200e-9, snail_drive=src.snail,
        qubit_specifier=[d.q1, d.q2], qubit_e=[d.q1], swap_type="iSWAP")),
    "SNAIL_swap_sched-bSWAP": dict(fn="SNAIL_swap_sched", kw=lambda d, src: dict(
        pulse_frequency=5.0e9, pulse_amp=-10.0, pulse_duration=np.array([100e-9, 300e-9]), snail_drive=src.snail,
        qubit_specifier=d.q1, qubit_e=[d.q1], swap_type="bSWAP", acq_protocol="ThresholdedAcquisition")),
    "SNAIL_spec_sched": dict(fn="SNAIL_spec_sched", kw=lambda d, src: dict(
        spec_pulse_amp=-10.0, spec_pulse_duration=1e-6, spec_pulse_frequencies=np.array([5.0e9, 5.1e9]),
        snail_drive=src.snail, qubit=d.q1, init_duration=20e-6)),
    "pump_t1_sched": dict(fn="pump_t1_sched", kw=lambda d, src: dict(
        times=T_PUMP, snail_drive=src.snail, qubit_specifier=[d.q1, d.q2], qubit_e=[d.q1])),
    "pump_ramsey_sched": dict(fn="pump_ramsey_sched", kw=lambda d, src: dict(
        times=T_PUMP, snail_drive=src.snail, qubit_specifier=[d.q1, d.q2], qubit_e=[d.q2], artificial_detuning=1e6)),
    "pump_t1_and_t2_sched-case1": dict(fn="pump_t1_and_t2_sched", kw=lambda d, src: dict(
        times=T_PUMP, snail_drive=src.snail, qubit_specifier=[d.q1, d.q2], qubit_e=[d.q1], case=1)),
    # live quirk kept: case 2 refers to an undefined name (NameError on both sides)
    "pump_t1_and_t2_sched-case2": dict(fn="pump_t1_and_t2_sched", raises=True, kw=lambda d, src: dict(
        times=T_PUMP, snail_drive=src.snail, qubit_specifier=d.q1, qubit_e=[d.q1], case=2)),
    "pump_RPM-case1": dict(fn="pump_RPM", kw=lambda d, src: dict(
        qubit=d.q1, case=1, angles=np.linspace(0, 180, 3), pump_frequency=5.0e9, pump_amp=-10.0, pump_duration=1e-6,
        snail_drive=src.snail), **E2F),
    "pump_RPM-case2": dict(fn="pump_RPM", kw=lambda d, src: dict(
        qubit=d.q1, case=2, angles=np.linspace(0, 180, 3), pump_frequency=5.0e9, pump_amp=-10.0, pump_duration=1e-6,
        snail_drive=src.snail), **E2F),
    # ---------------------------------------------------------------- SNAIL pump gated by a DG645
    "SNAIL_swap_dg645_sched-iSWAP": dict(fn="SNAIL_swap_dg645_sched", kw=lambda d, src: dict(
        pump_duration=200e-9, qubit_specifier=[d.q1, d.q2], qubit_e=d.q1, dg_latency=DG645["latency"])),
    "SNAIL_swap_dg645_sched-bSWAP-short-latency": dict(fn="SNAIL_swap_dg645_sched", kw=lambda d, src: dict(
        pump_duration=3 * 200e-9 + 2 * 40e-9, qubit_specifier=[d.q1, d.q2], qubit_e=[d.q1, d.q2], swap_type="bSWAP",
        dg_latency=8e-9, pre_pump_buffer=40e-9, post_pump_wait=100e-9, acq_protocol="SSBIntegrationComplex")),
    "SNAIL_swap_dg645_sched-pump-off": dict(fn="SNAIL_swap_dg645_sched", kw=lambda d, src: dict(
        pump_duration=0.0, qubit_specifier=d.q2, qubit_e=d.q2, dg_latency=DG645["latency"])),
    # default latency: the live module constant vs settings.pump_latency() with the DG645 path at that latency
    "SNAIL_swap_dg645_sched-default-latency": dict(
        fn="SNAIL_swap_dg645_sched", kw=lambda d, src: dict(pump_duration=200e-9, qubit_specifier=[d.q1, d.q2],
                                                            qubit_e=d.q2),
        knobs=lambda lv: {"ISWAP_DG645": {**DG645, "latency": lv.TS.DG645_PUMP_LATENCY}, "iSWAP_DELAY": lv.TS.DG645_PUMP_LATENCY}),
    "SNAIL_swap_dg645_timing_sched": dict(fn="SNAIL_swap_dg645_timing_sched", kw=lambda d, src: dict(
        probe_time=-100e-9, qubit_specifier=[d.q1, d.q2], qubit_e=d.q1)),
    "SNAIL_swap_dg645_timing_sched-late-probe": dict(fn="SNAIL_swap_dg645_timing_sched", kw=lambda d, src: dict(
        probe_time=400e-9, qubit_specifier=d.q2, qubit_e=[d.q2], trigger_lead=200e-9, readout_delay=1.2e-6,
        trigger_duration=40e-9, acq_protocol="SSBIntegrationComplex")),
    # ---------------------------------------------------------------- multi-qubit active reset test
    "active_reset_test_sched": dict(
        fn="active_reset_test_sched", kw=lambda d, src: dict(
            qubits=[d.q1, d.q2], prepared_states=[(0, 0), (1, 0), (0, 1), (1, 1)], rounds=2,
            wait={"qubit1": 3e-6, "qubit2": 2e-6}),
        knobs=lambda lv: {"READOUT_TRIGGER_STAGGER": lv.TS.READOUT_TRIGGER_STAGGER}),
    "active_reset_test_sched-stagger": dict(
        fn="active_reset_test_sched", kw=lambda d, src: dict(
            qubits=[d.q2, d.q1], prepared_states=[(1, 1)], rounds=3, settle=0.5e-6, final_delay=10e-6),
        live_attrs=lambda lv: {"READOUT_TRIGGER_STAGGER": 100e-9},
        knobs=lambda lv: {"READOUT_TRIGGER_STAGGER": 100e-9}),
}


def build_side(fn, pass_module, d, kwargs):
    """(schedule, compiled schedule) or the exception the build or compilation raised."""
    with twpa_pass(pass_module, d.qd), contextlib.redirect_stdout(io.StringIO()):
        try:
            sched = fn(**kwargs)
            return sched, compile_(sched, d.qd)
        except Exception as e:  # noqa: BLE001 - errors are compared
            return e, None


@pytest.mark.parametrize("name", list(CASES))
def test_live_and_qqea_build_identical_single_qubit_schedules(live, device, monkeypatch, name):
    from qqea.schedules import settings, twpa
    from qqea.schedules import single_qubit as sq

    case = CASES[name]
    for attr, value in case.get("live_attrs", lambda lv: {})(live).items():
        monkeypatch.setattr(live.TS, attr, value)
    for knob, value in case.get("knobs", lambda lv: {})(live).items():
        setattr(settings, knob, value)                              # put back by the autouse _reset_settings
    sides = []
    with extra_clocks(device.qd, case.get("clocks", {})):
        for fn, pass_module, extra in ((live_function(live.TS, case["fn"]), live.twpa_marker, {}),
                                       (getattr(sq, case["fn"]), twpa, case.get("qq_kw", {}))):
            log = []
            src = types.SimpleNamespace(snail=FakeSource(log, "snail"), twpa=FakeSource(log, "twpa"))
            sched, compiled = build_side(fn, pass_module, device, {**case["kw"](device, src), **extra})
            sides.append((sched, compiled, log))
    (s_l, c_l, log_l), (s_q, c_q, log_q) = sides
    assert log_l == log_q
    if case.get("raises"):
        assert isinstance(s_l, Exception) and type(s_l) is type(s_q) and str(s_l) == str(s_q), (s_l, s_q)
        return
    for s in (s_l, s_q):
        if isinstance(s, Exception):
            raise s
    assert (s_l.name, s_l.repetitions) == (s_q.name, s_q.repetitions)
    assert_same_compiled(c_l, c_q)
    assert has_twpa_marker(c_q), "no TWPA marker"


def test_every_live_builder_has_a_case(live):
    """Every builder of the live module is compared here or in the runner tests below (or has been dropped on
    purpose)."""
    from qqea.schedules import single_qubit as sq

    live_builders = {n for n, f in vars(live.TS).items()
                     if inspect.isfunction(f) and f.__module__ == live.TS.__name__ and not n.startswith("_")}
    qq_names = {n[:-len("_TWPA")] if n.endswith("_TWPA") and n != "sweep_optimal_TWPA" else n for n in live_builders}
    covered = {c["fn"] for c in CASES.values()} | set(RUNNERS) | {"run_schedule_direct"}
    shared = {"add_stark_tone", "add_active_reset"}       # helpers, covered through the builders that use them
    assert qq_names - covered - shared == set()
    for name in qq_names - set(RUNNERS) - {"add_active_reset"}:
        assert callable(getattr(sq, name)), name


def test_dg645_latency_defaults_to_the_pump_latency_setting(device):
    """Without ``dg_latency`` the DG645 trigger leads the pump by ``settings.pump_latency()`` at call time."""
    from qqea.schedules import settings
    from qqea.schedules import single_qubit as sq

    def lead(**kw):
        sched = sq.SNAIL_swap_dg645_sched(200e-9, [device.q1, device.q2], device.q1, **kw)
        return -sched.schedulables["DG645 trigger"]["timing_constraints"][0]["rel_time"]

    assert lead() == settings.pump_latency() == settings.iSWAP_DELAY
    settings.iSWAP_DELAY = 132e-9
    settings.ISWAP_DG645 = {k: v for k, v in DG645.items() if k != "latency"}
    assert lead() == settings.pump_latency() == 132e-9
    assert lead(dg_latency=100e-9) == 100e-9


# ---------------------------------------------------------------------------------------------------------------------
# runners: readout optimisation / DRAG (qqea.experiments.runners) and run_schedule_direct
# ---------------------------------------------------------------------------------------------------------------------
RUNNERS = {
    "readout_freq_optimization": lambda d: dict(qubit=d.q1, frequencies=_ro(d) + SWEEP),
    "readout_amp_optimization": lambda d: dict(qubit=d.q2, amps=np.array([0.05, 0.1, 0.15])),
    "readout_len_optimization": lambda d: dict(qubit=d.q1, lens=np.array([1e-6, 2e-6, 3e-6])),
    "readout_weight_optimization": lambda d: dict(qubit=d.q1),
    "DRAG_calibration_sched": lambda d: dict(qubit=d.q2, motzoi_list=np.linspace(-0.1, 0.1, 3)),
}


def _compare_runs(device, sides):
    (out_l, ic_l), (out_q, ic_q) = sides
    assert ic_l.calls == ic_q.calls
    assert len(ic_l.all_compiled) == len(ic_q.all_compiled) > 0
    for a, b in zip(ic_l.all_compiled, ic_q.all_compiled):
        assert_same_compiled(a, b)
        assert has_twpa_marker(b), "no TWPA marker"
    assert_same_data(out_l, out_q)


@pytest.mark.parametrize("name", list(RUNNERS))
def test_live_and_qqea_runners_run_identical_schedules(live, device, name):
    from qqea.experiments import runners
    from qqea.schedules import twpa

    sides = []
    for fn, pass_module in ((live_function(live.TS, name), live.twpa_marker), (getattr(runners, name), twpa)):
        ic = RecordingIC()
        with twpa_pass(pass_module, device.qd), contextlib.redirect_stdout(io.StringIO()):
            out = fn(**RUNNERS[name](device), instrument_coordinator=ic, quantum_device=device.qd, repetitions=3)
        sides.append((out, ic))
    _compare_runs(device, sides)


@pytest.mark.parametrize("ic_class", [RecordingIC, FailingIC])
def test_run_schedule_direct_matches_live(live, device, ic_class):
    """Same coordinator calls (stop before and after, also on an error), same compiled program, same returned data
    and the same clean-up of the (fake) cluster's feedback triggers."""
    from qqea.schedules import single_qubit as sq
    from qqea.schedules import twpa

    sides, logs = [], []
    for module, pass_module in ((live.TS, live.twpa_marker), (sq, twpa)):
        ic, cluster = ic_class(), FakeCluster()
        cluster.modules[2].sequencers[0]._values["thresholded_acq_trigger_en"] = True   # left on by a feedback run
        sched = live_function(module, "active_reset_test_sched")([device.q1, device.q2], [(1, 0), (0, 1)], rounds=1)
        out, err = None, None
        with twpa_pass(pass_module, device.qd), contextlib.redirect_stdout(io.StringIO()):
            try:
                out = module.run_schedule_direct(sched, device.qd, ic, cluster=cluster, timeout=5)
            except RuntimeError as e:
                err = str(e)
        assert (err is None) == (ic_class is RecordingIC), err
        sides.append((out if err is None else (), ic))
        logs.append(cluster.log)
    assert logs[0] == logs[1] and ("module7.seq0", "thresholded_acq_trigger_en", (False,)) in logs[0]
    assert sides[0][1].calls[0] == "stop" and sides[0][1].calls[-1] == "stop"
    _compare_runs(device, sides)
