"""readout_excitation_calibration: P(1) after a readout-port tone vs frequency (meas_ctrl replaced by a fake),
frequency moved only when the current one excites the qubit, and only on success."""
import json
import types

import numpy as np

from test_experiments_nodes import FakeMeasCtrl, FakeParam, FakeQubit, make_nodes


def qubit():
    q = FakeQubit()
    q.measure.pulse_amp = FakeParam(0.15)
    return q


def fake_sweep(p1):
    def run(schedule_function, sched_kwargs, settables, setpoints, label, repetitions, **kw):
        run.calls.append(dict(fn=schedule_function.__name__, kwargs=sched_kwargs, setpoints=np.asarray(setpoints),
                              label=label, repetitions=repetitions))
        return types.SimpleNamespace(y0=types.SimpleNamespace(values=np.asarray(p1(np.asarray(setpoints)))))
    run.calls = []
    return run


def window(lo, hi, f_ref, level=0.065, base=0.006):
    def p1(setpoints):
        off = setpoints - f_ref
        out = np.where((off >= lo - 1) & (off <= hi + 1), level, base)
        out[-1] = base                       # no-tone reference
        return out
    return p1


def test_moves_out_of_a_window_and_logs(tmp_path):
    q = qubit()
    f0 = q.clock_freqs.readout()
    nodes = make_nodes(meas_ctrl=FakeMeasCtrl())
    nodes._run_sweep = fake_sweep(window(0, 225e3, f0))
    log = tmp_path / "exc.jsonl"
    ok, f = nodes.readout_excitation_calibration(q, log=str(log))
    assert ok and f == f0 - 25e3 and q.clock_freqs.readout() == f0 - 25e3
    call = nodes._run_sweep.calls[0]
    assert call["fn"] == "readout_excitation_sched" and call["kwargs"]["reference_last"] is True
    assert call["setpoints"].size == 26 and call["setpoints"][-1] == f0          # 25 tones + reference
    rec = json.loads(log.read_text().splitlines()[0])
    assert rec["chosen"] == f0 - 25e3 and rec["f_opt"] == f0 and len(rec["p1"]) == 25


def test_keeps_a_safe_frequency():
    q = qubit()
    f0 = q.clock_freqs.readout()
    nodes = make_nodes()
    nodes._run_sweep = fake_sweep(window(1e9, 2e9, f0))
    assert nodes.readout_excitation_calibration(q, log=False) == (True, f0)
    assert q.clock_freqs.readout() == f0


def test_fails_without_a_safe_frequency_and_leaves_the_qubit():
    q = qubit()
    f0 = q.clock_freqs.readout()
    nodes = make_nodes()
    nodes._run_sweep = fake_sweep(window(-400e3, 400e3, f0))
    assert nodes.readout_excitation_calibration(q, log=False) == (False, None)
    assert q.clock_freqs.readout() == f0


def test_dead_readout_is_not_used():
    q = qubit()
    f0 = q.clock_freqs.readout()
    nodes = make_nodes()
    nodes._run_sweep = fake_sweep(lambda s: np.zeros(s.size))
    assert nodes.readout_excitation_calibration(q, log=False) == (False, None)
    assert q.clock_freqs.readout() == f0


def test_update_false_reports_without_writing():
    q = qubit()
    f0 = q.clock_freqs.readout()
    nodes = make_nodes()
    nodes._run_sweep = fake_sweep(window(0, 225e3, f0))
    assert nodes.readout_excitation_calibration(q, log=False, update=False) == (True, f0 - 25e3)
    assert q.clock_freqs.readout() == f0


def test_reference_not_read_as_zero_is_not_used():
    """Stale threshold (no-tone reference read mostly as 1): the scan must fail, not pass as 'no excitation'."""
    q = qubit()
    f0 = q.clock_freqs.readout()
    nodes = make_nodes()

    def p1(setpoints):
        out = np.full(setpoints.size, 0.98)
        off = setpoints - f0
        out[(off >= 0) & (off <= 50e3)] = 0.89           # what a garbled assignment looked like on hardware
        out[-1] = 0.98                                   # no-tone reference
        return out
    nodes._run_sweep = fake_sweep(p1)
    assert nodes.readout_excitation_calibration(q, log=False) == (False, None)
    assert q.clock_freqs.readout() == f0
