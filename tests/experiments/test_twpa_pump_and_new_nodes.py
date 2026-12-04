"""TWPA pump re-level before readout calibrations, the pump driver helpers, the static-ZZ node, the RO-frequency
scan log and the coherence default delays. Fake instruments only."""

import json

import numpy as np
import pytest
import xarray as xr

from qqea.experiments.calibration_nodes import CalibrationNodes
from qqea.experiments.hp83732b import HP83732B
from qqea.experiments.nodes import _base, iswap_stark
from qqea.experiments.nodes.readout import ReadoutNodes

from test_experiments_nodes import FakeDevice, FakeMeasCtrl, FakeParam, FakeQubit, make_nodes


class FakePump:
    """SCPI stand-in: POW? / POW, SYST:ERR? from a queue; ``broken`` queues a +610 after every write."""

    def __init__(self, errors=(), broken=False):
        self.power = 14.2
        self.errors = list(errors)
        self.broken = broken
        self.writes = []

    def ask(self, cmd):
        if cmd == "POW?":
            return f"{self.power:+.2f}"
        if cmd == "SYST:ERR?":
            return self.errors.pop(0) if self.errors else '+0,"No error"'
        raise AssertionError(cmd)

    def write(self, cmd):
        self.writes.append(cmd)
        if self.broken:
            self.errors.append('+610,"Track and hold failed"')


def test_relevel_without_a_pump_is_skipped():
    nodes = make_nodes()
    assert nodes.twpa_pump is None
    assert nodes._relevel_twpa_pump() is True


def test_relevel_resends_the_power_and_accepts_a_clean_queue(monkeypatch):
    monkeypatch.setattr(_base.time, "sleep", lambda s: None)
    pump = FakePump(errors=['-420,"Query UNTERMINATED"'])
    nodes = make_nodes(twpa_pump=pump)
    assert nodes._relevel_twpa_pump() is True
    assert pump.writes == ["POW 14.2"]


def test_relevel_fails_on_a_persistent_track_and_hold_error(monkeypatch):
    monkeypatch.setattr(_base.time, "sleep", lambda s: None)
    pump = FakePump(broken=True)
    nodes = make_nodes(twpa_pump=pump)
    assert nodes._relevel_twpa_pump(retries=1) is False
    assert len(pump.writes) == 2


def test_readout_calibrations_stop_before_measuring_when_the_pump_fails(monkeypatch):
    monkeypatch.setattr(_base.time, "sleep", lambda s: None)
    mc = FakeMeasCtrl()
    nodes = make_nodes(meas_ctrl=mc, twpa_pump=FakePump(broken=True))
    assert nodes.readout_calibration(FakeQubit()) == (False, None)
    assert nodes.multiplexed_readout_calibration([FakeQubit("q1"), FakeQubit("q2")]) == (False, {"q1": None, "q2": None})
    assert nodes.resonator_calibration(FakeQubit()) == (False, None)
    assert mc.runs == []


def test_pump_driver_helpers_talk_scpi():
    pump = FakePump(errors=['+610,"Track and hold failed"'])
    HP83732B.relevel(pump)
    assert pump.writes == ["POW 14.2"]
    assert HP83732B.get_errors(pump) == ['+610,"Track and hold failed"', '+0,"No error"']
    for name in ("relevel", "get_errors", "health", "on", "off"):
        assert callable(getattr(HP83732B, name))


def test_coherence_default_delays_reach_250_us():
    import inspect
    tau = inspect.signature(CalibrationNodes.multi_qubit_t1_and_t2).parameters["tau_setpoints"].default
    assert tau.size == 124 and tau.max() == pytest.approx(247.5e-6) and np.diff(tau)[:39].max() == pytest.approx(1e-6)


def test_ro_freq_scan_log_line(tmp_path):
    rng = np.random.default_rng(1)
    freqs = np.linspace(7.0e9 - 1e6, 7.0e9 + 1e6, 5)
    cols = []
    for _ in freqs:
        cols += [rng.normal(0, 1, 400) + 1j * rng.normal(0, 1, 400), rng.normal(4, 1, 400) + 1j * rng.normal(0, 1, 400)]
    ds = xr.Dataset({"y0": (("shot", "acq"), np.column_stack(cols))})
    q = FakeQubit()
    q.measure = type("M", (), {"pulse_amp": FakeParam(0.1), "integration_time": FakeParam(2e-6)})()
    path = tmp_path / "scan.jsonl"
    ReadoutNodes._log_ro_freq_scan(q, ds, freqs, 7.0e9, 7.0e9 + 2e5, 100, path=str(path))
    rec = json.loads(path.read_text().splitlines()[0])
    assert rec["qubit"] == "qubit1" and len(rec["snr"]) == 5 and len(rec["fidelity"]) == 5
    assert rec["optimal_freq"] == pytest.approx(7.0e9 + 2e5) and min(rec["fidelity"]) > 0.9


def test_zz_static_calibration_stores_zeta_on_the_edge(monkeypatch):
    made = []
    monkeypatch.setattr(_base, "ScheduleGettable", lambda device, **kw: made.append(kw) or kw)
    monkeypatch.setattr(iswap_stark, "zz_static_fit", lambda ds, det, plot=False: 123.4e3)

    class Edge:
        def __init__(self):
            self.zz = FakeParam(None)
            self.iswap = type("I", (), {"parameters": {"zz_static": None}, "zz_static": self.zz})()

    edge = Edge()
    device = FakeDevice()
    device.get_edge = lambda name: edge if name == "qubit1_qubit2" else (_ for _ in ()).throw(KeyError(name))
    mc = FakeMeasCtrl()
    nodes = CalibrationNodes(device, mc, 216e-9)
    ok, zeta = nodes.zz_static_calibration(FakeQubit("qubit1"), FakeQubit("qubit2"))
    assert ok and zeta == pytest.approx(123.4e3) and edge.zz() == pytest.approx(123.4e3)
    assert made[0]["schedule_function"].__name__ == "coupled_ramsey_sched"
    assert ("setpoints_grid", ) == mc.calls[-1][:1]
