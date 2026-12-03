"""DG645 pump-gate helpers: levels are arguments and are always checked; against the lab's previous module (if available)
the helpers send the same commands."""
import importlib
import os
import sys
from pathlib import Path

import pytest

from qqea.experiments import dg645 as D


class FakeDG:
    """Records the commands; LAMP / LOFF / DLAY read back what was written."""

    OUTPUTS = D.DG645.OUTPUTS
    CHANNELS = D.DG645.CHANNELS

    def __init__(self):
        self.log, self.levels, self.delays, self.err = [], {}, {}, []
        self.parameters = {"burst_mode": self.burst_mode}

    def burst_mode(self, value):
        self.log.append(("burst_mode", value))

    def write(self, cmd):
        self.log.append(("write", cmd))
        head, _, args = cmd.partition(" ")
        if head in ("LAMP", "LOFF"):
            idx, value = args.split(",")
            self.levels[(head, int(idx))] = float(value)

    def ask(self, cmd):
        self.log.append(("ask", cmd))
        if cmd.startswith(("LAMP?", "LOFF?")):
            return str(self.levels.get((cmd[:4], int(cmd[5:])), 0.0))
        return "1"

    def set_delay(self, channel, reference, delay):
        self.log.append(("delay", channel, reference, round(float(delay), 15)))
        self.delays[channel] = (reference, float(delay))

    def _get_delay(self, channel):
        return self.delays.get(channel, ("T0", 0.0))

    def errors(self):
        return list(self.err)


def test_amplitude_is_required_and_the_limit_is_enforced_before_any_write():
    dg = FakeDG()
    with pytest.raises(TypeError):
        D.configure_pump_gate(dg)                                          # no default amplitude
    with pytest.raises(ValueError, match="exceeds the switch limit"):
        D.configure_pump_gate(dg, amplitude=1.5, max_amplitude=1.0)
    with pytest.raises(ValueError, match="exceeds the switch limit"):
        D.configure_pump_train(dg, amplitude=1.5, max_amplitude=1.0)
    assert dg.log == []


def test_pump_gate_sets_every_output_and_checks_the_levels():
    dg = FakeDG()
    D.configure_pump_gate(dg, ("AB", "CD"), start=10e-9, width=300e-9, amplitude=1.0, max_amplitude=1.2)
    assert dg.levels == {("LOFF", 1): 0.0, ("LAMP", 1): 1.0, ("LOFF", 2): 0.0, ("LAMP", 2): 1.0}
    assert dg.delays == {"A": ("T0", 10e-9), "B": ("A", 300e-9), "C": ("T0", 10e-9), "D": ("C", 300e-9)}
    assert ("write", "TSRC 1") in dg.log and ("ask", "LAMP?2") in dg.log


def test_level_check_catches_a_changed_output():
    dg = FakeDG()
    D.configure_pump_gate(dg, amplitude=1.0)
    width = D.DG645PumpWidth(dg, max_amplitude=1.0)
    width.parameter(200e-9)
    assert all(dg.delays[o[1]] == (o[0], 200e-9) for o in D.ALL_OUTPUTS)
    dg.levels[("LOFF", 3)] = 0.5                                           # someone changed EF's offset
    with pytest.raises(RuntimeError, match="EF"):
        width.parameter(100e-9)
    dg.levels[("LOFF", 3)] = 0.0
    dg.levels[("LAMP", 4)] = 1.5                                           # GH above the limit
    with pytest.raises(RuntimeError, match="GH"):
        D.check_pump_gate_levels(dg, max_amplitude=1.0)


def test_pump_train_trims_and_unused_outputs():
    dg = FakeDG()
    trims = {"CD": -0.2e-9, "EF": -0.4e-9}
    length = D.configure_pump_train(dg, n_pulses=2, width=100e-9, gap=20e-9, amplitude=1.0, trims=trims)
    assert length == pytest.approx(220e-9)
    assert dg.delays["A"] == ("T0", 0.0) and dg.delays["B"] == ("A", 100e-9)
    assert dg.delays["C"] == ("T0", 120e-9) and dg.delays["D"] == ("C", pytest.approx(100e-9 - 0.2e-9))
    assert dg.delays["F"] == ("E", 0.0) and dg.delays["H"] == ("G", 0.0)          # unused outputs: no pulse
    dg2 = FakeDG()
    D.configure_pump_train(dg2, n_pulses=1, width=100e-9, amplitude=1.0, trims=trims, duplicate_unused=True)
    assert dg2.delays["F"] == ("E", 100e-9) and dg2.delays["E"] == ("T0", 0.0)   # copies pulse 0 (AB trim)
    with pytest.raises(ValueError):
        D.configure_pump_train(FakeDG(), n_pulses=5, amplitude=1.0)
    train = D.DG645PumpTrain(FakeDG(), n=3, width=50e-9, gap=10e-9, amplitude=1.0)
    assert train.length() == pytest.approx(170e-9)
    train.n(4)
    assert train.length() == pytest.approx(230e-9)


LIVE_ROOT = Path(os.environ["QQEA_LIVE_PACKAGES"]) if os.environ.get("QQEA_LIVE_PACKAGES") else None


@pytest.fixture(scope="module")
def live_dg645():
    if LIVE_ROOT is None or not (LIVE_ROOT / "DG645.py").exists():
        pytest.skip(f"live lab code not available ({LIVE_ROOT}); set QQEA_LIVE_PACKAGES")
    old_path, old_dwb = list(sys.path), sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(LIVE_ROOT))
    try:
        return importlib.import_module("DG645")
    finally:
        sys.path[:] = old_path
        sys.dont_write_bytecode = old_dwb


def test_same_commands_as_the_live_module(live_dg645):
    """With the lab's level limit and trims passed in, the qqea helpers send exactly the live module's commands."""
    lv = live_dg645
    lim = lv.MAX_SWITCH_DRIVE_V
    pairs = [
        (lambda dg: lv.configure_pump_gate(dg, start=4e-9, width=300e-9),
         lambda dg: D.configure_pump_gate(dg, start=4e-9, width=300e-9, amplitude=lim, max_amplitude=lim)),
        (lambda dg: lv.configure_pump_gate(dg, ("AB",), width=100e-9),
         lambda dg: D.configure_pump_gate(dg, ("AB",), width=100e-9, amplitude=lim, max_amplitude=lim)),
        (lambda dg: (lv.configure_pump_gate(dg), lv.DG645PumpWidth(dg).parameter(150e-9)),
         lambda dg: (D.configure_pump_gate(dg, amplitude=lim), D.DG645PumpWidth(dg, max_amplitude=lim).parameter(150e-9))),
    ]
    for n in (1, 2, 4):
        for dup in (False, True):
            kw = dict(n_pulses=n, width=200e-9, gap=40e-9, start=8e-9, duplicate_unused=dup)
            pairs.append((lambda dg, kw=kw: lv.configure_pump_train(dg, **kw),
                          lambda dg, kw=kw: D.configure_pump_train(dg, **kw, amplitude=lim, max_amplitude=lim,
                                                                   trims=lv.PULSE_TRIM_S)))
    for live_call, qq_call in pairs:
        a, b = FakeDG(), FakeDG()
        live_call(a)
        qq_call(b)
        assert a.log == b.log
