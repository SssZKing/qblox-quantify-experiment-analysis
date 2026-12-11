"""XEB schedule structure (no compilation, no device): operation counts, simultaneous layers, slot and marker placement."""

from __future__ import annotations

from collections import Counter

import pytest

pytest.importorskip("quantify_scheduler")

from qqea.fitting.xeb import make_circuits  # noqa: E402
from qqea.schedules.xeb import cycle_time, xeb_schedule  # noqa: E402


def _ops(sched):
    out = []
    for key, s in sched.schedulables.items():
        op = sched.operations[s["operation_id"]]
        out.append((key, type(op).__name__, op, s["timing_constraints"]))
    return out


@pytest.mark.parametrize("marker", [None, {"port": "snail:switch", "latency": 128e-9, "width": 244e-9}])
def test_operation_counts(marker):
    circs = make_circuits([1, 3], 2, seed=4)
    sched = xeb_schedule(circs, ("q0", "q1"), 244e-9, lead=16e-9, buffer=16e-9, marker=marker, repetitions=10)
    n = Counter(name for _, name, _, _ in _ops(sched))
    slots = sum(c["m"] for c in circs)
    assert n["Reset"] == len(circs) and n["ResetClockPhase"] == 2 * len(circs) and n["Measure"] == len(circs)
    assert n["Rxy"] == 2 * sum(c["m"] + 1 for c in circs)
    assert n["IdlePulse"] == slots
    assert n["MarkerPulse"] == (slots if marker else 0)
    assert sched.repetitions == 10


def test_layers_are_simultaneous_and_slots_follow_the_layer():
    circs = make_circuits([2], 1, seed=7)
    sched = xeb_schedule(circs, ("q0", "q1"), 244e-9, lead=16e-9, buffer=16e-9,
                         marker={"port": "snail:switch", "latency": 128e-9, "width": 244e-9})
    ops = _ops(sched)
    by_key = {k: (name, op, tc) for k, name, op, tc in ops}
    for key, name, op, tc in ops:
        ref = tc[0].get("ref_schedulable") if tc else None
        if name == "Rxy" and ref is not None and by_key[ref][0] == "Rxy":
            assert tc[0]["ref_pt"] == "start" and tc[0]["rel_time"] == 0       # second qubit starts with the first
        if name == "IdlePulse":
            assert by_key[ref][0] == "Rxy" and tc[0]["ref_pt"] == "end"
            assert op.data["pulse_info"][0]["duration"] == pytest.approx(260e-9)
        if name == "MarkerPulse":
            assert tc[0]["rel_time"] == pytest.approx(16e-9 - 128e-9)          # lead - latency after the layer, as in GST


def test_cycle_time():
    assert cycle_time(100e-9, 244e-9, lead=16e-9, buffer=16e-9) == pytest.approx(376e-9)
