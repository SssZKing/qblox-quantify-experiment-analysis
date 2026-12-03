"""The e-f pulse calibration lives on the element (``rxy12``): per qubit, in the snapshot, explicit arguments first."""
import json
import math

import pytest

from qqea.schedules import single_qubit as sq
from qqea.schedules.elements import RXY12_DEFAULT_DURATION, Rxy12, TransmonElementEF, add_rxy12, element_rxy12


@pytest.fixture
def elements():
    from quantify_scheduler.device_under_test.transmon_element import BasicTransmonElement

    made = []

    def make(name, cls=BasicTransmonElement, **kw):
        el = cls(name, **kw)
        made.append(el)
        return el

    yield make
    for el in made:
        el.close()


def test_add_rxy12_defaults_idempotent_and_in_the_snapshot(elements):
    q = elements("qa")
    sub = add_rxy12(q)
    assert isinstance(sub, Rxy12) and q.rxy12 is sub
    assert math.isnan(sub.amp180()) and sub.duration() == RXY12_DEFAULT_DURATION and sub.motzoi() == 0.0
    assert add_rxy12(q, amp180=0.3, duration=160e-9) is sub
    assert (sub.amp180(), sub.duration()) == (0.3, 160e-9)
    snap = q.snapshot()["submodules"]["rxy12"]["parameters"]
    assert snap["amp180"]["value"] == 0.3 and snap["duration"]["value"] == 160e-9


def test_transmon_element_ef_constructor_and_serialization(elements):
    from quantify_scheduler.json_utils import SchedulerJSONDecoder, SchedulerJSONEncoder

    q = elements("qb", TransmonElementEF, rxy12={"amp180": 0.25, "duration": 300e-9})
    assert (q.rxy12.amp180(), q.rxy12.duration()) == (0.25, 300e-9)
    text = json.dumps(q, cls=SchedulerJSONEncoder)
    q.close()
    q2 = json.loads(text, cls=SchedulerJSONDecoder)
    try:
        assert isinstance(q2, TransmonElementEF) and (q2.rxy12.amp180(), q2.rxy12.duration()) == (0.25, 300e-9)
    finally:
        q2.close()


def test_e2f_pulse_explicit_then_element_then_error(elements):
    q = elements("qc")
    with pytest.raises(ValueError, match="e-f pulse amplitude of qc not set"):
        sq._e2f_pulse(q, None, None)                                   # no rxy12 at all
    assert sq._e2f_pulse(q, None, None, needed=False) == (None, RXY12_DEFAULT_DURATION)
    add_rxy12(q)
    with pytest.raises(ValueError):
        sq._e2f_pulse(q, None, None)                                   # rxy12 present, amp180 not calibrated (NaN)
    q.rxy12.amp180(0.3); q.rxy12.duration(160e-9)
    assert sq._e2f_pulse(q, None, None) == (0.3, 160e-9)               # from the element
    assert sq._e2f_pulse(q, 0.25, None) == (0.25, 160e-9)              # explicit amplitude wins
    assert sq._e2f_pulse(q, None, 400e-9) == (0.3, 400e-9)             # explicit duration wins
    assert sq._e2f_pulse("qc", None, None) == (0.3, 160e-9)            # an element name is looked up
    assert element_rxy12("no_such_element") is None


def test_each_qubit_plays_its_own_e_f_pulse(elements):
    """Two elements with different rxy12 calibrations: the readout-calibration schedule with state 2 uses each one's."""
    amps = {}
    for name, amp, dur in (("qd1", 0.21, 120e-9), ("qd2", 0.33, 80e-9)):
        q = elements(name)
        add_rxy12(q, amp180=amp, duration=dur)
        sched = sq.readout_calibration_sched(q, prepared_states=[0, 1, 2])
        ef = [p for op in sched.operations.values() for p in op.data.get("pulse_info", []) if p.get("port") == f"{name}:fs"]
        assert ef, "no e-f pulse in the schedule"
        amps[name] = {(p["G_amp"], p["duration"]) for p in ef}
    assert amps == {"qd1": {(0.21, 120e-9)}, "qd2": {(0.33, 80e-9)}}
