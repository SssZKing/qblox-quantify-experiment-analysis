"""Two-qubit XEB schedules with the same timing as the tomography builders.

Per circuit: ``Reset`` on both qubits, ``ResetClockPhase`` on both drive clocks, then for every layer an operation buffer
(``MIN_TIME_BETWEEN_OPERATIONS`` x 4 ns, the builders' ``operation_buffer_time``) and one ``Rxy(90, axis)`` pulse on EACH
qubit at the same time (the second qubit's pulse is referenced to the start of the first's), with the two-qubit slot
between consecutive layers: an idle of ``lead + slot`` (the gate's RF lands ``lead`` after the previous layer and lasts
``slot``). The joint thresholded readout follows the last layer directly, one acquisition index per circuit, single
shots (``BinMode.APPEND``): XEB needs the joint P00..P11, which averaged marginals lose.

With ``marker`` the slot also carries a marker pulse that triggers an external pump gate (e.g. a DG645 driving a fast
switch) exactly as the GST builder places it: ``lead - latency`` after the layer, ``width`` long. With the pump source
off this is the switch-only reference of the idle; with it on, use the GST acquisition path instead (it applies the
iSWAP phase corrections) and build its circuits with :func:`circuit_string`.

Circuits are the dicts of :func:`qqea.fitting.xeb.make_circuits`.
"""

from __future__ import annotations

from collections.abc import Sequence

from quantify_scheduler import Schedule
from quantify_scheduler.backends.qblox.constants import MIN_TIME_BETWEEN_OPERATIONS
from quantify_scheduler.enums import BinMode
from quantify_scheduler.operations import IdlePulse, MarkerPulse, Measure, Reset, ResetClockPhase, Rxy

from qqea.schedules import settings

AXIS = {"Gxpi2": 0.0, "Gypi2": 90.0, "Gxmpi2": 180.0, "Gympi2": 270.0}


def circuit_string(circuit, gate="Giswap"):
    """pyGSTi string of an XEB circuit for the GST acquisition path, e.g. ``[Gxpi2:0Gypi2:1]Giswap:0:1[Gympi2:0Gxpi2:1]@(0,1)``.

    Each single-qubit layer MUST be bracketed: an unbracketed ``Gxpi2:0Gypi2:1`` is two pyGSTi layers, which the GST
    builder completes with an explicit idle on the other qubit, so the second qubit's pulse would come one pulse slot
    after the first's (a longer cycle, and ZZ between the half layers that the XEB model does not contain). A depth-m
    circuit has 2m + 1 pyGSTi layers.
    """
    parts = []
    layers = circuit["layers"]
    for i, (ga, gb) in enumerate(layers):
        parts.append("[%s:0%s:1]" % (ga, gb))
        if i < len(layers) - 1:
            parts.append("%s:0:1" % gate)
    return "".join(parts) + "@(0,1)"


def xeb_schedule(circuits: Sequence[dict], qubits: Sequence[str], slot: float, *, lead: float | None = None,
                 buffer: float | None = None, marker: dict | None = None, repetitions: int = 1,
                 acq_protocol: str = "ThresholdedAcquisition", bin_mode=BinMode.APPEND, name: str = "XEB") -> Schedule:
    """Schedule of XEB circuits on two qubits with an idle (optionally marker-gated) two-qubit slot.

    Parameters
    ----------
    circuits
        XEB circuits (dicts with ``"layers"``); acquisition index = position in this list.
    qubits
        The two qubit names, line 0 first.
    slot
        Length of the two-qubit slot after the lead (s), e.g. the pump width of the gate it stands in for.
    lead
        Gap between a layer and the slot's RF (s); default ``settings.ISWAP_LEAD``, read at call time.
    buffer
        Gap before each single-qubit layer (s); default ``MIN_TIME_BETWEEN_OPERATIONS * 4 ns`` (the builders' value).
    marker
        ``{"port": ..., "latency": s, "width": s}`` to add one marker pulse per slot (external pump gate), or None.
    """
    qa, qb = qubits
    lead = settings.ISWAP_LEAD if lead is None else float(lead)
    buffer = MIN_TIME_BETWEEN_OPERATIONS * 4e-9 if buffer is None else float(buffer)
    sched = Schedule(name, repetitions=repetitions)
    for i, c in enumerate(circuits):
        reset = sched.add(Reset(qa, qb))
        for q in (qa, qb):
            sched.add(ResetClockPhase(clock=f"{q}.01"), ref_op=reset, ref_pt="end")
        last = reset
        layers = c["layers"]
        for j, (ga, gb) in enumerate(layers):
            a = sched.add(Rxy(90, AXIS[ga], qa), ref_op=last, ref_pt="end", rel_time=buffer)
            sched.add(Rxy(90, AXIS[gb], qb), ref_op=a, ref_pt="start")
            last = a
            if j < len(layers) - 1:
                if marker is not None:
                    sched.add(MarkerPulse(duration=float(marker["width"]), port=marker["port"]), ref_op=a, ref_pt="end",
                              rel_time=lead - float(marker["latency"]))
                last = sched.add(IdlePulse(duration=lead + slot), ref_op=a, ref_pt="end")
        sched.add(Measure(qa, qb, acq_index=i, acq_protocol=acq_protocol, bin_mode=bin_mode), ref_op=last, ref_pt="end")
    return sched


def cycle_time(pulse_duration: float, slot: float, *, lead: float | None = None, buffer: float | None = None) -> float:
    """Length of one XEB cycle (buffer + layer + lead + slot), e.g. for converting a per-cycle phase into a frequency."""
    lead = settings.ISWAP_LEAD if lead is None else float(lead)
    buffer = MIN_TIME_BETWEEN_OPERATIONS * 4e-9 if buffer is None else float(buffer)
    return buffer + pulse_duration + lead + slot
