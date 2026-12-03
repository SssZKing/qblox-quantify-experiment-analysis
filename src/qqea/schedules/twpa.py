"""TWPA pump triggering for readout.

The TWPA pump is gated by a marker on ``<qubit>:switch``. It has to be on before
the readout pulse reaches the TWPA, so the marker starts ``TWPA_RINGUP`` (plus
``TWPA_DELAY``) before the readout and stays on ``TWPA_TAIL`` after it::

    marker start    = readout start + TWPA_DELAY - TWPA_RINGUP
    marker duration = readout duration + TWPA_RINGUP + TWPA_TAIL

Builders with a pulse-level readout (readout pulse plus acquisition) add the marker
with :func:`add_twpa_marker`, so the timing lives in one place. :func:`measure_with_twpa`
(a ``Measure`` plus its hand-written marker) is kept for scripts.

The schedule builders that read out with a gate-level ``Measure`` (single-qubit, RB,
iSWAP, tomography, GST, the hardware runners) add a plain ``Measure`` followed by a
4 ns idle, and the marker comes from a device-compilation pass instead::

    from qqea.schedules.twpa import install_twpa_measure
    install_twpa_measure(quantum_device)          # once per QuantumDevice instance

The pass gives every plain ``Measure`` (and every inline active-reset readout) the same
marker the hand-written ones had; a schedule level that already contains a hand-written
marker on a ``qubit*:switch`` port is left alone, so both styles can be mixed.

Whether a qubit's readout pumps the TWPA is a per-qubit setting, the element
parameter ``twpa_pump``::

    from qqea.schedules.twpa import set_twpa_pump
    set_twpa_pump(qubit1, True)    # readouts of qubit1 trigger the pump
    set_twpa_pump(qubit2, False)   # qubit2 is read out without it

``set_twpa_pump`` adds the parameter to the element the first time, so it shows
up in every dataset snapshot. A qubit that never had it set pumps the TWPA, as
all readouts did before the setting existed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from qcodes.instrument import Instrument
from qcodes.parameters import ManualParameter
from qcodes.validators import Bool
from quantify_scheduler.backends.graph_compilation import SimpleNodeConfig
from quantify_scheduler.backends.qblox.operations.inline_q1asm import InlineQ1ASM
from quantify_scheduler.operations.control_flow_library import ControlFlowOperation
from quantify_scheduler.operations.gate_library import Measure
from quantify_scheduler.operations.pulse_library import MarkerPulse
from quantify_scheduler.schedules.schedule import ScheduleBase

if TYPE_CHECKING:
    from quantify_scheduler.schedules.schedule import Schedulable, Schedule

TWPA_DELAY = -36e-9
TWPA_RINGUP = 960e-9
TWPA_TAIL = 40e-9

__all__ = [
    "TWPA_DELAY",
    "TWPA_RINGUP",
    "TWPA_TAIL",
    "set_twpa_pump",
    "twpa_pump_enabled",
    "max_readout_duration",
    "add_twpa_marker",
    "measure_with_twpa",
    "add_twpa_markers",
    "install_twpa_measure",
    "uninstall_twpa_measure",
]


def set_twpa_pump(element, enabled: bool = True) -> None:
    """Set whether readouts of ``element`` trigger the TWPA pump.

    Adds a ``twpa_pump`` parameter to the element the first time it is called.
    """
    if "twpa_pump" not in element.parameters:
        element.add_parameter(
            "twpa_pump",
            parameter_class=ManualParameter,
            initial_value=True,
            vals=Bool(),
            docstring="Whether readouts of this element trigger the TWPA pump "
            "(marker on <element>:switch). See qqea.schedules.twpa.",
        )
    element.twpa_pump(enabled)


def twpa_pump_enabled(qubit) -> bool:
    """Whether readouts of ``qubit`` (an element or its name) trigger the TWPA pump.

    True unless the element's ``twpa_pump`` parameter is set to False. A name with
    no element behind it (e.g. a bare port prefix) also counts as pumped.
    """
    if isinstance(qubit, str):
        try:
            qubit = Instrument.find_instrument(qubit)
        except KeyError:
            return True
    param = qubit.parameters.get("twpa_pump")
    return True if param is None else bool(param())


def max_readout_duration(qubits) -> float:
    """Longest ``measure.pulse_duration()`` of one element or an iterable of them."""
    if hasattr(qubits, "name"):
        qubits = [qubits]
    return max(qubit.measure.pulse_duration() for qubit in qubits)


def add_twpa_marker(
    schedule: Schedule,
    ref_op: Schedulable,
    switch_port: str,
    readout_duration: float,
    *,
    delay: float | None = None,
    ref_pt: str = "start",
    label: str | None = None,
) -> Schedulable:
    """Add the TWPA pump marker for a readout that starts at ``ref_op``.

    Parameters
    ----------
    schedule
        Schedule to add the marker to.
    ref_op
        The readout (``Measure``, readout pulse or acquisition) the pump covers.
    switch_port
        Marker port of the TWPA switch, e.g. ``"qubit1:switch"``.
    readout_duration
        Length of the readout the pump has to cover, in seconds.
    delay
        Pump delay in seconds. Defaults to ``TWPA_DELAY``.
    ref_pt
        Point of ``ref_op`` the readout starts at (default ``"start"``).
    label
        Optional label of the marker.

    Returns
    -------
    Schedulable or None
        The marker, or None if the element behind ``switch_port`` has its TWPA
        pump turned off (:func:`set_twpa_pump`).
    """
    if not twpa_pump_enabled(switch_port.split(":")[0]):
        return None
    if delay is None:
        delay = TWPA_DELAY
    return schedule.add(
        MarkerPulse(
            duration=readout_duration + TWPA_RINGUP + TWPA_TAIL,
            port=switch_port,
        ),
        ref_op=ref_op,
        ref_pt=ref_pt,
        rel_time=delay - TWPA_RINGUP,
        label=label,
    )


def measure_with_twpa(
    schedule: Schedule,
    *qubits: str,
    readout_duration: float,
    rel_time: float = 0,
    ref_op: Schedulable | str | None = None,
    ref_pt: str | None = None,
    label: str | None = None,
    marker_label: str | None = None,
    **measure_kwargs,
) -> Schedulable:
    """Add ``Measure(*qubits, **measure_kwargs)`` and the TWPA pump marker for it.

    The marker goes on the ``<qubit>:switch`` port of the first measured qubit whose
    TWPA pump is on (:func:`set_twpa_pump`); with none on, no marker is added. It is
    added right after the ``Measure``, so the next operation added without a
    ``ref_op`` follows the marker, as the hand-written blocks this replaces did.

    Parameters
    ----------
    schedule
        Schedule to add the readout to.
    *qubits
        Element names to measure. Multiplexed readout passes several.
    readout_duration
        Readout length the pump covers, normally :func:`max_readout_duration` of the
        measured elements.
    rel_time, ref_op, ref_pt, label
        Passed to ``schedule.add`` for the ``Measure``.
    marker_label
        Optional label of the marker.
    **measure_kwargs
        Passed to ``Measure`` (``acq_index``, ``acq_protocol``, ``bin_mode``, ...).

    Returns
    -------
    Schedulable
        The ``Measure``.
    """
    ro_pulse = schedule.add(
        Measure(*qubits, **measure_kwargs),
        rel_time=rel_time,
        ref_op=ref_op,
        ref_pt=ref_pt,
        label=label,
    )
    pumped = [q for q in qubits if twpa_pump_enabled(q)]
    if pumped:
        add_twpa_marker(
            schedule, ro_pulse, pumped[0] + ":switch", readout_duration, label=marker_label
        )
    return ro_pulse


# ---------------------------------------------------------------------------------------------------------------------
# TWPA marker for every readout, added at compile time
#
# The TWPA pump (HP 83732B) is gated by a Qblox marker in pulsed (PULM EXT) mode. Instead of every schedule adding its own
# ``MarkerPulse`` next to each readout, ``install_twpa_measure(quantum_device)`` adds a device-compilation pass that does it
# for every plain quantify ``Measure`` (and every inline active-reset readout of ``qqea.schedules.active_reset``):
#
# * one marker per readout operation, on ``<qubit>:switch`` of the operation's qubit with the longest readout pulse
#   (first qubit on a tie); both qubits' switch ports drive the same digital output of the readout module, and the
#   sequencer markers are OR-ed onto that output, so overlapping markers of different qubits (e.g. staggered readouts)
#   simply combine;
# * the timing of the hand-written markers it replaces (a per-Measure ``pulse_duration`` override is followed): start
#   ``TWPA_DELAY - TWPA_RINGUP`` before the readout tone (-0.996 us), length ``pulse_duration + TWPA_RINGUP + TWPA_TAIL``
#   (1 us longer than the tone with the default constants);
# * a schedule level that already contains a hand-written marker on a ``qubit*:switch`` port is left alone (legacy
#   schedules keep working unchanged while they are migrated); a single ``Measure`` can opt out with
#   ``op.data["gate_info"]["twpa_marker"] = False``; an element whose ``twpa_pump`` parameter is False
#   (:func:`set_twpa_pump`) gets no marker.
#
# The pass is installed on the QuantumDevice instance (its ``generate_device_config`` is wrapped), so it has to be
# installed again after a kernel restart or after re-creating ``quantum_device``. ``install_twpa_measure(qd,
# enabled=False)`` or ``uninstall_twpa_measure(qd)`` turns it off (e.g. with the pump in CW mode the markers are harmless
# but not needed).
# ---------------------------------------------------------------------------------------------------------------------
PASS_NAME = "twpa_markers"
INLINE_READOUT_TAG = "SAR_SCRATCH_ACQ"        # tag of the inline readout program (active_reset.SCRATCH_TAG)
# A hand-written TWPA marker is a MarkerPulse on a port that starts with this and ends with ":switch" (the iSWAP pump
# marker on snail:switch is not one).
TWPA_SWITCH_PORT_PREFIX = "qubit"


def _is_twpa_marker(op) -> bool:
    if not isinstance(op, MarkerPulse):
        return False
    port = op.data["pulse_info"][0].get("port", "") if op.data.get("pulse_info") else ""
    return port.startswith(TWPA_SWITCH_PORT_PREFIX) and port.endswith(":switch")


def _readout_of(op, durations: dict):
    """(qubit, tone duration) of a readout operation that should get a marker, else None."""
    if isinstance(op, Measure):
        if op.data["gate_info"].get("twpa_marker", True) is False:
            return None
        names = [getattr(q, "name", q) for q in op.data["gate_info"]["device_elements"]]   # element objects -> names
        qubits = [q for q in names if q in durations]
        if not qubits:
            return None
        q = max(qubits, key=lambda name: durations[name])          # max() keeps the first on a tie
        # a per-operation override (e.g. Measure(q, pulse_duration=length) in the readout-length sweep) wins
        override = (op.data["gate_info"].get("device_overrides") or {}).get("pulse_duration")
        return q, float(override) if override is not None else durations[q]
    if isinstance(op, InlineQ1ASM):
        port = op.port or ""
        if INLINE_READOUT_TAG in op.program and port.endswith(":res"):
            q = port[: -len(":res")]
            if q in durations:
                return q, durations[q]
    return None


def _add_markers(sched: ScheduleBase, durations: dict) -> int:
    """Add the markers to one schedule level and recurse into sub-schedules and control-flow bodies."""
    n = 0
    for op in list(sched.operations.values()):
        if isinstance(op, ScheduleBase):
            n += _add_markers(op, durations)
        elif isinstance(op, ControlFlowOperation) and isinstance(op.body, ScheduleBase):
            n += _add_markers(op.body, durations)
    if any(_is_twpa_marker(op) for op in sched.operations.values()):
        return n                                                     # legacy schedule with its own markers
    for label, schedulable in list(sched.schedulables.items()):
        op = sched.operations[schedulable["operation_id"]]
        ro = _readout_of(op, durations)
        if ro is None:
            continue
        q, tone = ro
        sched.add(MarkerPulse(duration=tone + TWPA_RINGUP + TWPA_TAIL, port=f"{q}:switch"),
                  ref_op=schedulable, ref_pt="start", rel_time=TWPA_DELAY - TWPA_RINGUP, label=f"{label} TWPA")
        n += 1
    return n


def add_twpa_markers(schedule: ScheduleBase, config=None) -> ScheduleBase:
    """Compilation pass: add the TWPA marker to every readout (see the comment above)."""
    dev = config.device_compilation_config if config is not None and hasattr(config, "device_compilation_config") else config
    durations = {}
    for name, ops in (dev.elements.items() if dev is not None else []):
        if "measure" in ops and twpa_pump_enabled(name):
            durations[name] = float(ops["measure"].factory_kwargs["pulse_duration"])
    _add_markers(schedule, durations)
    return schedule


def install_twpa_measure(quantum_device, enabled: bool = True) -> None:
    """Wrap ``quantum_device.generate_device_config`` so every compilation runs ``add_twpa_markers`` first."""
    qd = quantum_device
    if not hasattr(qd, "_twpa_orig_generate_device_config"):
        qd._twpa_orig_generate_device_config = qd.generate_device_config
    orig = qd._twpa_orig_generate_device_config

    def generate_device_config():
        cfg = orig()
        if enabled and not any(p.name == PASS_NAME for p in cfg.compilation_passes):
            cfg.compilation_passes = [SimpleNodeConfig(name=PASS_NAME, compilation_func=add_twpa_markers)] + list(cfg.compilation_passes)
        return cfg

    qd.generate_device_config = generate_device_config
    print("TWPA marker pass %s on %s" % ("installed" if enabled else "disabled", qd.name))


def uninstall_twpa_measure(quantum_device) -> None:
    """Undo :func:`install_twpa_measure` on ``quantum_device``."""
    if hasattr(quantum_device, "_twpa_orig_generate_device_config"):
        quantum_device.generate_device_config = quantum_device._twpa_orig_generate_device_config
    print("TWPA marker pass removed from %s" % quantum_device.name)
