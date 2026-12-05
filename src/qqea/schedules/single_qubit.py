"""Single-qubit, readout, spectroscopy, e-f and SNAIL / pump schedule builders.

TWPA pump marker: builders that read out with a gate-level ``Measure`` add only the ``Measure`` (and a 4 ns idle after
it); the marker of every such readout comes from the device-compilation pass of
:func:`qqea.schedules.twpa.install_twpa_measure`, installed once per ``QuantumDevice`` instance (it also follows each
element's ``twpa_pump`` setting). Without the pass these readouts do not gate the pump. Builders with a pulse-level
readout (readout pulse plus acquisition: the time-of-flight, spectroscopy, cavity, IQ and raw-trace builders) add
their marker themselves; the pass leaves a schedule level that already has one alone.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, List, Literal, Optional, Union

import numpy as np
from quantify_scheduler.backends.graph_compilation import SerialCompiler
from quantify_scheduler.enums import BinMode
from quantify_scheduler.operations.acquisition_library import (
    SSBIntegrationComplex,
    Trace,
)
from quantify_scheduler.operations.gate_library import X90, Measure, Reset, Rxy, X
from quantify_scheduler.operations.pulse_library import (
    DRAGPulse,
    IdlePulse,
    MarkerPulse,
    ResetClockPhase,
    SetClockFrequency,
    SquarePulse,
    VoltageOffset,
)
from quantify_scheduler.resources import ClockResource
from quantify_scheduler.schedules.schedule import Schedule

from qqea.schedules import settings
from qqea.schedules.active_reset import add_active_reset
from qqea.schedules.elements import RXY12_DEFAULT_DURATION, element_rxy12
from qqea.schedules.twpa import (
    TWPA_DELAY,
    TWPA_RINGUP,
    TWPA_TAIL,
    add_twpa_marker,
)

if TYPE_CHECKING:
    from collections.abc import Iterable

    from qcodes.instrument import Instrument
    from quantify_scheduler.device_under_test.quantum_device import QuantumDevice
    from quantify_scheduler.device_under_test.transmon_element import (
        BasicTransmonElement,
    )
    from quantify_scheduler.instrument_coordinator import InstrumentCoordinator

STARK_LEAD = 10e-6  # Stark tone turns on this long before the end of Reset

def _e2f_pulse(qubit, amp: float | None, duration: float | None, needed: bool = True) -> tuple[float | None, float]:
    """e-f Gaussian pulse amplitude and duration of ``qubit`` (an element or its name).

    An explicit ``amp`` / ``duration`` wins; otherwise the element's ``rxy12`` submodule
    (:mod:`qqea.schedules.elements`) gives them; the duration falls back to ``RXY12_DEFAULT_DURATION``. Raises if no
    amplitude is set and the schedule plays the e-f pulse (``needed``); a schedule without it gets ``None``.
    """
    sub = element_rxy12(qubit)
    if amp is None and sub is not None and math.isfinite(sub.amp180()):
        amp = sub.amp180()
    if duration is None:
        duration = sub.duration() if sub is not None else RXY12_DEFAULT_DURATION
    if amp is None and needed:
        name = getattr(qubit, "name", qubit)
        raise ValueError(f"e-f pulse amplitude of {name} not set: pass e2f_amp=... or set {name}.rxy12.amp180 "
                         "(qqea.schedules.elements.add_rxy12)")
    return amp, duration


def _broadcast_amp_duration(amp, duration) -> tuple[np.ndarray, np.ndarray]:
    """Return ``amp`` and ``duration`` as equal-length arrays.

    Either both have the same length, or one of them is a single value that is
    repeated to the length of the other.
    """
    amps = np.asarray(amp)
    amps = amps.reshape(amps.shape or (1,))
    durations = np.asarray(duration)
    durations = durations.reshape(durations.shape or (1,))

    if len(amps) == 1:
        amps = np.ones(np.shape(durations)) * amps
    elif len(durations) == 1:
        durations = np.ones(np.shape(amps)) * durations
    elif len(durations) != len(amps):
        raise ValueError(
            f"Shapes of amplitude ({amps.shape}) and "
            f"duration ({durations.shape}) are incompatible."
        )
    return amps, durations


def time_of_flight_calibration(
    port: str,
    clock: str,
    pulse_duration: float,
    pulse_amp: float,
    acq_duration: float,
    time_of_flight: float,
    repetitions: int = 1,
    TWPA_delay: float=0,
    pulse_type: Literal[
        "Square", "DRAG"
    ] = "Square",
) -> Schedule:

    schedule = Schedule("Time of flight")
    schedule.add(IdlePulse(duration=1e-6))

    if pulse_type=="Square":
        spec_pulse = schedule.add(
            SquarePulse(
                duration=pulse_duration,
                amp=pulse_amp,
                port=port,
                clock=clock,
            ),
        )
    elif pulse_type=="DRAG":
        spec_pulse = schedule.add(
            DRAGPulse(
                G_amp=pulse_amp,
                D_amp=0,
                duration=pulse_duration,
                phase=0,
                port=port,
                clock=clock,
            ),
        )
        
    schedule.add(
        Trace(
            duration=acq_duration,
            port=port,
            clock=clock,
            acq_channel=0,
            acq_index=0,
        ),
        ref_pt="start",
        rel_time=time_of_flight
    )

    add_twpa_marker(schedule, spec_pulse, port[:-3] + "switch", pulse_duration, delay=TWPA_delay)

    schedule.add(IdlePulse(duration=4e-9))

    return schedule

def sweep_optimal_TWPA(
    TWPA_pump,
    TWPA_freq: float,
    TWPA_power: float,
    pulse_amp: float,
    pulse_duration: float,
    frequencies: np.ndarray,
    acquisition_delay: float,
    integration_time: float,
    port: str,
    clock: str,
    init_duration: float = 10e-6,
    repetitions: int = 1,
    port_out: Optional[str] = None,
) -> Schedule:
    
    schedule = Schedule("Sweep power and frequency for TWPA", repetitions)
    schedule.add_resource(ClockResource(name=clock, freq=frequencies.flat[0]))

    if port_out is None:
        port_out = port

    TWPA_pump.frequency(TWPA_freq)
    TWPA_pump.power(TWPA_power)
    
    for i, freq in enumerate(frequencies):
        schedule.add(IdlePulse(duration=init_duration), label=f"buffer {i}")

        schedule.add(
            SetClockFrequency(clock=clock, clock_freq_new=freq),
            label=f"set_freq {i} ({clock} {freq:e} Hz)",
        )

        spec_pulse = schedule.add(
            SquarePulse(
                duration=pulse_duration,
                amp=pulse_amp,
                port=port_out,
                clock=clock,
            ),
            label=f"spec_pulse {i})",
        )

        schedule.add(
            SSBIntegrationComplex(
                duration=integration_time,
                port=port,
                clock=clock,
                acq_index=i,
                acq_channel=0,
                bin_mode=BinMode.AVERAGE,
            ),
            ref_op=spec_pulse,
            ref_pt="start",
            rel_time=acquisition_delay,
            label=f"acquisition {i})",
        )

        add_twpa_marker(
            schedule,
            spec_pulse,
            port[:-3] + "switch",
            integration_time,
            label=f"TWPA_mark {i})",
        )

        schedule.add(IdlePulse(duration=4e-9), label=f"end {i}")
        
    return schedule

def heterodyne_spec_sched_nco(
    pulse_amp: float,
    pulse_duration: float,
    frequencies: np.ndarray,
    acquisition_delay: float,
    integration_time: float,
    port: str,
    clock: str,
    init_duration: float = 10e-6,
    repetitions: int = 1,
    port_out: Optional[str] = None,
) -> Schedule:
    
    schedule = Schedule("Fast heterodyne spectroscopy (NCO sweep)(TWPA)", repetitions)
    schedule.add_resource(ClockResource(name=clock, freq=frequencies.flat[0]))

    if port_out is None:
        port_out = port

    for i, freq in enumerate(frequencies):
        schedule.add(IdlePulse(duration=init_duration), label=f"buffer {i}")

        schedule.add(
            SetClockFrequency(clock=clock, clock_freq_new=freq),
            label=f"set_freq {i} ({clock} {freq:e} Hz)",
        )
        
        spec_pulse = schedule.add(
            SquarePulse(
                duration=pulse_duration,
                amp=pulse_amp,
                port=port_out,
                clock=clock,
            ),
            label=f"spec_pulse {i})",
        )

        schedule.add(
            SSBIntegrationComplex(
                duration=integration_time,
                port=port,
                clock=clock,
                acq_index=i,
                acq_channel=0,
                bin_mode=BinMode.AVERAGE,
            ),
            ref_op=spec_pulse,
            ref_pt="start",
            rel_time=acquisition_delay,
            label=f"acquisition {i})",
        )

        add_twpa_marker(
            schedule,
            spec_pulse,
            port[:-3] + "switch",
            integration_time,
            label=f"TWPA_mark {i})",
        )

        schedule.add(IdlePulse(duration=4e-9), label=f"end {i}")
        
    return schedule

def multiplexed_heterodyne_spec_sched_nco(
    pulse_amp: float,
    pulse_duration: float,
    frequencies_qubit1: np.ndarray,
    frequencies_qubit2: np.ndarray,
    frequencies_idx: np.ndarray,
    acquisition_delay: float,
    integration_time: float,
    ports,
    clocks,
    init_duration: float = 10e-6,
    repetitions: int = 1,
    port_out: Optional[str] = None,
) -> Schedule:
    
    schedule = Schedule("Multiplexed heterodyne spectroscopy (NCO sweep)(TWPA)", repetitions)

    if port_out is None:
            port_out = ports
        
    for acq_channel, clock in enumerate(clocks):
        if acq_channel == 0:
            frequencies = frequencies_qubit1
        if acq_channel == 1:
            frequencies = frequencies_qubit2

        schedule.add_resource(ClockResource(name=clock, freq=frequencies.flat[0]))

    for i, idx in enumerate(frequencies_idx):
        prep = schedule.add(IdlePulse(duration=init_duration))

        for acq_channel, _ in enumerate(clocks):
            if acq_channel == 0:
                frequencies = frequencies_qubit1
            if acq_channel == 1:
                frequencies = frequencies_qubit2

            schedule.add(
                SetClockFrequency(clock=clocks[acq_channel], clock_freq_new=frequencies[idx]),
                ref_op=prep,
                ref_pt="end",
                rel_time=-100e-9
            )

            spec_pulse = schedule.add(
                SquarePulse(
                    duration=pulse_duration,
                    amp=pulse_amp,
                    port=port_out[acq_channel],
                    clock=clocks[acq_channel],
                ),
                ref_op=prep,
                ref_pt="end",
            )

            schedule.add(
                SSBIntegrationComplex(
                    duration=integration_time,
                    port=ports[acq_channel],
                    clock=clocks[acq_channel],
                    acq_index=i,
                    acq_channel=acq_channel,
                    bin_mode=BinMode.AVERAGE,
                ),
                ref_op=prep,
                ref_pt="end",
                rel_time=acquisition_delay,
            )

            if acq_channel == 0:
                add_twpa_marker(schedule, spec_pulse, ports[0][:-3] + "switch", integration_time)
    
                schedule.add(IdlePulse(duration=4e-9))
        
    return schedule

def two_tone_spec_sched_nco(
    spec_pulse_amp: float,
    spec_pulse_duration: float,
    spec_pulse_port: str,
    spec_pulse_clock: str,
    spec_pulse_frequencies: np.ndarray,
    ro_pulse_amp: float,
    ro_pulse_duration: float,
    ro_pulse_delay: float,
    ro_pulse_port: str,
    ro_pulse_clock: str,
    ro_pulse_frequency: float,
    ro_acquisition_delay: float,
    ro_integration_time: float,
    init_duration: float,
    repetitions: int = 1,
) -> Schedule:
    
    schedule = Schedule("Fast two-tone spectroscopy (NCO sweep)(TWPA)", repetitions)
    schedule.add_resources(
        [
            ClockResource(name=spec_pulse_clock, freq=spec_pulse_frequencies.flat[0]),
            ClockResource(name=ro_pulse_clock, freq=ro_pulse_frequency),
        ]
    )

    for i, spec_pulse_freq in enumerate(spec_pulse_frequencies):
        schedule.add(IdlePulse(duration=init_duration), label=f"buffer {i}")

        schedule.add(
            SetClockFrequency(clock=spec_pulse_clock, clock_freq_new=spec_pulse_freq),
            label=f"set_freq {i} ({spec_pulse_clock} {spec_pulse_freq:e} Hz)",
        )

        spec_pulse = schedule.add(
            SquarePulse(
                duration=spec_pulse_duration,
                amp=spec_pulse_amp,
                port=spec_pulse_port,
                clock=spec_pulse_clock,
            ),
            label=f"spec_pulse {i}",
        )
        
        ro_pulse = schedule.add(
            SquarePulse(
                duration=ro_pulse_duration,
                amp=ro_pulse_amp,
                port=ro_pulse_port,
                clock=ro_pulse_clock,
            ),
            ref_op=spec_pulse,
            ref_pt="end",
            rel_time=ro_pulse_delay,
            label=f"readout_pulse {i}",
        )

        schedule.add(
            SSBIntegrationComplex(
                duration=ro_integration_time,
                port=ro_pulse_port,
                clock=ro_pulse_clock,
                acq_index=i,
                acq_channel=0,
                bin_mode=BinMode.AVERAGE,
            ),
            ref_op=ro_pulse,
            ref_pt="start",
            rel_time=ro_acquisition_delay,
            label=f"acquisition {i}",
        )

        add_twpa_marker(
            schedule,
            ro_pulse,
            ro_pulse_port[:-3] + "switch",
            ro_integration_time,
            label=f"TWPA_mark {i})",
        )

        schedule.add(IdlePulse(duration=4e-9), label=f"end {i}")

    return schedule

def multiplexed_two_tone_spec_sched_nco(
    qubits: list[BasicTransmonElement],
    pulse_amp: float,
    pulse_duration: float,
    frequencies_qubit1: np.ndarray,
    frequencies_qubit2: np.ndarray,
    frequencies_idx: np.ndarray,
    ro_pulse_delay: float,
    init_duration: float = 300e-6,
    repetitions: int = 1,
) -> Schedule:

    acquisition_delay = qubits[0].measure.acq_delay()
    qubits = [qubit.name for qubit in qubits]
    spec_ports = [f"{qubit}:mw" for qubit in qubits]
    spec_clocks = [f"{qubit}.01" for qubit in qubits]
    ro_ports = [f"{qubit}:res" for qubit in qubits]
    ro_clocks = [f"{qubit}.ro" for qubit in qubits]
    
    schedule = Schedule("Multiplexed qubit spectroscopy (TWPA)", repetitions)
        
    for acq_channel, spec_clock in enumerate(spec_clocks):
        if acq_channel == 0:
            frequencies = frequencies_qubit1
        if acq_channel == 1:
            frequencies = frequencies_qubit2
            
        schedule.add_resource(ClockResource(name=spec_clock, freq=frequencies.flat[0]))

    for i, idx in enumerate(frequencies_idx):
        prep = schedule.add(IdlePulse(duration=init_duration))

        for acq_channel, _ in enumerate(spec_clocks):
            if acq_channel == 0:
                frequencies = frequencies_qubit1
            if acq_channel == 1:
                frequencies = frequencies_qubit2

            schedule.add(
                SetClockFrequency(clock=spec_clocks[acq_channel], clock_freq_new=frequencies[idx]),
                ref_op=prep,
                ref_pt="end",
                rel_time=-100e-9
            )

            spec_pulse = schedule.add(
                SquarePulse(
                    duration=pulse_duration,
                    amp=pulse_amp,
                    port=spec_ports[acq_channel],
                    clock=spec_clocks[acq_channel],
                ),
                ref_op=prep,
                ref_pt="end",
            )

            ro_pulse = schedule.add(
                Measure(
                    qubits[acq_channel], 
                    acq_index=i, 
                    acq_channel=acq_channel,
                ),
                ref_op=spec_pulse,
                ref_pt="end",
                rel_time=ro_pulse_delay,
            )

            if acq_channel == 0:
                schedule.add(IdlePulse(duration=4e-9), ref_op=ro_pulse, ref_pt="end")  # TWPA marker: compile pass
    
                schedule.add(IdlePulse(duration=4e-9))
        
    return schedule

def rabi_sched(
    pulse_amp: Union[np.ndarray, float],
    pulse_duration: Union[np.ndarray, float],
    frequency: float,
    qubit: BasicTransmonElement,
    port: str = None,
    clock: str = None,
    repetitions: int = 1,
) -> Schedule:

    qubit = qubit.name
    
    amps, durations = _broadcast_amp_duration(pulse_amp, pulse_duration)

    if port is None:
        port = f"{qubit}:mw"
    if clock is None:
        clock = f"{qubit}.01"

    schedule = Schedule("Rabi(TWPA)", repetitions)
    schedule.add_resource(ClockResource(name=clock, freq=frequency))

    for i, (amp, duration) in enumerate(zip(amps, durations)):
        schedule.add(Reset(qubit), label=f"Reset {i}")
        DRAG = schedule.add(
            DRAGPulse(
                duration=duration,
                G_amp=amp,
                D_amp=0,
                port=port,
                clock=clock,
                phase=0,
                # sigma=duration/4,
            ),
            label=f"Rabi_pulse {i}",
        )

        # N.B. acq_channel is not specified
        ro_pulse = schedule.add(Measure(qubit, acq_index=i), label=f"Measurement {i}")
        schedule.add(IdlePulse(duration=4e-9), ref_op=ro_pulse, ref_pt="end")  # TWPA marker: compile pass

        schedule.add(IdlePulse(duration=4e-9), label=f"end {i}")

    return schedule

def rabi_amplification(
    pulse_amp: Union[np.ndarray, float],
    pulse_duration: Union[np.ndarray, float],
    pi_number: np.ndarray,
    frequency: float,
    qubit: BasicTransmonElement,
    port: str = None,
    clock: str = None,
    repetitions: int = 1,
) -> Schedule:

    qubit = qubit.name
    
    amps, durations = _broadcast_amp_duration(pulse_amp, pulse_duration)

    if port is None:
        port = f"{qubit}:mw"
    if clock is None:
        clock = f"{qubit}.01"

    schedule = Schedule("Rabi Error Amplification(TWPA)", repetitions)
    schedule.add_resource(ClockResource(name=clock, freq=frequency))

    for i, (amp, duration) in enumerate(zip(amps, durations)):
        schedule.add(Reset(qubit), label=f"Reset {i}")
        for n in range(pi_number):
            DRAG = schedule.add(
                DRAGPulse(
                    duration=duration,
                    G_amp=amp,
                    D_amp=0,
                    port=port,
                    clock=clock,
                    phase=0,
                    # sigma=duration/4,
                ),
                # label=f"Rabi_pulse {i*n}",
            )

        # N.B. acq_channel is not specified
        ro_pulse = schedule.add(Measure(qubit, acq_index=i), label=f"Measurement {i}")
        schedule.add(IdlePulse(duration=4e-9), ref_op=ro_pulse, ref_pt="end")  # TWPA marker: compile pass

        schedule.add(IdlePulse(duration=4e-9), label=f"end {i}")

    return schedule

def ramsey_sched(
    times: Union[np.ndarray, float],
    qubit: BasicTransmonElement,
    artificial_detuning: float = 0,
    acq_protocol: Literal[
        "SSBIntegrationComplex", "ThresholdedAcquisition", "NumericalSeparatedWeightedIntegration"
    ] = "SSBIntegrationComplex",
    repetitions: int = 1,
) -> Schedule:

    qubit = qubit.name
    
    # ensure times is an iterable when passing floats.
    times = np.asarray(times)
    times = times.reshape(times.shape or (1,))

    schedule = Schedule("Ramsey(TWPA)", repetitions)

    if isinstance(times, float):
        times = [times]

    for i, tau in enumerate(times):
        schedule.add(Reset(qubit), label=f"Reset {i}")
        x90 = schedule.add(X90(qubit))

        # schedule.add(MarkerPulse(
        #         duration=tau,
        #         port="snail:switch",
        #     ), ref_op=x90, ref_pt="end", rel_time=-60e-9)

        # the phase of the second pi/2 phase progresses to propagate
        # recovery_phase = np.rad2deg(2 * np.pi * artificial_detuning * tau)
        # schedule.add(
        #     Rxy(theta=90, phi=recovery_phase, qubit=qubit), ref_op=x90, ref_pt="end", rel_time=tau
        # )

        # the phase of the second pi/2 phase progresses to propagate
        recovery_phase = np.rad2deg(2 * np.pi * artificial_detuning * tau)
        schedule.add(
            Rxy(theta=90, phi=recovery_phase, qubit=qubit), ref_pt="start", rel_time=tau
        )
        ro_pulse = schedule.add(Measure(qubit, acq_index=i, acq_protocol=acq_protocol), label=f"Measurement {i}")
        schedule.add(IdlePulse(duration=4e-9), ref_op=ro_pulse, ref_pt="end")  # TWPA marker: compile pass

        schedule.add(IdlePulse(duration=4e-9), label=f"end {i}")

    return schedule

def add_stark_tone(
    schedule: Schedule,
    qubit: str,
    reset_op,
    ro_op,
    stark_amp: float,
    stark_freq: float,
    label: Optional[str] = None,
) -> None:
    """Add a constant Stark tone from ``STARK_LEAD`` before the end of ``reset_op``
    until the end of ``ro_op``.

    The tone is a sequencer offset on ``<qubit>:mw`` with clock ``<qubit>.stark``
    (needs the ``<qubit>:mw-<qubit>.stark`` entry in the hardware config), so it
    does not use waveform memory and anything played on ``<qubit>:mw-<qubit>.01``
    in between adds on top of it (keep the summed amplitude below 1). The reset
    duration must be >= ``STARK_LEAD``. Call once per shot after ``ro_op`` is added;
    the ``<qubit>.stark`` clock resource is added to ``schedule`` if missing.
    """
    clock = qubit + ".stark"
    if clock not in schedule.resources:
        schedule.add_resource(ClockResource(name=clock, freq=stark_freq))

    schedule.add(
        VoltageOffset(
            offset_path_I=np.real(stark_amp),
            offset_path_Q=np.imag(stark_amp),
            port=qubit + ":mw",
            clock=clock,
        ),
        ref_op=reset_op,
        ref_pt="end",
        rel_time=-STARK_LEAD,
        label=None if label is None else f"Stark on {label}",
    )
    # as in long_square_pulse: the offset is cleared 4 ns early and the last 4 ns are a
    # normal pulse, so the tone can also end at the very end of the schedule
    stark_off = schedule.add(
        VoltageOffset(offset_path_I=0.0, offset_path_Q=0.0, port=qubit + ":mw", clock=clock),
        ref_op=ro_op,
        ref_pt="end",
        rel_time=-4e-9,
        label=None if label is None else f"Stark off {label}",
    )
    schedule.add(
        SquarePulse(amp=stark_amp, duration=4e-9, port=qubit + ":mw", clock=clock),
        ref_op=stark_off,
        ref_pt="start",
        label=None if label is None else f"Stark tail {label}",
    )

def stark_ramsey_sched(
    times: Union[np.ndarray, float],
    qubit: BasicTransmonElement,
    stark_amp: float,
    stark_freq: float,
    artificial_detuning: float = 0,
    acq_protocol: Literal[
        "SSBIntegrationComplex", "ThresholdedAcquisition", "NumericalSeparatedWeightedIntegration"
    ] = "SSBIntegrationComplex",
    repetitions: int = 1,
) -> Schedule:
    """Ramsey with a constant off-resonant Stark tone on for the whole sequence.

    The tone is played on ``<qubit>:mw`` with clock ``<qubit>.stark`` (needs the
    ``<qubit>:mw-<qubit>.stark`` entry in the hardware config). It turns on
    ``STARK_LEAD`` before the first X90, inside the reset wait, so the Stark shift
    is in steady state, stays on under both pi/2 pulses (outputs add, so keep
    ``stark_amp + rxy.amp180`` below 1) and turns off when the readout finishes.
    ``times`` are start-to-start delays as in ``ramsey_sched``.
    """

    if qubit.reset.duration() < STARK_LEAD:
        raise ValueError(
            f"reset.duration ({qubit.reset.duration()}) must be >= STARK_LEAD ({STARK_LEAD})"
        )
    qubit = qubit.name

    # ensure times is an iterable when passing floats.
    times = np.asarray(times)
    times = times.reshape(times.shape or (1,))

    schedule = Schedule("Stark Ramsey(TWPA)", repetitions)

    for i, tau in enumerate(times):
        reset = schedule.add(Reset(qubit), label=f"Reset {i}")
        x90 = schedule.add(X90(qubit))

        # the phase of the second pi/2 phase progresses to propagate
        recovery_phase = np.rad2deg(2 * np.pi * artificial_detuning * tau)
        schedule.add(
            Rxy(theta=90, phi=recovery_phase, qubit=qubit), ref_op=x90, ref_pt="start", rel_time=tau
        )
        ro_pulse = schedule.add(Measure(qubit, acq_index=i, acq_protocol=acq_protocol), label=f"Measurement {i}")

        add_stark_tone(
            schedule, qubit, reset, ro_pulse, stark_amp, stark_freq, label=f"{i}"
        )

        schedule.add(IdlePulse(duration=4e-9), ref_op=ro_pulse, ref_pt="end")  # TWPA marker: compile pass

        schedule.add(IdlePulse(duration=4e-9), label=f"end {i}")

    return schedule

def coupled_ramsey_sched(
    times: Union[np.ndarray, float],
    qubit: BasicTransmonElement,
    qubit_c: BasicTransmonElement,
    condition: bool = True,
    artificial_detuning: float = 0,
    acq_protocol: Literal[
        "SSBIntegrationComplex", "ThresholdedAcquisition", "NumericalSeparatedWeightedIntegration"
    ] = "SSBIntegrationComplex",
    repetitions: int = 1,
) -> Schedule:

    qubit = qubit.name
    qubit_c = qubit_c.name
    
    # ensure times is an iterable when passing floats.
    times = np.asarray(times)
    times = times.reshape(times.shape or (1,))

    schedule = Schedule("Coupled Ramsey(TWPA)", repetitions)

    if isinstance(times, float):
        times = [times]

    for i, tau in enumerate(times):
        schedule.add(Reset(qubit), label=f"Reset {i}")
        if condition:
            schedule.add(X(qubit_c))
        pi_2 = schedule.add(X90(qubit))

        # the phase of the second pi/2 phase progresses to propagate
        recovery_phase = np.rad2deg(2 * np.pi * artificial_detuning * tau)
        schedule.add(
            Rxy(theta=90, phi=recovery_phase, qubit=qubit), ref_pt="start", rel_time=tau
        )

        # # test active AC-Stark shift on SNAIL to reduce ZZ
        # schedule.add(
        #     MarkerPulse(
        #         duration=tau + 38e-9,
        #         port="snail:switch",
        #     ),
        #     ref_op=pi_2,
        #     ref_pt="start",
        #     rel_time=-38e-9,
        # )

        ro_pulse = schedule.add(Measure(qubit, acq_index=i, acq_protocol=acq_protocol), label=f"Measurement {i}")
        schedule.add(IdlePulse(duration=4e-9), ref_op=ro_pulse, ref_pt="end")  # TWPA marker: compile pass

        schedule.add(IdlePulse(duration=4e-9), label=f"end {i}")
        
    return schedule

def coupled_phase_ramsey_sched(
    phases: Union[np.ndarray, float],
    qubit: BasicTransmonElement,
    qubit_c: BasicTransmonElement,
    condition: bool = True,
    tau: float = 2e-6,
    repetitions: int = 1,
) -> Schedule:

    qubit = qubit.name
    qubit_c = qubit_c.name
    
    # ensure phases is an iterable when passing floats.
    phases = np.asarray(phases)
    phases = phases.reshape(phases.shape or (1,))

    schedule = Schedule("Coupled Ramsey(TWPA)", repetitions)

    if isinstance(phases, float):
        phases = [phases]

    for i, phase in enumerate(phases):
        reset = schedule.add(Reset(qubit), label=f"Reset {i}")
        if condition:
            schedule.add(X(qubit_c), ref_op=reset, ref_pt="end")
        pi_2 = schedule.add(X90(qubit), ref_op=reset, ref_pt="end")

        # the phase of the second pi/2 phase progresses to propagate
        schedule.add(
            Rxy(theta=90, phi=phase, qubit=qubit), ref_pt="end", rel_time=tau
        )

        # test active AC-Stark shift on SNAIL to reduce ZZ
        schedule.add(
            MarkerPulse(
                duration=tau + 138e-9,
                port="snail:switch",
            ),
            ref_op=pi_2,
            ref_pt="start",
            rel_time=-38e-9,
        )

        ro_pulse = schedule.add(Measure(qubit, acq_index=i), label=f"Measurement {i}")
        schedule.add(IdlePulse(duration=4e-9), ref_op=ro_pulse, ref_pt="end")  # TWPA marker: compile pass

        schedule.add(IdlePulse(duration=4e-9), label=f"end {i}")
        
    return schedule

def echo_sched(
    times: Union[np.ndarray, float],
    qubit: BasicTransmonElement,
    repetitions: int = 1,
    acq_protocol: Literal[
        "SSBIntegrationComplex", "ThresholdedAcquisition", "NumericalSeparatedWeightedIntegration"
    ] = "SSBIntegrationComplex",
) -> Schedule:
    
    qubit = qubit.name

    # ensure times is an iterable when passing floats.
    times = np.asarray(times)
    times = times.reshape(times.shape or (1,))

    schedule = Schedule("Echo(TWPA)", repetitions)
    for i, tau in enumerate(times):
        schedule.add(Reset(qubit), label=f"Reset {i}")
        schedule.add(X90(qubit))
        schedule.add(X(qubit), ref_pt="end", rel_time=tau / 2)
        schedule.add(X90(qubit), ref_pt="end", rel_time=tau / 2)
        ro_pulse = schedule.add(Measure(qubit, acq_protocol=acq_protocol, acq_index=i), label=f"Measurement {i}")
        schedule.add(IdlePulse(duration=4e-9), ref_op=ro_pulse, ref_pt="end")  # TWPA marker: compile pass

        schedule.add(IdlePulse(duration=4e-9), label=f"end {i}")
    return schedule

def t1_sched(
    times: Union[np.ndarray, float],
    qubit: BasicTransmonElement,
    repetitions: int = 1,
    acq_protocol: Literal[
        "SSBIntegrationComplex", "ThresholdedAcquisition", "NumericalSeparatedWeightedIntegration"
    ] = "SSBIntegrationComplex",
) -> Schedule:
    
    qubit = qubit.name
    
    # ensure times is an iterable when passing floats.
    times = np.asarray(times)
    times = times.reshape(times.shape or (1,))

    schedule = Schedule("T1(TWPA)", repetitions)
    for i, tau in enumerate(times):
        schedule.add(Reset(qubit), label=f"Reset {i}")
        schedule.add(X(qubit), label=f"pi {i}")

        ro_pulse = schedule.add(
            Measure(qubit, acq_index=i, acq_protocol=acq_protocol),
            ref_pt="end",
            rel_time=tau,
            label=f"Measurement {i}",
        )
        schedule.add(IdlePulse(duration=4e-9), ref_op=ro_pulse, ref_pt="end")  # TWPA marker: compile pass

        schedule.add(IdlePulse(duration=4e-9), label=f"end {i}")
    return schedule

def t1_and_t2(
    times: Union[np.ndarray, float],
    qubit: BasicTransmonElement,
    case: Union[np.ndarray, int],
    artificial_detuning: float = 0,
    repetitions: int = 1,
    acq_protocol: Literal[
        "SSBIntegrationComplex", "ThresholdedAcquisition", "NumericalSeparatedWeightedIntegration"
    ] = "SSBIntegrationComplex",
) -> Schedule:
    
    qubit = qubit.name
    
    # ensure times is an iterable when passing floats.
    times = np.asarray(times)
    times = times.reshape(times.shape or (1,))

    schedule = Schedule("T1 and T2(TWPA)", repetitions)
    for i, tau in enumerate(times):
        schedule.add(Reset(qubit), label=f"Reset {i}")

        if case == 1:
            schedule.add(X(qubit), label=f"pi {i}")
            ro_pulse = schedule.add(
                Measure(qubit, acq_index=i, acq_protocol=acq_protocol),
                ref_pt="end",
                rel_time=tau,
                label=f"Measurement {i}",
            )

        elif case == 2:
            schedule.add(X90(qubit))
            schedule.add(X(qubit), ref_pt="end", rel_time=tau / 2)
            schedule.add(X90(qubit), ref_pt="end", rel_time=tau / 2)
            ro_pulse = schedule.add(Measure(qubit, acq_index=i, acq_protocol=acq_protocol), label=f"Measurement {i}")

        elif case == 3:
            schedule.add(X90(qubit), label=f"pi/2 {i}")
            # the phase of the second pi/2 pulse progresses to propagate
            recovery_phase = np.rad2deg(2 * np.pi * artificial_detuning * tau)
            schedule.add(
                Rxy(theta=90, phi=recovery_phase, qubit=qubit),
                ref_pt="start",
                rel_time=tau,
                label=f"recovery pi/2 {i}",
            )
            ro_pulse = schedule.add(Measure(qubit, acq_index=i, acq_protocol=acq_protocol), label=f"Measurement {i}")

        schedule.add(IdlePulse(duration=4e-9), ref_op=ro_pulse, ref_pt="end")  # TWPA marker: compile pass

        schedule.add(IdlePulse(duration=4e-9), label=f"end {i}")
    return schedule

def multi_qubit_t1_and_t2(
    times: Union[np.ndarray, float],
    qubit_specifier: BasicTransmonElement | Iterable[BasicTransmonElement],
    case: Union[np.ndarray, int],
    artificial_detuning: float = 0,
    repetitions: int = 1,
    acq_protocol: Literal[
        "SSBIntegrationComplex", "ThresholdedAcquisition", "NumericalSeparatedWeightedIntegration"
    ] = "SSBIntegrationComplex",
) -> Schedule:
    
    if hasattr(qubit_specifier, "name"):
        qubits = [qubit_specifier]
    else:
        qubits = [q for q in qubit_specifier]

    qubit_names = [qubit.name for qubit in qubits]
    
    # ensure times is an iterable when passing floats.
    times = np.asarray(times)
    times = times.reshape(times.shape or (1,))

    schedule = Schedule("Multi Qubit T1 and T2(TWPA)", repetitions)
    for i, tau in enumerate(times):
        for qubit in qubit_names:
            schedule.add(Reset(qubit))

            if case == 1:
                schedule.add(X(qubit))
                ro_pulse = schedule.add(
                    Measure(qubit, acq_index=i, acq_protocol=acq_protocol),
                    ref_pt="end",
                    rel_time=tau,
                )

            elif case == 2:
                schedule.add(X90(qubit))
                schedule.add(X(qubit), ref_pt="end", rel_time=tau / 2)
                schedule.add(X90(qubit), ref_pt="end", rel_time=tau / 2)
                ro_pulse = schedule.add(Measure(qubit, acq_index=i, acq_protocol=acq_protocol))

            elif case == 3:
                schedule.add(X90(qubit))
                # the phase of the second pi/2 pulse progresses to propagate
                recovery_phase = np.rad2deg(2 * np.pi * artificial_detuning * tau)
                schedule.add(
                    Rxy(theta=90, phi=recovery_phase, qubit=qubit),
                    ref_pt="start",
                    rel_time=tau,
                )
                ro_pulse = schedule.add(Measure(qubit, acq_index=i, acq_protocol=acq_protocol))

            schedule.add(IdlePulse(duration=4e-9), ref_op=ro_pulse, ref_pt="end")  # TWPA marker: compile pass

            schedule.add(IdlePulse(duration=4e-9))
    return schedule
    
def multiplexed_readout_calibration_sched(
    qubits: list[BasicTransmonElement],
    prepared_states: List[int],
    repetitions: int = 1,
    acq_protocol: Literal[
        "SSBIntegrationComplex", "ThresholdedAcquisition", "NumericalSeparatedWeightedIntegration"
    ] = "SSBIntegrationComplex",
) -> Schedule:


    qubit_names = [q.name for q in qubits]
    schedule = Schedule(f"Multiplexed readout calibration (TWPA)", repetitions)

    for i, prep_state in enumerate(prepared_states):
        reset = schedule.add(Reset(*qubit_names))
        if prep_state == 0:
            pass
        elif prep_state == 1:
            for qubit_name in qubit_names:
                schedule.add(X(qubit_name), ref_op=reset, rel_time=0)
        else:
            raise ValueError(f"Prepared state ({prep_state}) must be either 0 or 1.")
            
        ro_pulse = schedule.add(
            Measure(*qubit_names, acq_index=i, bin_mode=BinMode.APPEND, acq_protocol=acq_protocol),
            label=f"Measurement {i}",
        )
        schedule.add(IdlePulse(duration=4e-9), ref_op=ro_pulse, ref_pt="end")  # TWPA marker: compile pass

        schedule.add(IdlePulse(duration=4e-9), label=f"end {i}")
    return schedule
    
def readout_excitation_sched(
    frequencies: Union[np.ndarray, float],
    qubit: BasicTransmonElement,
    tone_amp: Optional[float] = None,
    tone_duration: Optional[float] = None,
    gap: float = 5e-6,
    reference_last: bool = True,
    repetitions: int = 1,
    acq_protocol: Literal["ThresholdedAcquisition", "SSBIntegrationComplex"] = "ThresholdedAcquisition",
) -> Schedule:
    """Excitation of a qubit in |0> by a tone on its readout port, against the tone frequency.

    Per point: Reset -> the readout clock set to the point's frequency -> a square tone of ``tone_amp`` (default the
    qubit's readout amplitude) for ``tone_duration`` (default the readout pulse duration) on the readout port ->
    the clock set back to its configured readout frequency -> ``gap`` -> a readout at the readout frequency
    (``acq_index`` = point index). With thresholded acquisition the average is P(1) after the tone.

    With ``reference_last`` the LAST frequency is a reference point: no tone, the same timing otherwise (its value is
    only a label), so the excitation is P(1)[point] - P(1)[last]. A readout tone that excites the qubit inside the
    resonator line shows up as a plateau over frequency; see :func:`qqea.fitting.readout.readout_excitation_select`.
    """
    frequencies = np.asarray(frequencies, dtype=float)
    frequencies = frequencies.reshape(frequencies.shape or (1,))
    amp = qubit.measure.pulse_amp() if tone_amp is None else float(tone_amp)
    duration = qubit.measure.pulse_duration() if tone_duration is None else float(tone_duration)
    port, clock = qubit.ports.readout(), qubit.name + ".ro"

    schedule = Schedule("Readout excitation(TWPA)", repetitions)
    n = frequencies.size
    for i, freq in enumerate(frequencies):
        schedule.add(Reset(qubit.name), label=f"Reset {i}")
        if reference_last and i == n - 1:
            schedule.add(IdlePulse(duration=duration), label=f"no tone {i}")
        else:
            schedule.add(SetClockFrequency(clock=clock, clock_freq_new=float(freq)), label=f"set_freq {i}")
            schedule.add(SquarePulse(duration=duration, amp=amp, port=port, clock=clock), label=f"tone {i}")
            schedule.add(SetClockFrequency(clock=clock, clock_freq_new=None), label=f"reset_freq {i}")
        ro = schedule.add(
            Measure(qubit.name, acq_index=i, acq_protocol=acq_protocol),
            ref_pt="end", rel_time=gap, label=f"Measurement {i}",
        )
        schedule.add(IdlePulse(duration=4e-9), ref_op=ro, ref_pt="end")  # TWPA marker: compile pass
        schedule.add(IdlePulse(duration=4e-9), label=f"end {i}")
    return schedule


def readout_calibration_sched(
    qubit: BasicTransmonElement,
    prepared_states: List[int],
    repetitions: int = 1,
    acq_protocol: Literal[
        "SSBIntegrationComplex", "ThresholdedAcquisition", "NumericalSeparatedWeightedIntegration"
    ] = "SSBIntegrationComplex",
    e2f_amp: float | None = None,
    e2f_duration: float | None = None,
) -> Schedule:
    prepared_states = list(prepared_states)
    e2f_amp, e2f_duration = _e2f_pulse(qubit, e2f_amp, e2f_duration, needed=2 in prepared_states)

    qubit = qubit.name
    
    schedule = Schedule(f"Readout calibration {qubit}, {prepared_states}(TWPA)", repetitions)

    for i, prep_state in enumerate(prepared_states):
        schedule.add(Reset(qubit), label=f"Reset {i}")
        if prep_state == 0:
            pass
        elif prep_state == 1:
            DRAG = schedule.add(Rxy(qubit=qubit, theta=180, phi=0))

        elif prep_state == 2:
            schedule.add(X(qubit))
            DRAG = schedule.add(
                DRAGPulse(
                    duration=e2f_duration,
                    G_amp=e2f_amp,
                    D_amp=0,
                    port=f"{qubit}:fs",
                    clock=f"{qubit}.12",
                    phase=0,
                    # sigma=duration/4,
                ),
                label=f"f_state_Pi {i}",
            )
            
        else:
            raise ValueError(f"Prepared state ({prep_state}) must be either 0, 1 or 2.")
        ro_pulse = schedule.add(
            Measure(
                qubit, acq_index=i, bin_mode=BinMode.APPEND, acq_protocol=acq_protocol
            ),
            label=f"Measurement {i}",
        )

        schedule.add(ResetClockPhase(clock=f"{qubit}.ro"), ref_op=ro_pulse, ref_pt="start", rel_time=-4e-9)

        schedule.add(IdlePulse(duration=4e-9), ref_op=ro_pulse, ref_pt="end")  # TWPA marker: compile pass

        schedule.add(IdlePulse(duration=4e-9), label=f"end {i}")
    return schedule

# readout_{freq,amp,len,weight}_optimization_TWPA moved to qqea.experiments.runners
# as readout_{freq,amp,len,weight}_optimization.

def allxy_sched(
    qubit: BasicTransmonElement,
    element_select_idx: Union[np.ndarray, int] = np.arange(21),
    repetitions: int = 1,
) -> Schedule:
    qubit = qubit.name
    
    element_idxs = np.asarray(element_select_idx)
    element_idxs = element_idxs.reshape(element_idxs.shape or (1,))

    # all combinations of Idle, X90, Y90, X180 and Y180 gates that are part of
    # the AllXY experiment
    allxy_combinations = [
        [(0, 0), (0, 0)],
        [(180, 0), (180, 0)],
        [(180, 90), (180, 90)],
        [(180, 0), (180, 90)],
        [(180, 90), (180, 0)],
        [(90, 0), (0, 0)],
        [(90, 90), (0, 0)],
        [(90, 0), (90, 90)],
        [(90, 90), (90, 0)],
        [(90, 0), (180, 90)],
        [(90, 90), (180, 0)],
        [(180, 0), (90, 90)],
        [(180, 90), (90, 0)],
        [(90, 0), (180, 0)],
        [(180, 0), (90, 0)],
        [(90, 90), (180, 90)],
        [(180, 90), (90, 90)],
        [(180, 0), (0, 0)],
        [(180, 90), (0, 0)],
        [(90, 0), (90, 0)],
        [(90, 90), (90, 90)],
    ]
    schedule = Schedule("AllXY(TWPA)", repetitions)

    for i, elt_idx in enumerate(element_idxs):
        # check index valid
        if elt_idx > len(allxy_combinations) or elt_idx < 0:
            raise ValueError(
                f"Invalid index selected: {elt_idx}. "
                "Index must be in range 0 to 21 inclusive."
            )

        ((th0, phi0), (th1, phi1)) = allxy_combinations[elt_idx]

        schedule.add(Reset(qubit), label=f"Reset {i}")
        schedule.add(Rxy(qubit=qubit, theta=th0, phi=phi0))
        schedule.add(Rxy(qubit=qubit, theta=th1, phi=phi1))
        ro_pulse = schedule.add(Measure(qubit, acq_index=i), label=f"Measurement {i}")
        schedule.add(IdlePulse(duration=4e-9), ref_op=ro_pulse, ref_pt="end")  # TWPA marker: compile pass

        schedule.add(IdlePulse(duration=4e-9), label=f"end {i}")
    return schedule

# DRAG_calibration_sched moved to qqea.experiments.runners.


def dressed_e_cavity(
    pulse_amp: float,
    pulse_duration: float,
    frequencies: np.ndarray,
    acquisition_delay: float,
    integration_time: float,
    qubit: str,
    port: str,
    clock: str,
    init_duration: float = 10e-6,
    repetitions: int = 1,
    port_out: Optional[str] = None,
) -> Schedule:
    
    schedule = Schedule("Dressed e Cavity(TWPA)", repetitions)
    schedule.add_resource(ClockResource(name=clock, freq=frequencies.flat[0]))

    if port_out is None:
        port_out = port

    for i, freq in enumerate(frequencies):
        schedule.add(IdlePulse(duration=init_duration), label=f"buffer {i}")

        schedule.add(Reset(qubit))
        schedule.add(X(qubit))

        schedule.add(
            SetClockFrequency(clock=clock, clock_freq_new=freq),
            label=f"set_freq {i} ({clock} {freq:e} Hz)",
        )

        spec_pulse = schedule.add(
            SquarePulse(
                duration=pulse_duration,
                amp=pulse_amp,
                port=port_out,
                clock=clock,
            ),
            label=f"spec_pulse {i})",
        )

        ro_pulse = schedule.add(
            SSBIntegrationComplex(
                duration=integration_time,
                port=port,
                clock=clock,
                acq_index=i,
                acq_channel=0,
                bin_mode=BinMode.AVERAGE,
            ),
            ref_op=spec_pulse,
            ref_pt="start",
            rel_time=acquisition_delay,
            label=f"acquisition {i})",
        )

        marker_pulse = schedule.add(
            MarkerPulse(
                duration=integration_time+acquisition_delay, 
                port=port[:-3] + "switch",
            ),
            ref_op=spec_pulse,
            ref_pt="start",
            rel_time=TWPA_DELAY-TWPA_RINGUP,
            label=f"TWPA_mark {i})",
        )

        schedule.add(IdlePulse(duration=4e-9), label=f"end {i}")

    return schedule

def f_state_spec_sched_nco(
    spec_pulse_amp: float,
    spec_pulse_duration: float,
    spec_pulse_port: str,
    spec_pulse_clock: str,
    spec_pulse_frequencies: np.ndarray,
    qubit: BasicTransmonElement,
    repetitions: int = 1,
) -> Schedule:

    qubit = qubit.name
    
    schedule = Schedule("f state spectroscopy (NCO sweep)(TWPA)", repetitions)
    schedule.add_resources([
        ClockResource(name=spec_pulse_clock, freq=spec_pulse_frequencies.flat[0]),
    ])

    for i, spec_pulse_freq in enumerate(spec_pulse_frequencies):
        schedule.add(Reset(qubit), label=f"Reset {i}")
        schedule.add(X(qubit), label=f"pi {i}")

        schedule.add(
            SetClockFrequency(clock=spec_pulse_clock, clock_freq_new=spec_pulse_freq),
            label=f"set_freq {i} ({spec_pulse_clock} {spec_pulse_freq:e} Hz)",
        )
        
        spec_pulse = schedule.add(
            SquarePulse(
                duration=spec_pulse_duration,
                amp=spec_pulse_amp,
                port=spec_pulse_port,
                clock=spec_pulse_clock,
            ),
            label=f"spec_pulse {i}",
        )
        
        ro_pulse = schedule.add(Measure(qubit, acq_index=i), label=f"Measurement {i}")
        schedule.add(IdlePulse(duration=4e-9), ref_op=ro_pulse, ref_pt="end")  # TWPA marker: compile pass

        schedule.add(IdlePulse(duration=4e-9), label=f"end {i}")

    return schedule

def f_state_rabi_sched(
    pulse_amp: Union[np.ndarray, float],
    pulse_duration: Union[np.ndarray, float],
    frequency: float,
    qubit: BasicTransmonElement,
    port: str = None,
    clock: str = None,
    repetitions: int = 1,
) -> Schedule:

    qubit = qubit.name
    
    amps, durations = _broadcast_amp_duration(pulse_amp, pulse_duration)

    if port is None:
        port = f"{qubit}:fs"
    if clock is None:
        clock = f"{qubit}.12"

    schedule = Schedule("f state Rabi(TWPA)", repetitions)
    schedule.add_resource(ClockResource(name=clock, freq=frequency))

    for i, (amp, duration) in enumerate(zip(amps, durations)):
        schedule.add(Reset(qubit), label=f"Reset {i}")
        schedule.add(X(qubit), label=f"Pi {i}")
        
        DRAG = schedule.add(
            DRAGPulse(
                duration=duration,
                G_amp=amp,
                D_amp=0,
                port=port,
                clock=clock,
                phase=0,
                # sigma=duration/4,
            ),
            label=f"Rabi_pulse {i}",
        )
        
        # N.B. acq_channel is not specified
        ro_pulse = schedule.add(Measure(qubit, acq_index=i), label=f"Measurement {i}")
        schedule.add(IdlePulse(duration=4e-9), ref_op=ro_pulse, ref_pt="end")  # TWPA marker: compile pass

        schedule.add(IdlePulse(duration=4e-9), label=f"end {i}")

    return schedule

def f_state_cavity(
    pulse_amp: float,
    pulse_duration: float,
    frequencies: np.ndarray,
    acquisition_delay: float,
    integration_time: float,
    qubit: str,
    port: str,
    clock: str,
    init_duration: float = 10e-6,
    repetitions: int = 1,
    port_out: Optional[str] = None,
    e2f_amp: float | None = None,
    e2f_duration: float | None = None,
) -> Schedule:
    e2f_amp, e2f_duration = _e2f_pulse(qubit, e2f_amp, e2f_duration)
    
    schedule = Schedule("Dressed f Cavity(TWPA)", repetitions)
    schedule.add_resource(ClockResource(name=clock, freq=frequencies.flat[0]))

    if port_out is None:
        port_out = port

    for i, freq in enumerate(frequencies):
        schedule.add(IdlePulse(duration=init_duration), label=f"buffer {i}")

        schedule.add(Reset(qubit))
        schedule.add(X(qubit))
        DRAG = schedule.add(
            DRAGPulse(
                duration=e2f_duration,
                G_amp=e2f_amp,
                D_amp=0,
                port=f"{qubit}:fs",
                clock=f"{qubit}.12",
                phase=0,
                # sigma=duration/4,
            ),
            label=f"Rabi_pulse {i}",
        )

        schedule.add(
            SetClockFrequency(clock=clock, clock_freq_new=freq),
            label=f"set_freq {i} ({clock} {freq:e} Hz)",
        )

        spec_pulse = schedule.add(
            SquarePulse(
                duration=pulse_duration,
                amp=pulse_amp,
                port=port_out,
                clock=clock,
            ),
            label=f"spec_pulse {i})",
        )

        ro_pulse = schedule.add(
            SSBIntegrationComplex(
                duration=integration_time,
                port=port,
                clock=clock,
                acq_index=i,
                acq_channel=0,
                bin_mode=BinMode.AVERAGE,
            ),
            ref_op=spec_pulse,
            ref_pt="start",
            rel_time=acquisition_delay,
            label=f"acquisition {i})",
        )

        add_twpa_marker(
            schedule,
            spec_pulse,
            port[:-3] + "switch",
            integration_time,
            label=f"TWPA_mark {i})",
        )

        schedule.add(IdlePulse(duration=4e-9), label=f"end {i}")

    return schedule

def f_state_t1(
    times: Union[np.ndarray, float],
    qubit: BasicTransmonElement,
    case: Union[np.ndarray, int],
    repetitions: int = 1,
    acq_protocol: Literal[
        "SSBIntegrationComplex", "ThresholdedAcquisition", "NumericalSeparatedWeightedIntegration"
    ] = "SSBIntegrationComplex",
    e2f_amp: float | None = None,
    e2f_duration: float | None = None,
) -> Schedule:
    e2f_amp, e2f_duration = _e2f_pulse(qubit, e2f_amp, e2f_duration, needed=bool(np.any(np.asarray(case) == 2)))
    
    qubit = qubit.name
    
    # ensure times is an iterable when passing floats.
    times = np.asarray(times)
    times = times.reshape(times.shape or (1,))

    schedule = Schedule("f-state T1", repetitions)
    for i, tau in enumerate(times):
        schedule.add(Reset(qubit), label=f"Reset {i}")

        if case == 1:
            schedule.add(X(qubit), label=f"pi {i}")

        elif case == 2:
            schedule.add(X(qubit), label=f"pi {i}")
            DRAG = schedule.add(
                DRAGPulse(
                    duration=e2f_duration,
                    G_amp=e2f_amp,
                    D_amp=0,
                    port=f"{qubit}:fs",
                    clock=f"{qubit}.12",
                    phase=0,
                    # sigma=duration/4,
                ),
            )

        schedule.add(IdlePulse(duration=tau), label=f"wait {i}")

        if case == 1:
            schedule.add(X(qubit))
        if case == 2:
            DRAG = schedule.add(
                DRAGPulse(
                    duration=e2f_duration,
                    G_amp=e2f_amp,
                    D_amp=0,
                    port=f"{qubit}:fs",
                    clock=f"{qubit}.12",
                    phase=0,
                    # sigma=duration/4,
                ),
            )
            schedule.add(X(qubit))

        ro_pulse = schedule.add(Measure(qubit, acq_index=i, acq_protocol=acq_protocol), label=f"Measurement {i}")
        schedule.add(IdlePulse(duration=4e-9), ref_op=ro_pulse, ref_pt="end")  # TWPA marker: compile pass

        schedule.add(IdlePulse(duration=4e-9), label=f"end {i}")
    return schedule

def multiplex_IQ(
    qubit: BasicTransmonElement,
    prepared_states: List[int],
    multiplexing_freq: List[float],
    repetitions: int = 1,
    e2f_amp: float | None = None,
    e2f_duration: float | None = None,
) -> Schedule:
    prepared_states = list(prepared_states)
    e2f_amp, e2f_duration = _e2f_pulse(qubit, e2f_amp, e2f_duration, needed=2 in prepared_states)

    readout_duration = qubit.measure.pulse_duration()
    acquisition_delay = qubit.measure.acq_delay()
    pulse_duration = qubit.measure.pulse_duration()
    pulse_amp = qubit.measure.pulse_amp()
    qubit = qubit.name
    
    schedule = Schedule(f"Meltipexed Readout calibration {qubit}, {prepared_states}(TWPA)", repetitions)
    
    for acq_channel, dres_state in enumerate(["dres_g", "dres_e", "dres_f"]):
        schedule.add_resource(ClockResource(name=qubit+"."+dres_state, freq=multiplexing_freq[acq_channel]))
    
    for i, prep_state in enumerate(prepared_states):
        schedule.add(Reset(qubit), label=f"Reset {i}")
        if prep_state == 0:
            pass
        elif prep_state == 1:
            DRAG = schedule.add(Rxy(qubit=qubit, theta=180, phi=0))

        elif prep_state == 2:
            schedule.add(X(qubit))
            DRAG = schedule.add(
                DRAGPulse(
                    duration=e2f_duration,
                    G_amp=e2f_amp,
                    D_amp=0,
                    port=f"{qubit}:fs",
                    clock=f"{qubit}.12",
                    phase=0,
                ),
                label=f"f_state_Pi {i}",
            )
            
        else:
            raise ValueError(f"Prepared state ({prep_state}) must be either 0, 1 or 2.")
        
        prep = schedule.add(IdlePulse(duration=4e-9), label=f"prep {i}")

        for acq_channel, dres_state in enumerate(["dres_g", "dres_e", "dres_f"]):            
            schedule.add(
                SquarePulse(
                    duration=pulse_duration,
                    amp=pulse_amp,
                    port=f"{qubit}:res",
                    clock=qubit+"."+dres_state,
                ),
                ref_op=prep,
                ref_pt="end",
            )
            
            schedule.add(
                SSBIntegrationComplex(
                    duration=pulse_duration,
                    port=f"{qubit}:res",
                    clock=qubit+"."+dres_state,
                    acq_index=i,
                    acq_channel=acq_channel,
                    bin_mode=BinMode.APPEND,
                ),
                ref_op=prep,
                ref_pt="end",
                rel_time=acquisition_delay,
            )

        add_twpa_marker(
            schedule,
            prep,
            qubit + ":switch",
            readout_duration,
            ref_pt="end",
            label=f"TWPA_mark {i})",
        )

        schedule.add(IdlePulse(duration=4e-9), label=f"end {i}")
        
    return schedule

def RO_raw_trace(
    qubit: BasicTransmonElement,
    trace_time: float,
    prepared_states: List[int],
    multiplexing_freq: List[float],
    repetitions: int = 1,
    e2f_amp: float | None = None,
    e2f_duration: float | None = None,
) -> Schedule:
    prepared_states = list(prepared_states)
    e2f_amp, e2f_duration = _e2f_pulse(qubit, e2f_amp, e2f_duration, needed=2 in prepared_states)

    readout_duration = qubit.measure.pulse_duration()
    acquisition_delay = qubit.measure.acq_delay()
    pulse_duration = qubit.measure.pulse_duration()
    pulse_amp = qubit.measure.pulse_amp()
    qubit = qubit.name
    
    schedule = Schedule(f"Meltipexed RO Trace {qubit}, {prepared_states}(TWPA)", repetitions)
    
    for acq_channel, dres_state in enumerate(["dres_g", "dres_e", "dres_f"]):
        schedule.add_resource(ClockResource(name=qubit+"."+dres_state, freq=multiplexing_freq[acq_channel]))
    
    for i, prep_state in enumerate(prepared_states):
        schedule.add(Reset(qubit), label=f"Reset {i}")
        if prep_state == 0:
            pass
        elif prep_state == 1:
            DRAG = schedule.add(Rxy(qubit=qubit, theta=180, phi=0))

        elif prep_state == 2:
            schedule.add(X(qubit))
            DRAG = schedule.add(
                DRAGPulse(
                    duration=e2f_duration,
                    G_amp=e2f_amp,
                    D_amp=0,
                    port=f"{qubit}:fs",
                    clock=f"{qubit}.12",
                    phase=0,
                ),
                label=f"f_state_Pi {i}",
            )
            
        else:
            raise ValueError(f"Prepared state ({prep_state}) must be either 0, 1 or 2.")

        prep = schedule.add(IdlePulse(duration=4e-9), label=f"prep {i}")

        for acq_channel, dres_state in enumerate(["dres_g", "dres_e", "dres_f"]):            
            schedule.add(
                SquarePulse(
                    duration=pulse_duration,
                    amp=pulse_amp,
                    port=f"{qubit}:res",
                    clock=qubit+"."+dres_state,
                ),
                ref_op=prep,
                ref_pt="end",
            )
            
        schedule.add(
            Trace(
                duration=pulse_duration,
                port=f"{qubit}:res",
                clock=qubit+"."+dres_state,
                acq_index=i,
                acq_channel=0,
                bin_mode=BinMode.AVERAGE,
            ),
            ref_op=prep,
            ref_pt="end",
            rel_time=acquisition_delay,
        )

        add_twpa_marker(
            schedule,
            prep,
            qubit + ":switch",
            readout_duration,
            ref_pt="end",
            label=f"TWPA_mark {i})",
        )

        schedule.add(IdlePulse(duration=4e-9), label=f"end {i}")
        
    return schedule

def rabi_population(
    qubit: BasicTransmonElement,
    case: int,
    angles: Union[np.ndarray, float],
    repetitions: int = 1,
    acq_protocol: Literal[
        "SSBIntegrationComplex", "ThresholdedAcquisition"
    ] = "SSBIntegrationComplex",
    e2f_amp: float | None = None,
    e2f_duration: float | None = None,
) -> Schedule:
    e2f_amp, e2f_duration = _e2f_pulse(qubit, e2f_amp, e2f_duration)

    qubit = qubit.name
    
    schedule = Schedule(f"Rabi Population Measurement(TWPA)", repetitions)

    for i, angle in enumerate(angles):
        schedule.add(Reset(qubit), label=f"Reset {i}")

        if case == 1:
            DRAG = schedule.add(
                DRAGPulse(
                    duration=e2f_duration,
                    G_amp=e2f_amp * angle/180,
                    D_amp=0,
                    port=f"{qubit}:fs",
                    clock=f"{qubit}.12",
                    phase=0,
                ),
                label=f"Theta Pulse {i}",
            )
            schedule.add(X(qubit))

        elif case == 2:
            schedule.add(X(qubit))
            DRAG = schedule.add(
                DRAGPulse(
                    duration=e2f_duration,
                    G_amp=e2f_amp * angle/180,
                    D_amp=0,
                    port=f"{qubit}:fs",
                    clock=f"{qubit}.12",
                    phase=0,
                ),
                label=f"Theta Pulse {i}",
            )
            schedule.add(X(qubit))
            
        else:
            raise ValueError(f"Sequence case ({case}) must be either 1 or 2.")
            
        ro_pulse = schedule.add(Measure(qubit, acq_index=i), label=f"Measurement {i}")
        schedule.add(IdlePulse(duration=4e-9), ref_op=ro_pulse, ref_pt="end")  # TWPA marker: compile pass

        schedule.add(IdlePulse(duration=4e-9), label=f"end {i}")
        
    return schedule

def SNAIL_swap_sched(
    pulse_frequency: Union[np.ndarray, float],
    pulse_amp: Union[np.ndarray, float],
    pulse_duration: Union[np.ndarray, float],
    snail_drive: Instrument,
    qubit_specifier: BasicTransmonElement | Iterable[BasicTransmonElement],
    qubit_e: BasicTransmonElement | Iterable[BasicTransmonElement],
    swap_type: Literal['iSWAP', 'bSWAP'],
    acq_protocol: Literal[
        "SSBIntegrationComplex", "ThresholdedAcquisition", "NumericalSeparatedWeightedIntegration"
    ] = "SSBIntegrationComplex",
    repetitions: int = 1,
) -> Schedule:

    if hasattr(qubit_specifier, "name"):
        qubits = [qubit_specifier]
    else:
        qubits = [q for q in qubit_specifier]

    qubit_names = [qubit.name for qubit in qubits]

    qubit_e_names = [qubit.name for qubit in qubit_e]

    snail_drive.frequency(pulse_frequency)
    
    amps, durations = _broadcast_amp_duration(pulse_amp, pulse_duration)

    schedule = Schedule("SNAIL swap", repetitions)

    for i, (amp, duration) in enumerate(zip(amps, durations)):
        snail_drive.power(amp)
        reset = schedule.add(Reset(*qubit_names), label=f"Reset {i}")
        if swap_type == 'iSWAP':
            # schedule.add(X(qubit_e_names[0]), label=f"pi {i}", ref_op=reset, ref_pt="end")
            # schedule.add(X(qubit_e_names[1]), ref_op=reset, ref_pt="end")
            for qubit_e_name in qubit_e_names:
                schedule.add(X(qubit_e_name), ref_op=reset, ref_pt="end")
        
        schedule.add(MarkerPulse(
                duration=duration,
                port="snail:switch",
            ),)
        
        schedule.add(IdlePulse(duration=100e-9))
        
        ro_pulse = schedule.add(Measure(*qubit_names, acq_index=i, acq_protocol=acq_protocol), label=f"Measurement {i}")
        schedule.add(IdlePulse(duration=4e-9), ref_op=ro_pulse, ref_pt="end")  # TWPA marker: compile pass

        schedule.add(IdlePulse(duration=4e-9), label=f"end {i}")
        
    # # Calibration points measured by preparing ground and excited states.
    # schedule.add(Reset(qubit), label="Reset Cal 0")
    # ro_pulse = schedule.add(Measure(qubit, acq_index=i + 1), label="Calibration 0")
    # marker_pulse = schedule.add(
    #     MarkerPulse(
    #         duration=8.4e-06,
    #         port=qubit + ":switch",
    #     ),
    #     ref_op=ro_pulse,
    #     ref_pt="start",
    #     rel_time=-9.96e-07,
    # )
    
    # reset_cal_1 = schedule.add(Reset(qubit), label="Reset Cal 1")
    # schedule.add(X(qubit), ref_op=reset_cal_1, rel_time=0)
    # ro_pulse = schedule.add(Measure(qubit, acq_index=i + 2), label="Calibration 1")
    # marker_pulse = schedule.add(
    #     MarkerPulse(
    #         duration=8.4e-06,
    #         port=qubit + ":switch",
    #     ),
    #     ref_op=ro_pulse,
    #     ref_pt="start",
    #     rel_time=-9.96e-07,
    # )
    # schedule.add(IdlePulse(duration=4e-9))

    return schedule

def SNAIL_spec_sched(
    spec_pulse_amp: float,
    spec_pulse_duration: float,
    spec_pulse_frequencies: np.ndarray,
    snail_drive: Instrument,
    qubit: BasicTransmonElement,
    init_duration: float,
    repetitions: int = 1,
) -> Schedule:

    qubit = qubit.name

    schedule = Schedule("signal generator spectroscopy (TWPA)", repetitions)

    for i, spec_pulse_freq in enumerate(spec_pulse_frequencies):
        snail_drive.frequency(spec_pulse_freq)
        snail_drive.power(spec_pulse_amp)
        
        schedule.add(IdlePulse(duration=init_duration), label=f"buffer {i}")

        schedule.add(MarkerPulse(
                duration=spec_pulse_duration,
                port="snail:switch",
            ),)
        
        ro_pulse = schedule.add(Measure(qubit, acq_index=i), label=f"Measurement {i}")
        schedule.add(IdlePulse(duration=4e-9), ref_op=ro_pulse, ref_pt="end")  # TWPA marker: compile pass

        schedule.add(IdlePulse(duration=4e-9), label=f"end {i}")

    return schedule
    
def pump_heterodyne_spec_sched_nco(
    pump_frequency: Union[np.ndarray, float],
    pump_amp: Union[np.ndarray, float],
    pump_duration: Union[np.ndarray, float],
    snail_drive: Instrument,
    pulse_amp: float,
    pulse_duration: float,
    frequencies: np.ndarray,
    acquisition_delay: float,
    integration_time: float,
    port: str,
    clock: str,
    init_duration: float = 10e-6,
    repetitions: int = 1,
    port_out: Optional[str] = None,
) -> Schedule:

    snail_drive.frequency(pump_frequency)

    amps, durations = _broadcast_amp_duration(pump_amp, pump_duration)
    
    schedule = Schedule("SNAIL pump heterodyne spectroscopy (NCO sweep)(TWPA)", repetitions)
    schedule.add_resource(ClockResource(name=clock, freq=frequencies.flat[0]))

    if port_out is None:
        port_out = port

    for i, (amp, duration) in enumerate(zip(amps, durations)):
        snail_drive.power(amp)
        for i, freq in enumerate(frequencies):
            schedule.add(IdlePulse(duration=init_duration), label=f"buffer {i}")

            # schedule.add(MarkerPulse(
            #     duration=duration,
            #     port="snail:switch",
            # ),)

            schedule.add(MarkerPulse(
                duration=2e-6,
                port="snail:switch",
            ),)

            schedule.add(IdlePulse(duration=300e-9))

            schedule.add(X(clock[:6]), label=f"pi {i}")

            schedule.add(IdlePulse(duration=duration))
    
            schedule.add(
                SetClockFrequency(clock=clock, clock_freq_new=freq),
                label=f"set_freq {i} ({clock} {freq:e} Hz)",
            )
    
            spec_pulse = schedule.add(
                SquarePulse(
                    duration=pulse_duration,
                    amp=pulse_amp,
                    port=port_out,
                    clock=clock,
                ),
                label=f"spec_pulse {i})",
            )
    
            schedule.add(
                SSBIntegrationComplex(
                    duration=integration_time,
                    port=port,
                    clock=clock,
                    acq_index=i,
                    acq_channel=0,
                    bin_mode=BinMode.AVERAGE,
                ),
                ref_op=spec_pulse,
                ref_pt="start",
                rel_time=acquisition_delay,
                label=f"acquisition {i})",
            )
    
            add_twpa_marker(
                schedule,
                spec_pulse,
                port[:-3] + "switch",
                integration_time,
                label=f"TWPA_mark {i})",
            )
    
            schedule.add(IdlePulse(duration=4e-9), label=f"end {i}")
        
    return schedule

def pump_t1_sched(
    times: Union[np.ndarray, float],
    snail_drive: Instrument,
    qubit_specifier: BasicTransmonElement | Iterable[BasicTransmonElement],
    qubit_e: BasicTransmonElement | Iterable[BasicTransmonElement],
    acq_protocol: Literal[
        "SSBIntegrationComplex", "ThresholdedAcquisition", "NumericalSeparatedWeightedIntegration"
    ] = "SSBIntegrationComplex",
    repetitions: int = 1,
) -> Schedule:

    if hasattr(qubit_specifier, "name"):
        qubits = [qubit_specifier]
    else:
        qubits = [q for q in qubit_specifier]

    qubit_names = [qubit.name for qubit in qubits]

    qubit_e_names = [qubit.name for qubit in qubit_e]
    
    # ensure times is an iterable when passing floats.
    times = np.asarray(times)
    times = times.reshape(times.shape or (1,))
    
    schedule = Schedule("Pump T1", repetitions)

    for i, tau in enumerate(times):
        reset = schedule.add(Reset(*qubit_names), label=f"Reset {i}")

        for qubit_e in qubit_e_names:
            schedule.add(X(qubit_e), ref_op=reset, ref_pt="end")
        
        schedule.add(MarkerPulse(
                duration=tau,
                port="snail:switch",
            ), rel_time=-38e-9)
        
        schedule.add(IdlePulse(duration=38e-9))
        
        ro_pulse = schedule.add(Measure(*qubit_names, acq_index=i, acq_protocol=acq_protocol), label=f"Measurement {i}")
        schedule.add(IdlePulse(duration=4e-9), ref_op=ro_pulse, ref_pt="end")  # TWPA marker: compile pass

        schedule.add(IdlePulse(duration=4e-9), label=f"end {i}")

    return schedule

def pump_ramsey_sched(
    times: Union[np.ndarray, float],
    snail_drive: Instrument,
    qubit_specifier: BasicTransmonElement | Iterable[BasicTransmonElement],
    qubit_e: BasicTransmonElement | Iterable[BasicTransmonElement],
    artificial_detuning: float = 0,
    acq_protocol: Literal[
        "SSBIntegrationComplex", "ThresholdedAcquisition", "NumericalSeparatedWeightedIntegration"
    ] = "SSBIntegrationComplex",
    repetitions: int = 1,
) -> Schedule:

    if hasattr(qubit_specifier, "name"):
        qubits = [qubit_specifier]
    else:
        qubits = [q for q in qubit_specifier]

    qubit_names = [qubit.name for qubit in qubits]

    qubit_e_names = [qubit.name for qubit in qubit_e]
    
    # ensure times is an iterable when passing floats.
    times = np.asarray(times)
    times = times.reshape(times.shape or (1,))
    
    schedule = Schedule("Pump Ramsey", repetitions)

    for i, tau in enumerate(times):
        reset = schedule.add(Reset(*qubit_names), label=f"Reset {i}")

        for qubit_e in qubit_e_names:
            schedule.add(X90(qubit_e), ref_op=reset, ref_pt="end")
        
        schedule.add(MarkerPulse(
                duration=tau,
                port="snail:switch",
            ), ref_op=reset, ref_pt="end", rel_time=-38e-9)
        
        schedule.add(IdlePulse(duration=38e-9))
        
        # the phase of the second pi/2 phase progresses to propagate
        recovery_phase = np.rad2deg(2 * np.pi * artificial_detuning * tau)
        for qubit_e in qubit_e_names:
            schedule.add(
                Rxy(theta=90, phi=recovery_phase, qubit=qubit_e), ref_op=reset, ref_pt="end", rel_time=tau
            )

        ro_pulse = schedule.add(Measure(*qubit_names, acq_index=i, acq_protocol=acq_protocol), label=f"Measurement {i}")
        schedule.add(IdlePulse(duration=4e-9), ref_op=ro_pulse, ref_pt="end")  # TWPA marker: compile pass

        schedule.add(IdlePulse(duration=4e-9), label=f"end {i}")

    return schedule

def pump_t1_and_t2_sched(
    times: Union[np.ndarray, float],
    snail_drive: Instrument,
    qubit_specifier: BasicTransmonElement | Iterable[BasicTransmonElement],
    qubit_e: BasicTransmonElement | Iterable[BasicTransmonElement],
    case: Union[np.ndarray, int],
    acq_protocol: Literal[
        "SSBIntegrationComplex", "ThresholdedAcquisition", "NumericalSeparatedWeightedIntegration"
    ] = "SSBIntegrationComplex",
    repetitions: int = 1,
) -> Schedule:

    if hasattr(qubit_specifier, "name"):
        qubits = [qubit_specifier]
    else:
        qubits = [q for q in qubit_specifier]

    qubit_names = [qubit.name for qubit in qubits]

    qubit_e_names = [qubit.name for qubit in qubit_e]
    
    # ensure times is an iterable when passing floats.
    times = np.asarray(times)
    times = times.reshape(times.shape or (1,))
    
    schedule = Schedule("Pump T1 and T2", repetitions)

    for i, tau in enumerate(times):
        reset = schedule.add(Reset(*qubit_names), label=f"Reset {i}")
        
        if case == 1:
            for qubit_e in qubit_e_names:
                schedule.add(X(qubit_e), ref_op=reset, ref_pt="end")

            schedule.add(MarkerPulse(
                    duration=tau,
                    port="snail:switch",
                ), rel_time=-38e-9)
            
            schedule.add(IdlePulse(duration=38e-9))

            ro_pulse = schedule.add(Measure(*qubit_names, acq_index=i, acq_protocol=acq_protocol), label=f"Measurement {i}")


        elif case == 2:
            schedule.add(X90(qubit))

            schedule.add(MarkerPulse(
                    duration=tau / 2,
                    port="snail:switch",
                ), rel_time=-38e-9)
            schedule.add(IdlePulse(duration=38e-9))

            schedule.add(X(qubit))

            schedule.add(MarkerPulse(
                    duration=tau / 2,
                    port="snail:switch",
                ), rel_time=-38e-9)
            schedule.add(IdlePulse(duration=38e-9))

            schedule.add(X90(qubit))

            ro_pulse = schedule.add(Measure(qubit, acq_index=i, acq_protocol=acq_protocol), label=f"Measurement {i}")

        schedule.add(IdlePulse(duration=4e-9), ref_op=ro_pulse, ref_pt="end")  # TWPA marker: compile pass

        schedule.add(IdlePulse(duration=4e-9), label=f"end {i}")

    return schedule

def pump_RPM(
    qubit: BasicTransmonElement,
    case: int,
    angles: Union[np.ndarray, float],
    pump_frequency: Union[np.ndarray, float],
    pump_amp: Union[np.ndarray, float],
    pump_duration: Union[np.ndarray, float],
    snail_drive: Instrument,
    repetitions: int = 1,
    acq_protocol: Literal[
        "SSBIntegrationComplex", "ThresholdedAcquisition"
    ] = "SSBIntegrationComplex",
    e2f_amp: float | None = None,
    e2f_duration: float | None = None,
) -> Schedule:
    e2f_amp, e2f_duration = _e2f_pulse(qubit, e2f_amp, e2f_duration)

    qubit = qubit.name

    snail_drive.frequency(pump_frequency)
    snail_drive.power(pump_amp)
    
    schedule = Schedule(f"Rabi Population Measurement(TWPA)", repetitions)

    for i, angle in enumerate(angles):
        schedule.add(Reset(qubit), label=f"Reset {i}")

        schedule.add(MarkerPulse(
            duration=pump_duration,
            port="snail:switch",
        ),)

        schedule.add(IdlePulse(duration=100e-9))

        if case == 1:
            DRAG = schedule.add(
                DRAGPulse(
                    duration=e2f_duration,
                    G_amp=e2f_amp * angle/180,
                    D_amp=0,
                    port=f"{qubit}:fs",
                    clock=f"{qubit}.12",
                    phase=0,
                ),
                label=f"Theta Pulse {i}",
            )
            schedule.add(X(qubit))

        elif case == 2:
            schedule.add(X(qubit))
            DRAG = schedule.add(
                DRAGPulse(
                    duration=e2f_duration,
                    G_amp=e2f_amp * angle/180,
                    D_amp=0,
                    port=f"{qubit}:fs",
                    clock=f"{qubit}.12",
                    phase=0,
                ),
                label=f"Theta Pulse {i}",
            )
            schedule.add(X(qubit))
            
        else:
            raise ValueError(f"Sequence case ({case}) must be either 1 or 2.")
            
        ro_pulse = schedule.add(Measure(qubit, acq_index=i), label=f"Measurement {i}")
        schedule.add(IdlePulse(duration=4e-9), ref_op=ro_pulse, ref_pt="end")  # TWPA marker: compile pass

        schedule.add(IdlePulse(duration=4e-9), label=f"end {i}")
        
    return schedule

def cavity_charging(
    qubit: BasicTransmonElement,
    pulse_amp: Union[np.ndarray, float],
    frequency: float,
    port: str,
    clock: str,
    init_duration: float = 15e-6,
    repetitions: int = 1,
    acq_protocol: Literal[
        "SSBIntegrationComplex", "ThresholdedAcquisition", "NumericalSeparatedWeightedIntegration"
    ] = "SSBIntegrationComplex",
) -> Schedule:

    pi_duration = qubit.rxy.duration()
    qubit = qubit.name
    
    schedule = Schedule("Cavity Charging", repetitions)
    schedule.add_resource(ClockResource(name=clock, freq=frequency))

    for i, amp in enumerate(pulse_amp):
        schedule.add(Reset(qubit), label=f"Reset {i}")
        
        charging_pulse = schedule.add(
            SquarePulse(
                duration=pi_duration + init_duration,
                amp=amp,
                port=port,
                clock=clock,
            ),
            label=f"charging_pulse {i})",
        )

        schedule.add(X(qubit), ref_op=charging_pulse, ref_pt="start", rel_time=init_duration, label=f"pi {i}")
        # schedule.add(X(qubit), ref_op=charging_pulse, ref_pt="end", rel_time=200e-9, label=f"pi {i}")

        ro_pulse = schedule.add(
            Measure(qubit, acq_index=i, acq_protocol=acq_protocol),
            ref_pt="end",
            rel_time=5e-6,
            label=f"Measurement {i}",
        )
        schedule.add(IdlePulse(duration=4e-9), ref_op=ro_pulse, ref_pt="end")  # TWPA marker: compile pass

        schedule.add(IdlePulse(duration=4e-9), label=f"end {i}")

    return schedule


# ---------------------------------------------------------------------------------------------------------------------
# iSWAP / bSWAP with the pump gated by an external DG645 (the snail:switch marker only triggers it)
# ---------------------------------------------------------------------------------------------------------------------
def SNAIL_swap_dg645_sched(
    pump_duration: float,
    qubit_specifier: BasicTransmonElement | Iterable[BasicTransmonElement],
    qubit_e: BasicTransmonElement | Iterable[BasicTransmonElement],
    swap_type: Literal["iSWAP", "bSWAP"] = "iSWAP",
    dg_latency: float | None = None,
    pre_pump_buffer: float = 16e-9,
    post_pump_wait: float = 16e-9,
    acq_protocol: Literal[
        "SSBIntegrationComplex", "ThresholdedAcquisition", "NumericalSeparatedWeightedIntegration"
    ] = "ThresholdedAcquisition",
    repetitions: int = 1,
) -> Schedule:
    """iSWAP/bSWAP shot with the pump gated by an external DG645, not by the Qblox marker length.

    The DG645 sets the pump length (program it before the run, e.g. as the meas_ctrl settable); ``pump_duration`` is
    that length (one pulse or the whole train). The ``snail:switch`` marker is the trigger (rising edge) and is given
    the same length, so the timing table carries the gate: it starts ``dg_latency`` (trigger edge -> pump on the chip,
    on the 4 ns grid; pad the DG645 start delay to make it exact) before the pump should start. The pump therefore
    starts exactly ``pre_pump_buffer`` after the preparation gates end, whatever the latency, and Measure starts
    ``post_pump_wait`` after the pump ends. ``dg_latency`` must not exceed the duration of the preparation plus the
    buffer (the marker may overlap the preparation; with swap_type 'bSWAP' there is no preparation, so an idle after
    Reset anchors the gate). ``dg_latency`` defaults to :func:`qqea.schedules.settings.pump_latency` at call time
    (``settings.iSWAP_DELAY``, the one pump latency of every pump path).
    One acquisition per qubit (acq_index 0): use a non-batched ScheduleGettable.
    """
    if dg_latency is None:
        dg_latency = settings.pump_latency()
    qubits = [qubit_specifier] if hasattr(qubit_specifier, "name") else list(qubit_specifier)
    qubit_names = [qubit.name for qubit in qubits]
    qubit_e = [qubit_e] if hasattr(qubit_e, "name") else list(qubit_e)
    pump_duration = float(pump_duration)

    schedule = Schedule("SNAIL swap (DG645 gated)", repetitions)
    reset = schedule.add(Reset(*qubit_names), label="Reset")
    last = schedule.add(IdlePulse(duration=max(4e-9, dg_latency - pre_pump_buffer + 4e-9)), ref_op=reset, ref_pt="end")
    if swap_type == "iSWAP":
        for qe in qubit_e:
            last = schedule.add(X(qe.name), ref_op=last, ref_pt="end")
    gate = schedule.add(IdlePulse(duration=max(pump_duration, 4e-9)), ref_op=last, ref_pt="end",
                        rel_time=pre_pump_buffer, label="pump on chip")
    if pump_duration > 0:
        schedule.add(MarkerPulse(duration=pump_duration, port="snail:switch"), ref_op=gate, ref_pt="start",
                     rel_time=-dg_latency, label="DG645 trigger")
    ro_pulse = schedule.add(Measure(*qubit_names, acq_index=0, acq_protocol=acq_protocol), ref_op=gate, ref_pt="end",
                            rel_time=post_pump_wait, label="Measurement")
    schedule.add(IdlePulse(duration=4e-9), ref_op=ro_pulse, ref_pt="end")  # TWPA marker: compile pass
    schedule.add(IdlePulse(duration=4e-9), label="end")
    return schedule


def SNAIL_swap_dg645_timing_sched(
    probe_time: float,
    qubit_specifier: BasicTransmonElement | Iterable[BasicTransmonElement],
    qubit_e: BasicTransmonElement | Iterable[BasicTransmonElement],
    trigger_lead: float = 600e-9,
    readout_delay: float = 1.6e-6,
    trigger_duration: float = 100e-9,
    acq_protocol: Literal[
        "SSBIntegrationComplex", "ThresholdedAcquisition", "NumericalSeparatedWeightedIntegration"
    ] = "ThresholdedAcquisition",
    repetitions: int = 1,
) -> Schedule:
    """Locate the DG645-gated pump window in the Qblox timeline.

    The ``snail:switch`` trigger fires ``trigger_lead`` after Reset; X(qubit_e) is centred at ``probe_time`` relative
    to the trigger rising edge (negative = before the trigger); Measure starts ``readout_delay`` after the trigger
    edge. With a fixed DG645 pump window [t_on, t_off] the excitation swaps only for the part of the window after the
    X pulse, so the swapped population vs ``probe_time`` is flat before t_on, follows the swap curve backwards inside
    the window and drops to zero at t_off. Requires trigger_lead >= -min(probe_time) + X duration / 2 and
    readout_delay > max(probe_time) + X duration / 2. Non-batched (acq_index 0).
    """
    qubits = [qubit_specifier] if hasattr(qubit_specifier, "name") else list(qubit_specifier)
    qubit_names = [qubit.name for qubit in qubits]
    qubit_e = [qubit_e] if hasattr(qubit_e, "name") else list(qubit_e)
    probe_time = float(probe_time)

    schedule = Schedule("SNAIL swap DG645 timing", repetitions)
    reset = schedule.add(Reset(*qubit_names), label="Reset")
    trig = schedule.add(MarkerPulse(duration=trigger_duration, port="snail:switch"), ref_op=reset, ref_pt="end",
                        rel_time=trigger_lead, label="DG645 trigger")
    for qe in qubit_e:
        schedule.add(X(qe.name), ref_op=trig, ref_pt="start", rel_time=probe_time - qe.rxy.duration() / 2)
    ro_pulse = schedule.add(Measure(*qubit_names, acq_index=0, acq_protocol=acq_protocol), ref_op=trig, ref_pt="start",
                            rel_time=readout_delay, label="Measurement")
    schedule.add(IdlePulse(duration=4e-9), ref_op=ro_pulse, ref_pt="end")  # TWPA marker: compile pass
    schedule.add(IdlePulse(duration=4e-9), label="end")
    return schedule


# ---------------------------------------------------------------------------------------------------------------------
# Multi-qubit active reset test (qqea.schedules.active_reset.add_active_reset, the "quantify" engine). Feedback
# schedules must be run with run_schedule_direct: without ic.stop() before and after, and the feedback sequencers
# cleaned up, the next schedule on another readout port can hang ("Sequencer 0 did not stop").
# ---------------------------------------------------------------------------------------------------------------------
def active_reset_test_sched(
    qubits: Iterable[BasicTransmonElement],
    prepared_states: Iterable[Iterable[int]],
    rounds: int = 3,
    wait: float | dict[str, float] = 2e-6,
    settle: float = 1e-6,
    final_delay: float = 1e-6,
    repetitions: int = 1,
) -> Schedule:
    """Test the multi-qubit active reset on prepared computational basis states.

    For each entry of ``prepared_states`` (a tuple with 0/1 per qubit, in the order of ``qubits``): passive ``Reset``,
    ``X`` on the qubits prepared in 1, ``rounds`` of :func:`qqea.schedules.active_reset.add_active_reset`,
    ``final_delay``, then a thresholded readout of all qubits (``BinMode.AVERAGE``, acq_index = state index, each
    qubit's own acq_channel), staggered by ``settings.READOUT_TRIGGER_STAGGER`` per qubit so their feedback triggers do
    not collide. The final reads give P(read 1) per qubit after the reset; the reset-round reads land on
    ``RESET_ACQ_CHANNEL_OFFSET + acq_channel`` with acq_index ``state_index * rounds + round``.
    Run it with :func:`run_schedule_direct`. A ``final_delay`` of several resonator decay times keeps the last reset
    readout's resonator field from biasing the final readout.
    """
    qubits = list(qubits)
    names = [qubit.name for qubit in qubits]
    stagger = settings.READOUT_TRIGGER_STAGGER
    schedule = Schedule(f"Active reset test {names} x{rounds}", repetitions)
    for i, state in enumerate(prepared_states):
        reset = schedule.add(Reset(*names), label=f"Reset {i}")
        for qubit, s in zip(qubits, state):
            if s:
                schedule.add(X(qubit.name), ref_op=reset, ref_pt="end", label=f"prep {i} {qubit.name}")
        prep_end = schedule.add(IdlePulse(duration=max(q.rxy.duration() for q in qubits) + 4e-9), ref_op=reset,
                                ref_pt="end", label=f"prep end {i}")
        last = add_active_reset(schedule, qubits, rounds=rounds, wait=wait, settle=settle,
                                acq_index_offset=i * rounds, ref_op=prep_end, label=f"AR{i}")
        first = None
        for j, qubit in enumerate(qubits):
            if first is None:
                kwargs = dict(ref_op=last, ref_pt="end", rel_time=final_delay)
            else:
                kwargs = dict(ref_op=first, ref_pt="start", rel_time=j * stagger)
            op = schedule.add(
                Measure(qubit.name, acq_protocol="ThresholdedAcquisition", acq_channel=qubit.measure.acq_channel(),
                        acq_index=i, bin_mode=BinMode.AVERAGE),
                label=f"final {i} {qubit.name}", **kwargs,
            )
            first = first or op
        schedule.add(IdlePulse(duration=4e-9), ref_op=op, ref_pt="end", label=f"end {i}")
    return schedule


def run_schedule_direct(
    schedule: Schedule,
    quantum_device: QuantumDevice,
    instrument_coordinator: InstrumentCoordinator,
    cluster: Instrument | None = None,
    timeout: float = 60,
):
    """Compile and run ``schedule`` on the instrument coordinator directly and return the acquisitions.

    Calls ``instrument_coordinator.stop()`` before and after the run (without it a following schedule on another
    readout port hangs after feedback schedules) and, if ``cluster`` is given, stops any sequencer still running and
    switches the thresholded-acquisition triggers off (public QCoDeS parameters only).
    """
    compiled = SerialCompiler(name="compiler").compile(
        schedule=schedule, config=quantum_device.generate_compilation_config()
    )
    try:
        instrument_coordinator.stop()
        instrument_coordinator.prepare(compiled)
        instrument_coordinator.start()
        instrument_coordinator.wait_done(timeout_sec=timeout)
        return instrument_coordinator.retrieve_acquisition()
    finally:
        try:
            instrument_coordinator.stop()
        finally:
            if cluster is not None:
                for module in cluster.modules:
                    if not module.present():
                        continue
                    for seq in module.sequencers:
                        if str(getattr(seq.get_sequencer_status(), "state", "")).upper().endswith("RUNNING"):
                            seq.stop_sequencer()
                        if "thresholded_acq_trigger_en" in seq.parameters and seq.thresholded_acq_trigger_en():
                            seq.thresholded_acq_trigger_en(False)
