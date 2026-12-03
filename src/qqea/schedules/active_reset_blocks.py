"""Start, readout and run of one block (circuit) of the tomography and GST builders, with or without active reset.

``settings.ACTIVE_RESET`` (read at call time) selects passive ``Reset`` (None) or one of the two active-reset engines
of :mod:`qqea.schedules.active_reset` (``"quantify"``: ``add_active_reset``; ``"q1asm"``: ``add_simultaneous_reset``
and ``run_with_feedback``). See the comment on ``ACTIVE_RESET`` in :mod:`qqea.schedules.settings`.
"""

from __future__ import annotations

import numpy as np
from quantify_scheduler.operations import IdlePulse, Measure, Reset

from qqea.schedules import active_reset as arq
from qqea.schedules import settings
from qqea.schedules.active_reset import add_active_reset

# Compiled X / readout templates of the q1asm engine, keyed on the calibration values they depend on.
_AR_TEMPLATE_CACHE = {}


def _ar_engine():
    return None if settings.ACTIVE_RESET is None else settings.ACTIVE_RESET.get("engine", "quantify")


def _ar_templates(qubits, quantum_device):
    """Compiled X and readout templates for the q1asm engine, cached on the calibration values they depend on."""
    x_data, ro_data = {}, {}
    for q in qubits:
        key = (q.name, q.rxy.amp180(), q.rxy.motzoi(), q.rxy.duration(), q.measure.pulse_amp(),
               q.measure.pulse_duration(), q.measure.acq_delay(), q.measure.integration_time(),
               q.clock_freqs.readout())          # the readout template records the RO / NCO frequency (reset_ro_freq)
        if key not in _AR_TEMPLATE_CACHE:
            _AR_TEMPLATE_CACHE[key] = (arq.x_pulse_q1asm_data(q, quantum_device), arq.readout_q1asm_data(q, quantum_device))
        x_data[q.name], ro_data[q.name] = _AR_TEMPLATE_CACHE[key]
    return x_data, ro_data


def _block_reset(sched, cfg, acq_idx, bin_mode):
    """Start of one block: passive Reset, or (ACTIVE_RESET) lead idle + active reset rounds + post idle.

    Returns the operation the block's ResetClockPhase is referenced to.
    """
    ar = settings.ACTIVE_RESET
    if ar is None:
        return sched.add(Reset(*cfg["qubit_names"]))
    lead = sched.add(IdlePulse(duration=ar.get("lead", 5e-6)))
    if _ar_engine() == "q1asm":
        x_data, ro_data = _ar_templates(cfg["qubits"], ar["quantum_device"])
        last = arq.add_simultaneous_reset(
            sched, cfg["qubits"], x_data, rounds=ar["rounds"], wait=ar["wait"], settle=ar.get("settle", 0.2e-6),
            ref_op=lead, label=f"AR{acq_idx}", ro_data=ro_data, layout=ar.get("layout", "interleaved"),
            reset_ro_freq=ar.get("reset_ro_freq"),
        )
    else:
        last = add_active_reset(
            sched, cfg["qubits"], rounds=ar["rounds"], wait=ar["wait"], settle=ar.get("settle", 1e-6),
            acq_index_offset=acq_idx * (ar["rounds"] + 1), ref_op=lead, label=f"AR{acq_idx}", bin_mode=bin_mode,
            own_channel=True,
        )
    return sched.add(IdlePulse(duration=ar.get("post", 5e-6)), ref_op=last, ref_pt="end")


def _block_measure(sched, qubit_names, acq_idx, acq_protocol, bin_mode):
    """Readout of one block: multiplexed Measure, or (ACTIVE_RESET) per-qubit readouts staggered by
    READOUT_TRIGGER_STAGGER (feedback-enabled readout sequencers send a trigger on every thresholded acquisition).
    Returns the first readout operation."""
    ar = settings.ACTIVE_RESET
    if ar is None:
        return sched.add(Measure(*qubit_names, acq_index=acq_idx, acq_protocol=acq_protocol, bin_mode=bin_mode))
    # quantify engine: the reset reads share the channel, the block's readout takes the next index in time order
    idx = acq_idx if _ar_engine() == "q1asm" else acq_idx * (ar["rounds"] + 1) + ar["rounds"]
    first = op = None
    for j, name in enumerate(qubit_names):
        kwargs = {} if first is None else dict(ref_op=first, ref_pt="start", rel_time=j * settings.READOUT_TRIGGER_STAGGER)
        op = sched.add(Measure(name, acq_index=idx, acq_protocol=acq_protocol, bin_mode=bin_mode), **kwargs)
        first = first or op
    sched.add(IdlePulse(duration=4e-9), ref_op=op, ref_pt="end")
    return first


def _block_schedule_end(sched, cfg, bin_mode):
    """Hook at the end of a block schedule (nothing needed at present: the q1asm engine's scratch acquisition index is
    inserted into the compiled program by active_reset.run_with_feedback)."""
    return None


def _run_block_schedule(sched, cfg, n_blocks, instrument_coordinator, quantum_device, timeout):
    """Compile and run a block schedule; with ACTIVE_RESET return the data in the passive-reset format."""
    from quantify_scheduler.backends import SerialCompiler
    import xarray as xr
    engine = _ar_engine()
    if engine == "q1asm":
        return arq.run_with_feedback(sched, quantum_device, instrument_coordinator, settings.ACTIVE_RESET["cluster"], cfg["qubits"],
                                     timeout=timeout)
    compiled_schedule = SerialCompiler(name="compiler").compile(
        schedule=sched, config=quantum_device.generate_compilation_config()
    )
    if engine is None:
        instrument_coordinator.prepare(compiled_schedule)
        instrument_coordinator.start()
        instrument_coordinator.wait_done(timeout_sec=timeout)
        return instrument_coordinator.retrieve_acquisition()
    # quantify engine: ic.stop() before and after (else the next schedule on another readout port hangs); keep per
    # channel only the blocks' readouts (index i * (rounds + 1) + rounds), relabelled 0..n-1
    try:
        instrument_coordinator.stop()
        instrument_coordinator.prepare(compiled_schedule)
        instrument_coordinator.start()
        instrument_coordinator.wait_done(timeout_sec=timeout)
        acq = instrument_coordinator.retrieve_acquisition()
    finally:
        instrument_coordinator.stop()
    stride = settings.ACTIVE_RESET["rounds"] + 1
    out = {}
    for ch in acq.data_vars:
        da = acq[ch]
        dim = [d for d in da.dims if str(d).startswith("acq_index")][0]
        sel = np.arange(n_blocks) * stride + stride - 1
        out[ch] = da.sel({dim: sel}).assign_coords({dim: np.arange(n_blocks)})
    return xr.Dataset(out, attrs=acq.attrs)
