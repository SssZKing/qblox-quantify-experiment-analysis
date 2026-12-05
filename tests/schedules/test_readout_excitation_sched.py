"""readout_excitation_sched compiles on the device snapshot: one tone per frequency on the readout port (NCO set and
reset around it), a no-tone reference last, one thresholded readout per point."""
import numpy as np


def _programs(compiled):
    """Q1ASM program text of every sequencer in the compiled instructions."""
    out = []

    def walk(o):
        if hasattr(o, "sequence") and isinstance(o.sequence, dict):
            out.append(o.sequence.get("program", ""))
        elif hasattr(o, "items"):
            for v in o.values():
                walk(v)

    walk(compiled.compiled_instructions)
    return out


def test_compiles_with_tones_and_a_reference(device):
    from quantify_scheduler.backends import SerialCompiler

    from qqea.schedules.single_qubit import readout_excitation_sched

    q = device.q1
    f0 = q.clock_freqs.readout()
    freqs = np.append(f0 + 25e3 * np.arange(-2, 3), f0)
    sched = readout_excitation_sched(freqs, q, repetitions=10)
    labels = list(sched.schedulables)
    assert sum(k.startswith("tone ") for k in labels) == freqs.size - 1
    assert sum(k.startswith("set_freq ") for k in labels) == sum(k.startswith("reset_freq ") for k in labels) == freqs.size - 1
    assert sum(k.startswith("no tone ") for k in labels) == 1
    assert sum(k.startswith("Measurement ") for k in labels) == freqs.size
    tone = sched.operations[sched.schedulables["tone 0"]["operation_id"]]
    assert tone.data["pulse_info"][0]["port"] == q.ports.readout()
    assert tone.data["pulse_info"][0]["amp"] == q.measure.pulse_amp()
    comp = SerialCompiler("c").compile(sched, config=device.qd.generate_compilation_config())
    progs = _programs(comp)
    assert sum(p.count("set_freq") for p in progs) >= 2 * (freqs.size - 1)
