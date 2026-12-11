"""readout_freq_excitation_schedule compiles on the device snapshot: per frequency a |g> readout, a second readout of the same
shot after the gap, and a |e> readout, all single-shot complex (APPEND), acq_index 3i, 3i+1, 3i+2."""
import numpy as np


def test_three_readouts_per_frequency(device):
    from quantify_scheduler.backends import SerialCompiler

    from qqea.experiments.runners import readout_freq_excitation_schedule

    q = device.q1
    f0 = q.clock_freqs.readout()
    freqs = f0 + 25e3 * np.arange(-2, 3)
    sched = readout_freq_excitation_schedule(q, freqs, gap=5e-6, repetitions=10)
    acq = []
    for key, sch in sched.schedulables.items():
        op = sched.operations[sch["operation_id"]]
        for a in op.data.get("acquisition_info", []) or []:
            acq.append((a["acq_index"], a["protocol"], str(a["bin_mode"])))
        if op.data.get("gate_info", {}).get("operation_type") == "measure":
            info = op.data["gate_info"]
            acq.append((info["acq_index"], info["acq_protocol"], str(info["bin_mode"])))
    idx = sorted(a[0] for a in acq)
    assert idx == list(range(3 * freqs.size))
    assert all(a[1] == "SSBIntegrationComplex" for a in acq) and all("append" in a[2].lower() for a in acq)
    SerialCompiler("c").compile(sched, config=device.qd.generate_compilation_config())
