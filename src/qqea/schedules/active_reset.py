"""Multi-qubit active reset: quantify ConditionalOperation rounds and hand-written conditional Q1ASM.

Two engines, selected by ``settings.ACTIVE_RESET["engine"]`` in the tomography / GST builders
(:mod:`qqea.schedules.active_reset_blocks`):

``"quantify"`` -- :func:`add_active_reset`. Custom version of quantify's ConditionalReset: thresholded Measure
with a per-qubit feedback trigger, then a conditional X after TRIGGER_DELAY + a per-qubit wait (the resonator must ring down
first, a few resonator decay times 1/kappa). Direct instrument-coordinator runs must stop the
instrument coordinator before and after (``ic.stop()``, feedback sequencers cleaned), otherwise the next schedule on another
readout port hangs ("Sequencer 0 did not stop").

``"q1asm"`` -- :func:`add_simultaneous_reset` + :func:`run_with_feedback`.
quantify-scheduler 0.23 only allows one open conditional acquisition, so ``add_active_reset`` has to
interleave the qubits (one feedback readout and conditional X after the other, so a round lasts the sum of the qubits'
readout and wait times).
The Qblox hardware can do more: every readout sequencer writes its thresholded result to its own trigger address, and
a control sequencer's ``set_cond`` can test any mask of addresses with OR / NOR / AND / NAND / XOR / XNOR. This engine
builds that directly:

* readout: plain thresholded ``Measure`` operations (no ``feedback_trigger_label``, so quantify's check does not
  apply), the qubits staggered by ``settings.READOUT_TRIGGER_STAGGER`` so their triggers do not collide;
* conditional pulse: one ``InlineQ1ASM`` block per qubit on its ``<qubit>:mw`` / ``<qubit>.01`` sequencer with the
  same instructions quantify generates for ``ConditionalOperation(X)`` (latch reset at the start of the acquisition,
  ``set_cond`` / X / else-wait), but with a free choice of trigger mask and logic operator;
* trigger settings: quantify does not set them for plain readouts, so ``run_with_feedback`` sets, after
  ``prepare`` and before ``start``, ``thresholded_acq_trigger_en/address/invert`` on each readout sequencer and
  ``trigger<N>_count_threshold`` / ``trigger<N>_threshold_invert`` on each control sequencer (public QCoDeS
  parameters), and switches the readout triggers off again afterwards.

Schedules built with the q1asm engine must be run with ``run_with_feedback`` (the trigger settings are not part of the
compiled schedule), so they do not work through ``ScheduleGettable`` / ``meas_ctrl``.
"""

from __future__ import annotations

import re

from quantify_scheduler import Schedule
from quantify_scheduler.backends.graph_compilation import SerialCompiler
from quantify_scheduler.backends.qblox.constants import TRIGGER_DELAY
from quantify_scheduler.backends.qblox.operations.control_flow_library import ConditionalOperation
from quantify_scheduler.backends.qblox.operations.inline_q1asm import InlineQ1ASM
from quantify_scheduler.enums import BinMode
from quantify_scheduler.operations.gate_library import Measure, Reset, X
from quantify_scheduler.operations.pulse_library import IdlePulse

from qqea.schedules import settings

# ---------------------------------------------------------------------------------------------------------------------
# "quantify" engine
# ---------------------------------------------------------------------------------------------------------------------
RESET_ACQ_CHANNEL_OFFSET = 10  # reset-round reads go to acq_channel = this + qubit.measure.acq_channel()


def _per_qubit(value, qubit_name):
    return value[qubit_name] if isinstance(value, dict) else value


def add_active_reset(
    schedule: Schedule,
    qubits,
    rounds: int = 3,
    wait=2e-6,
    settle: float = 1e-6,
    acq_index_offset: int = 0,
    ref_op=None,
    twpa_marker: bool = False,
    label: str = "AR",
    bin_mode=BinMode.AVERAGE,
    own_channel: bool = False,
):
    """Append ``rounds`` rounds of multi-qubit active reset on ``qubits``.

    Each round treats the qubits one after another: a thresholded ``Measure`` with the qubit's own feedback trigger
    (``feedback_trigger_label`` = qubit name), then a conditional ``X`` starting ``TRIGGER_DELAY + wait[q]`` after
    that readout ends; the next qubit's readout starts together with this conditional X. The round ends ``settle``
    after the last qubit's conditional X.

    The qubits are interleaved, not read out simultaneously, because quantify-scheduler 0.23 (qblox backend) only
    allows one open conditional acquisition: every feedback label must be used by its conditional operation before
    the next conditional acquisition starts. A side benefit: a qubit's next reset readout comes a full round later,
    after its resonator has rung down, so the previous readout's field does not bias it.

    Parameters
    ----------
    schedule : Schedule
        Schedule to append to.
    qubits : Iterable[BasicTransmonElement]
        Qubits to reset (their readouts must be on separate sequencers, as for multiplexed readout).
    rounds : int
        Number of reset rounds.
    wait : float or dict
        Extra wait after the trigger delay before the conditional X, in s; one value for all qubits or
        ``{qubit_name: wait}``.
    settle : float
        Idle after the last conditional X of each round, in s.
    acq_index_offset : int
        First acq_index for the reset-round reads (round k uses ``acq_index_offset + k``). Use different offsets when
        the schedule contains several reset blocks.
    ref_op : Operation or None
        Operation the first round starts after (default: the last operation in the schedule).
    twpa_marker : bool
        Ignored, kept for compatibility: the TWPA pump marker of every readout comes from the compile pass of
        ``qqea.schedules.twpa.install_twpa_measure``.
    label : str
        Prefix for operation labels.
    bin_mode : BinMode or str
        Bin mode of the reset-round reads. It must equal the bin mode of every other acquisition on the same readout
        sequencer (quantify requires one bin mode per sequencer), e.g. ``"append"`` inside GST / tomography schedules.
        With APPEND every shot uses ``1 + rounds`` bins per qubit; a sequencer holds 131072 bins, so
        circuits x shots x (1 + rounds) must stay below that per batch.
    own_channel : bool
        Put the reset-round reads on each qubit's own acq_channel instead of ``RESET_ACQ_CHANNEL_OFFSET + channel``.
        Needed with APPEND: quantify cannot retrieve APPEND data from two acq_channels on one sequencer. The caller
        must then interleave the acq_index values in time order with its other readouts (APPEND data comes back in
        time order), e.g. circuit i: reset reads ``i * (rounds + 1) + k``, its readout ``i * (rounds + 1) + rounds``.

    Returns
    -------
    The last operation added (the settle idle of the last round), to use as ``ref_op`` for what follows.

    Notes
    -----
    Reset-round results (thresholded, ``bin_mode``) go to acq_channel ``RESET_ACQ_CHANNEL_OFFSET +
    qubit.measure.acq_channel()``.
    """
    qubits = list(qubits)
    last, last_pt, last_rel = ref_op, "end", 0.0
    for k in range(rounds):
        for qubit in qubits:
            kwargs = {} if last is None else dict(ref_op=last, ref_pt=last_pt, rel_time=last_rel)
            meas = schedule.add(
                Measure(
                    qubit.name,
                    acq_protocol="ThresholdedAcquisition",
                    feedback_trigger_label=qubit.name,
                    acq_channel=(0 if own_channel else RESET_ACQ_CHANNEL_OFFSET) + qubit.measure.acq_channel(),
                    acq_index=acq_index_offset + k,
                    bin_mode=bin_mode,
                ),
                label=f"{label} {k} meas {qubit.name}",
                **kwargs,
            )
            # twpa_marker kept for compatibility: the TWPA marker now comes from qqea.schedules.twpa.install_twpa_measure
            cond = schedule.add(
                ConditionalOperation(body=X(qubit.name), qubit_name=qubit.name),
                ref_op=meas, ref_pt="end", rel_time=TRIGGER_DELAY + _per_qubit(wait, qubit.name),
                label=f"{label} {k} cond X {qubit.name}",
            )
            # the next qubit's readout starts with this conditional X (its label is then used)
            last, last_pt, last_rel = cond, "start", 4e-9
        last = schedule.add(IdlePulse(duration=settle), ref_op=cond, ref_pt="end", label=f"{label} {k} settle")
        last_pt, last_rel = "end", 0.0
    return last


# ---------------------------------------------------------------------------------------------------------------------
# "q1asm" engine
# ---------------------------------------------------------------------------------------------------------------------
# Trigger network address of each qubit's readout result (1..15).
DEFAULT_ADDRESSES = {"qubit1": 1, "qubit2": 2}
# set_cond operators; the else branch uses the complementary operator (op ^ 1).
OPERATORS = {"OR": 0, "NOR": 1, "AND": 2, "NAND": 3, "XOR": 4, "XNOR": 5}
# Waveform indices used for the inline X (must not clash with quantify's own indices, which start at 0).
_WF_INDEX_I, _WF_INDEX_Q = 1000, 1001
# The latch is reset this long after the readout operation starts (the acquisition starts at acq_delay; quantify
# resets 4 ns after that).
_LATCH_RESET_AFTER_ACQ_START = 4e-9
# Inline X block: play (4) + wait 96 under the condition, wait 96 under the complementary one, each branch 104 ns
# (a real-time instruction whose condition is false takes the 4 ns else-duration instead).
_COND_BLOCK = 104e-9


def _ns(t: float) -> int:
    return int(round(t * 1e9))


def x_pulse_q1asm_data(qubit, quantum_device) -> dict:
    """Waveforms, gains and play order of the qubit's calibrated X pulse as quantify compiles it.

    Compiles a one-X schedule and copies the two waveforms and the ``set_awg_gain`` values of the
    ``<qubit>:mw`` sequencer, so the inline X is sample-for-sample the X used everywhere else.

    Returns
    -------
    dict
        ``{"wave_I": list, "wave_Q": list, "gain_I": int, "gain_Q": int, "duration_ns": int}``.
    """
    sched = Schedule(f"X template {qubit.name}", repetitions=1)
    sched.add(Reset(qubit.name))
    sched.add(X(qubit.name))
    comp = SerialCompiler(name="xtemplate").compile(schedule=sched, config=quantum_device.generate_compilation_config())
    for module in comp.compiled_instructions.values():
        if not isinstance(module, dict):
            continue
        for mod_data in module.values():
            if not isinstance(mod_data, dict) or "sequencers" not in mod_data:
                continue
            for seq in mod_data["sequencers"].values():
                program = seq.sequence["program"]
                if f"play X {qubit.name}" not in program:
                    continue
                gain = re.search(r"set_awg_gain\s+(-?\d+),(-?\d+)", program)
                play = re.search(r"play\s+(\d+),(\d+),\d+\s+# play X", program)
                waves = {wf["index"]: wf["data"] for wf in seq.sequence["waveforms"].values()}
                i_idx, q_idx = int(play.group(1)), int(play.group(2))
                out = {"duration_ns": _ns(qubit.rxy.duration())}
                # quantify's inline-Q1ASM parser rejects negative immediates, so a negative gain is moved into the
                # waveform sign (output = gain x waveform, identical)
                for path, idx, g in (("I", i_idx, int(gain.group(1))), ("Q", q_idx, int(gain.group(2)))):
                    sign = -1 if g < 0 else 1
                    out[f"wave_{path}"] = [sign * float(x) for x in waves[idx]]
                    out[f"gain_{path}"] = sign * g
                return out
    raise RuntimeError(f"Could not find the compiled X of {qubit.name}.")


# The inline reset readouts acquire into bin 0 of this acquisition index on the readout sequencer. Quantify's inline
# parser cannot express it (an inline 'acquire' operand is translated as an acq_channel, and quantify's APPEND mode
# sizes every acquisition index of a sequencer for all its acquisitions), so the inline program contains a placeholder
# 'wait 4' tagged SCRATCH_TAG and run_with_feedback swaps it for 'acquire SCRATCH_ACQ_INDEX,0,4' and registers a 1-bin
# index in the compiled program before prepare. Bin use is then exactly that of the passive schedule.
SCRATCH_ACQ_INDEX = 31
SCRATCH_TAG = "SAR_SCRATCH_ACQ"
_WF_INDEX_RO_TAIL = 1002          # 4-sample tail of the inline readout pulse


def readout_q1asm_data(qubit, quantum_device) -> dict:
    """Readout pulse of the qubit's thresholded ``Measure`` as quantify compiles it, for an inline copy.

    Compiles a one-Measure schedule and reads, from the ``<qubit>:res`` sequencer program, the square-pulse offset,
    the wait before ``acquire`` (acquisition delay), the wait after it and the 4 ns tail (offset off + ``play`` of a
    4-sample waveform). The inline readout repeats these instructions but acquires into the scratch bin.

    Returns
    -------
    dict
        ``{"offs_I", "offs_Q", "gain_I", "gain_Q", "pre_wait_ns", "post_wait_ns", "tail": list, "duration_ns",
        "if_hz", "ro_freq_hz"}``; ``duration_ns`` is the Measure operation duration (acq_delay + integration_time),
        ``if_hz`` the sequencer's NCO (intermediate) frequency and ``ro_freq_hz`` the readout clock frequency it belongs
        to (needed to retune the reset readout, see ``add_simultaneous_reset(reset_ro_freq=...)``).
    """
    sched = Schedule(f"RO template {qubit.name}", repetitions=1)
    sched.add(Reset(qubit.name))
    sched.add(Measure(qubit.name, acq_protocol="ThresholdedAcquisition"))
    comp = SerialCompiler(name="rotemplate").compile(schedule=sched, config=quantum_device.generate_compilation_config())
    target_if = None
    for cluster in comp.compiled_instructions.values():
        if not isinstance(cluster, dict):
            continue
        for mod_data in cluster.values():
            if not isinstance(mod_data, dict) or "sequencers" not in mod_data:
                continue
            for seq in mod_data["sequencers"].values():
                program = seq.sequence["program"]
                if "acquire" not in program:
                    continue
                lines = [ln.split("#")[0].strip() for ln in program.splitlines()]
                i_acq = [i for i, ln in enumerate(lines) if ln.startswith("acquire")][0]
                offs = [ln for ln in lines[:i_acq] if ln.startswith("set_awg_offs")][-1]
                pre = [ln for ln in lines[:i_acq] if ln.startswith("wait")][-1]
                post = [ln for ln in lines[i_acq + 1:] if ln.startswith("wait")][0]
                gain = [ln for ln in lines[i_acq + 1:] if ln.startswith("set_awg_gain")][0]
                o_i, o_q = (int(x) for x in offs.split()[1].split(","))
                g_i, g_q = (int(x) for x in gain.split()[1].split(","))
                tail = list(list(seq.sequence["waveforms"].values())[0]["data"])
                if min(o_i, o_q, g_i, g_q) < 0:
                    raise NotImplementedError("negative readout offset/gain (inline parser rejects negative immediates)")
                return {
                    "offs_I": o_i, "offs_Q": o_q, "gain_I": g_i, "gain_Q": g_q,
                    "pre_wait_ns": int(pre.split()[1]), "post_wait_ns": int(post.split()[1]), "tail": tail,
                    "duration_ns": _ns(qubit.measure.acq_delay() + qubit.measure.integration_time()),
                    "if_hz": None if getattr(seq, "modulation_freq", None) is None else float(seq.modulation_freq),
                    "ro_freq_hz": float(qubit.clock_freqs.readout()),
                }
    raise RuntimeError(f"Could not find the compiled readout of {qubit.name}.")


def _nco_steps(freq_hz: float) -> int:
    """Q1ASM ``set_freq`` argument: NCO frequency in 0.25 Hz steps (non-negative here: the inline parser rejects
    negative immediates)."""
    steps = int(round(freq_hz * 4))
    if steps < 0:
        raise NotImplementedError("negative NCO frequency in an inline readout (parser rejects negative immediates)")
    return steps


def _readout_program(ro: dict, freq_hz: float | None = None) -> str:
    """Inline copy of quantify's readout: reset_ph, offset on, acquisition placeholder (swapped for an acquire into the
    scratch bin by run_with_feedback), offset off + 4 ns tail.

    ``freq_hz`` (absolute readout frequency, Hz): play and demodulate this readout at that frequency instead of the
    readout clock (``set_freq`` before the tone, the original NCO frequency restored in the last 4 ns of the operation,
    after the integration window). The sequencer's rotation and threshold stay those of the circuit readout."""
    used = 4 + ro["pre_wait_ns"] + 4 + ro["post_wait_ns"] + 4
    pad = ro["duration_ns"] - used
    retune = freq_hz is not None and abs(freq_hz - ro["ro_freq_hz"]) > 0.5
    if retune and (ro.get("if_hz") is None or pad < 8):
        raise ValueError("cannot retune this readout (no NCO frequency in the template or no room to restore it)")
    lines = [f"set_freq {_nco_steps(ro['if_hz'] + freq_hz - ro['ro_freq_hz'])}"] if retune else []
    lines += [
        "reset_ph",
        f"set_awg_offs {ro['offs_I']},{ro['offs_Q']}",
        "upd_param 4",
        f"wait {ro['pre_wait_ns']}",
        f"wait 4 # {SCRATCH_TAG}",
        f"wait {ro['post_wait_ns']}",
        "set_awg_offs 0,0",
        f"set_awg_gain {ro['gain_I']},{ro['gain_Q']}",
        f"play {_WF_INDEX_RO_TAIL},{_WF_INDEX_RO_TAIL},4",
    ]
    if retune:
        lines += [f"wait {pad - 4}", f"set_freq {_nco_steps(ro['if_hz'])}", "upd_param 4"]
    elif pad >= 4:
        lines.append(f"wait {pad}")
    elif pad != 0:
        raise ValueError(f"readout template does not fit its duration ({pad} ns left)")
    return "\n".join(lines)


def _cond_program(mask: int, operator: int, gain_I: int, gain_Q: int, x_ns: int, wait_ns: int, latch_en: bool) -> str:
    """Q1ASM of one conditional X: latch reset, wait, two-branch conditional block (total = 8 + wait + 104 ns)."""
    tail = x_ns - 4
    lines = []
    lines.append("set_latch_en 1,4" if latch_en else "wait 4")
    lines += [
        "latch_rst 4",
        f"wait {wait_ns}",
        f"set_cond 1,{mask},{operator},4",
        f"set_awg_gain {gain_I},{gain_Q}",
        f"play {_WF_INDEX_I},{_WF_INDEX_Q},4",
        f"wait {tail}",
        f"set_cond 1,{mask},{operator ^ 1},4",
        f"wait {tail}",
        "set_cond 0,0,0,0",
    ]
    return "\n".join(lines)


def add_simultaneous_reset(
    schedule: Schedule,
    qubits,
    x_data: dict,
    rounds: int = 3,
    wait=2e-6,
    settle: float = 0.2e-6,
    stagger: float | None = None,
    addresses: dict | None = None,
    condition: dict | None = None,
    acq_index_offset: int = 0,
    bin_mode=BinMode.AVERAGE,
    own_channel: bool = False,
    ref_op=None,
    label: str = "SAR",
    ro_data: dict | None = None,
    layout: str = "interleaved",
    reset_ro_freq: dict | None = None,
):
    """Append ``rounds`` rounds of multi-qubit active reset on ``qubits`` with hand-written conditional playback.

    Each qubit: a thresholded readout, and on its control sequencer an ``InlineQ1ASM`` block that resets the trigger
    latch at the start of that qubit's acquisition and plays its X at ``TRIGGER_DELAY + wait[q]`` after that
    readout ends if the condition holds. ``layout="interleaved"`` (default): the next qubit's readout starts when the
    previous qubit's X starts, so no readout tone runs between a qubit's decision and its X (a readout tone can
    de-excite the other qubit, which makes overlapping rounds reset worse).
    ``layout="staggered"``: all readouts of a round start ``stagger`` apart and every X waits for its own result;
    needed for joint conditions. The round ends ``settle`` after the last conditional block.

    Parameters
    ----------
    schedule : Schedule
        Schedule to append to.
    qubits : Iterable[BasicTransmonElement]
        Qubits to reset.
    x_data : dict
        ``{qubit_name: x_pulse_q1asm_data(qubit, quantum_device)}``.
    rounds : int
        Number of reset rounds.
    wait : float or dict
        Wait after ``TRIGGER_DELAY`` before the conditional X (resonator ring-down), one value or ``{qubit_name: s}``.
    settle : float
        Idle after the last conditional block of each round, in s.
    stagger : float
        ``layout="staggered"`` only: start offset between consecutive qubits' readouts (>= 0.5 us, or their
        triggers collide), in s. Default (None): ``settings.READOUT_TRIGGER_STAGGER`` at call time.
    addresses : dict or None
        Trigger address of each qubit's readout result (default ``DEFAULT_ADDRESSES``). ``run_with_feedback`` must be
        given the same mapping.
    condition : dict or None
        ``{qubit_name: (list_of_qubit_names, operator_name)}``: the X of that qubit plays if the operator over those
        qubits' "read 1" results is true. Default: each qubit on its own result with ``"OR"``. Joint conditions
        (several qubits) need ``layout="staggered"`` with the X after all those results arrived.
    acq_index_offset : int
        First acq_index of the reset reads (round k uses ``acq_index_offset + k``).
    bin_mode : BinMode or str
        Bin mode of the reset reads (must equal the other acquisitions on the same sequencer).
    own_channel : bool
        Reset reads on the qubit's own acq_channel instead of ``RESET_ACQ_CHANNEL_OFFSET + channel``.
    ref_op : Operation or None
        Operation the first round starts after (default: the last operation in the schedule).
    label : str
        Prefix for operation labels.
    ro_data : dict or None
        ``{qubit_name: readout_q1asm_data(qubit, quantum_device)}``. If given, the reset readouts are inline copies of
        the readout that all acquire into bin 0 of acquisition index ``SCRATCH_ACQ_INDEX`` (accumulated, never read;
        inserted by ``run_with_feedback``) instead of quantify acquisitions: they cost no bins and do not have to share
        the bin mode of the other acquisitions. The schedule must still contain a quantify ``ThresholdedAcquisition``
        of each qubit (e.g. the circuit readout), which sets the sequencer's integration length, rotation and
        threshold. ``acq_index_offset``, ``bin_mode`` and ``own_channel`` are then unused.
    reset_ro_freq : dict or None
        ``{qubit_name: Hz}`` (inline readouts only): absolute frequency of that qubit's RESET readouts; the circuit
        readout keeps its clock. The reset read is classified with the circuit readout's rotation/threshold. Use: when
        one qubit's readout photons relax another qubit, read it slightly detuned from its resonator so the resonator
        holds few photons while the qubit is in |0>; this trades some |1> assignment fidelity of the reset read for less
        loss on the other qubit.

    Returns
    -------
    The settle idle of the last round, to use as ``ref_op`` for what follows.
    """
    qubits = list(qubits)
    if stagger is None:
        stagger = settings.READOUT_TRIGGER_STAGGER
    addresses = dict(DEFAULT_ADDRESSES if addresses is None else addresses)
    if condition is None:
        condition = {q.name: ([q.name], "OR") for q in qubits}
    if not hasattr(schedule, "_sar_latch_enabled"):
        schedule._sar_latch_enabled = set()
    if not hasattr(schedule, "_sar_waveforms_added"):
        schedule._sar_waveforms_added = set()
    if not hasattr(schedule, "_sar_ro_waveforms_added"):
        schedule._sar_ro_waveforms_added = set()

    if layout not in ("interleaved", "staggered"):
        raise ValueError("layout must be 'interleaved' or 'staggered'")
    if layout == "interleaved" and any(set(condition[q.name][0]) != {q.name} for q in qubits):
        raise ValueError("joint conditions need layout='staggered' (in 'interleaved' each qubit's latch is reset at its "
                         "own readout, after the earlier qubits' results arrived)")

    def _meas(qubit, k, kwargs):
        if ro_data is None:
            op = Measure(
                qubit.name,
                acq_protocol="ThresholdedAcquisition",
                acq_channel=(0 if own_channel else RESET_ACQ_CHANNEL_OFFSET) + qubit.measure.acq_channel(),
                acq_index=acq_index_offset + k,
                bin_mode=bin_mode,
            )
        else:
            # inline readout into the scratch bin: quantify sees no acquisition, so no bins and no bin-mode rule
            ro = ro_data[qubit.name]
            op = InlineQ1ASM(
                program=_readout_program(ro, (reset_ro_freq or {}).get(qubit.name)), duration=ro["duration_ns"] * 1e-9,
                port=f"{qubit.name}:res",
                clock=f"{qubit.name}.ro",
                waveforms={} if qubit.name in schedule._sar_ro_waveforms_added else
                {f"sar_ro_tail_{qubit.name}": {"data": ro["tail"], "index": _WF_INDEX_RO_TAIL}},
            )
            schedule._sar_ro_waveforms_added.add(qubit.name)
        return schedule.add(op, label=f"{label} {k} meas {qubit.name}", **kwargs)

    def _cond(qubit, k, meas_op):
        """Conditional-X block of one qubit; returns (operation, ns from block start to the X, end rel. to readout)."""
        names, op_name = condition[qubit.name]
        mask = sum(1 << (addresses[n] - 1) for n in names)
        w = wait[qubit.name] if isinstance(wait, dict) else wait
        meas_ns = _ns(qubit.measure.acq_delay() + qubit.measure.integration_time())
        start_ns = _ns(qubit.measure.acq_delay() + _LATCH_RESET_AFTER_ACQ_START) - 4   # block starts 4 ns before the latch reset
        wait_ns = meas_ns + _ns(TRIGGER_DELAY + w) - start_ns - 8
        if wait_ns < 4:
            raise ValueError(f"wait too short for {qubit.name}")
        xd = x_data[qubit.name]
        program = _cond_program(mask, OPERATORS[op_name], xd["gain_I"], xd["gain_Q"], xd["duration_ns"], wait_ns,
                                latch_en=qubit.name not in schedule._sar_latch_enabled)
        waveforms = {}
        if qubit.name not in schedule._sar_waveforms_added:
            waveforms = {
                f"sar_x_I_{qubit.name}": {"data": xd["wave_I"], "index": _WF_INDEX_I},
                f"sar_x_Q_{qubit.name}": {"data": xd["wave_Q"], "index": _WF_INDEX_Q},
            }
        duration = (8 + wait_ns + _ns(_COND_BLOCK)) * 1e-9
        op = schedule.add(
            InlineQ1ASM(program=program, duration=duration, port=f"{qubit.name}:mw", clock=f"{qubit.name}.01",
                        waveforms=waveforms),
            ref_op=meas_op, ref_pt="start", rel_time=start_ns * 1e-9,
            label=f"{label} {k} cond X {qubit.name}",
        )
        schedule._sar_latch_enabled.add(qubit.name)
        schedule._sar_waveforms_added.add(qubit.name)
        return op, 8 + wait_ns, start_ns * 1e-9 + duration

    last = ref_op
    for k in range(rounds):
        if layout == "interleaved":
            # qubit j+1's readout starts when qubit j's conditional X starts: no other readout tone between a
            # qubit's decision and its X (a readout tone de-excites the other qubit)
            kwargs = {} if last is None else dict(ref_op=last, ref_pt="end")
            cond = None
            for qubit in qubits:
                meas_op = _meas(qubit, k, kwargs)
                cond, to_x_ns, _ = _cond(qubit, k, meas_op)
                kwargs = dict(ref_op=cond, ref_pt="start", rel_time=to_x_ns * 1e-9)
            latest = cond
        else:
            meas = {}
            for j, qubit in enumerate(qubits):
                if j == 0:
                    kwargs = {} if last is None else dict(ref_op=last, ref_pt="end")
                else:
                    kwargs = dict(ref_op=meas[qubits[0].name], ref_pt="start", rel_time=j * stagger)
                meas[qubit.name] = _meas(qubit, k, kwargs)
            latest, latest_end = None, -1.0
            for j, qubit in enumerate(qubits):
                op, _, rel_end = _cond(qubit, k, meas[qubit.name])
                end = j * stagger + rel_end
                if end > latest_end:
                    latest, latest_end = op, end
        last = schedule.add(IdlePulse(duration=settle), ref_op=latest, ref_pt="end", label=f"{label} {k} settle")
    return last


def _sequencer_index(compiled, module_name: str, modulation_freq: float, tol: float = 1e3):
    for cluster in compiled.compiled_instructions.values():
        if not isinstance(cluster, dict):
            continue
        for mod, mod_data in cluster.items():
            if not isinstance(mod_data, dict) or "sequencers" not in mod_data or not mod.endswith(module_name):
                continue
            for seq_name, seq in mod_data["sequencers"].items():
                if seq.modulation_freq is not None and abs(seq.modulation_freq - modulation_freq) < tol:
                    return int(seq_name.replace("seq", ""))
    return None


def _feedback_sequencers(compiled, quantum_device, qubits):
    """Map each qubit to (readout module, seq index) and (control module, seq index) via connectivity + IF."""
    hc = quantum_device.hardware_config()
    graph = hc["connectivity"]["graph"]
    lo = hc["hardware_options"]["modulation_frequencies"]
    out = {}
    for q in qubits:
        found = {}
        for port, clock, freq, key in ((f"{q.name}:res", f"{q.name}.ro", q.clock_freqs.readout(), "ro"),
                                       (f"{q.name}:mw", f"{q.name}.01", q.clock_freqs.f01(), "mw")):
            module = [edge[0].split(".")[1] for edge in graph if port in edge[1]][0]
            idx = _sequencer_index(compiled, module, freq - lo[f"{port}-{clock}"]["lo_freq"])
            found[key] = (module, idx)
        out[q.name] = found
    return out


def _insert_scratch_acquisitions(compiled) -> int:
    """Swap the inline-readout placeholders for ``acquire SCRATCH_ACQ_INDEX,0,4`` and register a 1-bin index.

    Works on the compiled schedule's own program text and acquisition table (before ``prepare``). Returns the number
    of placeholders replaced.
    """
    n = 0
    for cluster in compiled.compiled_instructions.values():
        if not isinstance(cluster, dict):
            continue
        for mod_data in cluster.values():
            if not isinstance(mod_data, dict) or "sequencers" not in mod_data:
                continue
            for seq_name, seq in mod_data["sequencers"].items():
                program = seq.sequence["program"]
                if SCRATCH_TAG not in program:
                    continue
                lines = program.split(chr(10))
                for i, line in enumerate(lines):
                    if SCRATCH_TAG in line:
                        if line.split("#")[0].split() != ["wait", "4"]:
                            raise RuntimeError(f"unexpected placeholder line in {seq_name}: {line!r}")
                        lines[i] = line.replace("wait 4", f"acquire {SCRATCH_ACQ_INDEX},0,4", 1)
                        n += 1
                seq.sequence["program"] = chr(10).join(lines)
                acqs = seq.sequence["acquisitions"]
                if any(int(a["index"]) == SCRATCH_ACQ_INDEX for a in acqs.values()):
                    raise RuntimeError(f"acquisition index {SCRATCH_ACQ_INDEX} already used on {seq_name}")
                acqs["sar_scratch"] = {"num_bins": 1, "index": SCRATCH_ACQ_INDEX}
    return n


# Q1 sequencer program memory (instructions). A program that exceeds it (e.g. a large tomography batch with several inline
# reset rounds per block) is rejected by the cluster with only "Syntax error (-285): Assembly failed".
MAX_Q1_INSTRUCTIONS = 16384


def _check_program_size(compiled, limit: int = MAX_Q1_INSTRUCTIONS) -> None:
    """Raise a readable error if a sequencer program has more instructions than the sequencer can hold."""
    for cluster in compiled.compiled_instructions.values():
        if not isinstance(cluster, dict):
            continue
        for mod_name, mod_data in cluster.items():
            if not isinstance(mod_data, dict) or "sequencers" not in mod_data:
                continue
            for seq_name, seq in mod_data["sequencers"].items():
                n = sum(1 for line in seq.sequence["program"].split(chr(10))
                        if line.split("#")[0].strip() and not line.split("#")[0].strip().endswith(":"))
                if n > limit:
                    raise RuntimeError(f"{mod_name} {seq_name}: {n} Q1ASM instructions > {limit} (sequencer program memory); "
                                       f"run fewer circuits per schedule (active reset adds ~30-40 instructions per block)")


def run_with_feedback(schedule: Schedule, quantum_device, instrument_coordinator, cluster, qubits,
                      addresses: dict | None = None, timeout: float = 120):
    """Compile, prepare, set the trigger network for ``add_simultaneous_reset``, run, retrieve, clean up.

    After ``prepare``: each qubit's readout sequencer gets ``thresholded_acq_trigger_en(True)``,
    ``thresholded_acq_trigger_address(addresses[q])``, ``thresholded_acq_trigger_invert(False)``; each control
    sequencer gets ``trigger<a>_count_threshold(1)`` and ``trigger<a>_threshold_invert(False)`` for all addresses.
    ``instrument_coordinator.stop()`` runs before and after; afterwards every sequencer still running is stopped and
    every readout trigger is switched off (public parameters only).
    """
    qubits = list(qubits)
    addresses = dict(DEFAULT_ADDRESSES if addresses is None else addresses)
    compiled = SerialCompiler(name="sar").compile(schedule=schedule, config=quantum_device.generate_compilation_config())
    seqs = _feedback_sequencers(compiled, quantum_device, qubits)
    modules = {m.short_name: m for m in cluster.modules if m.present()}
    _insert_scratch_acquisitions(compiled)
    _check_program_size(compiled)
    try:
        instrument_coordinator.stop()
        instrument_coordinator.prepare(compiled)
        for q in qubits:
            mod, idx = seqs[q.name]["ro"]
            if idx is None:
                raise RuntimeError(f"readout sequencer of {q.name} not found")
            ro = modules[mod].sequencers[idx]
            ro.thresholded_acq_trigger_en(True)
            ro.thresholded_acq_trigger_address(addresses[q.name])
            ro.thresholded_acq_trigger_invert(False)
            mod, idx = seqs[q.name]["mw"]
            if idx is None:
                raise RuntimeError(f"control sequencer of {q.name} not found")
            ctrl = modules[mod].sequencers[idx]
            for a in set(addresses.values()):
                getattr(ctrl, f"trigger{a}_count_threshold")(1)
                getattr(ctrl, f"trigger{a}_threshold_invert")(False)
        instrument_coordinator.start()
        instrument_coordinator.wait_done(timeout_sec=timeout)
        return instrument_coordinator.retrieve_acquisition()
    finally:
        try:
            instrument_coordinator.stop()
        finally:
            for module in modules.values():
                for seq in module.sequencers:
                    if str(getattr(seq.get_sequencer_status(), "state", "")).upper().endswith("RUNNING"):
                        seq.stop_sequencer()
                    if "thresholded_acq_trigger_en" in seq.parameters and seq.thresholded_acq_trigger_en():
                        seq.thresholded_acq_trigger_en(False)
