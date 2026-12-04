"""Run-time knobs of the two-qubit schedule builders (iSWAP timing, DG645 pump trains, context phases, active reset).

Every builder in ``qqea.schedules`` reads these as ``settings.<NAME>`` when it is CALLED, never at import, so a lab
script can change them between runs::

    from qqea.schedules import settings
    settings.ISWAP_LEAD = 16e-9
    settings.ACTIVE_RESET = {"engine": "q1asm", "rounds": 4, ...}

Do not ``from qqea.schedules.settings import ISWAP_LEAD``: that copies the value once and later changes are not seen.
Scripts written for ``pycqed_randomized_benchmarking.utils`` (``_gu.ACTIVE_RESET = ...``) keep working through
``qqea.compat.rb_utils``, which forwards get and set of every name in ``KNOBS`` to this module; so does
``qqea.schedules.two_qubit``.

``reset()`` puts every knob back to its default (the values below).
"""

from __future__ import annotations

import copy
import sys
import types

# THE pump latency: snail:switch marker edge -> pump RF on the chip, for whichever pump path is wired (marker-gated
# generator or DG645-gated switch). One constant for every path: set it when the path changes (and recalibrate it,
# e.g. with a timing scan of a probe gate against the marker edge). The iSWAP marker is issued this long before the
# pump RF is wanted, and compute_iswap_t1 adds it back to the marker edge to get the RF time. Builders never read it
# directly: they call pump_latency(), so every placement and every RF time uses the same value (separate values for
# the marker lead and the RF time would put the RF late or early by their difference).
iSWAP_DELAY = 120e-9

# Idle between the end of the previous operation and the pump RF of an iSWAP (the RF lands
# ISWAP_LEAD after the previous operation; the marker is issued iSWAP_DELAY early for that).
# Back-to-back iSWAPs are therefore ISWAP_LEAD apart in RF. Read at call time, so it can be
# changed live.
ISWAP_LEAD = 40e-9

# Extra idle after every iSWAP (and sqrt-iSWAP) before the next operation, on top of the
# iSWAP_DELAY that waits for the RF to switch off. A pump pulse changes the sum Stark phase of
# the NEXT iSWAP with a short time constant, so back-to-back iSWAPs carry less sum phase than
# isolated ones (and a train of them shows a one-time phase). 0 keeps the original timing; a
# value long compared with that time constant gives every iSWAP the same (isolated) context.
# Read at call time, so it can be changed live.
ISWAP_SETTLE = 0.0

# Extra idle inserted only between CONSECUTIVE iSWAPs (no single-qubit layer between them) in
# pyGSTi circuits, so that every iSWAP in GST sees the isolated context the Stark phases are
# calibrated in. 1Q gate -> iSWAP and iSWAP -> 1Q gate need no extra time (a software
# iSWAP_DELAY scan shows the margin on both sides). The memory of a pump pulse on the next
# iSWAP has a fast and a slower component; the gap should be long compared with both, so that
# only a small residual phase per gate is left.
ISWAP_CONSECUTIVE_GAP = 100e-9

# Compensation of the extra phase an iSWAP picks up when it closely follows another pump pulse
# ("context"). Every iSWAP after the first of a back-to-back run can carry an extra phase on the
# excitation it delivers (a fast part that decays once the previous pump pulse is far enough away,
# plus a slow part that builds up over several earlier pulses); state tomography of X90 + N
# back-to-back iSWAPs measures it. The compensation treats the context as a function of timing
# only: a single-qubit gate between two iSWAPs counts like an idle of its length.
#
# None (default) = no compensation. Otherwise a dict:
#   "max_gap": an iSWAP whose RF starts at most this long after the previous iSWAP's RF ended
#              continues a back-to-back run (seconds; back to back is ISWAP_LEAD).
#   "train":   [(phi_q0, phi_q1), ...] in degrees -- extra phase measured on the excitation
#              arriving on q0 / q1 at the 2nd, 3rd, ... iSWAP of a run (the last entry repeats).
# The measured phase is SUBTRACTED inside _iswap_rz_corrections' register (like the AC-Stark
# phase, so the c_q0 <-> c_q1 exchange carries it), only for iSWAPs whose timing is passed in
# one list -- i.e. the corrections of GST_pre_build. iSWAPs separated by single-qubit layers
# (gap > max_gap) are not compensated. Read at call time.
ISWAP_CONTEXT_PHASE = None

# Edge iswap.pulse_amp (dBm) at or below which the pump counts as off: the idle reference of
# process tomography runs the iSWAP schedule with pulse_amp(-100), and only that may skip the
# virtual-Z corrections (process_tomography_schedule raises otherwise).
PUMP_OFF_DBM = -60.0

# DG645-gated pump (pump generator in CW, a fast switch driven by a DG645 output).
# None = the old path: the Qblox marker itself gates the pump, one marker per iSWAP, iSWAP_DELAY early.
# Otherwise a dict {"width": s, "gap": s}: the snail:switch marker only TRIGGERS the DG645,
# which then plays a fixed train of k pulses (width, gap) starting iSWAP_DELAY after the marker edge
# (including any start pad of the DG645 output; iSWAP_DELAY is the one pump latency of every path). A "latency"
# key is still accepted for old scripts, but only if it equals iSWAP_DELAY: pump_latency() raises otherwise, so
# a stale second latency can never move the gate silently. A train cannot be retriggered within its
# delay cycle, so consecutive Giswap layers (no single-qubit layer between) are merged into ONE marker of
# the train length (k * width + (k - 1) * gap) and the DG645 must be configured with n = k for that
# circuit (DG645.configure_pump_train / DG645PumpTrain) -- group circuits by gst_iswap_runs(). The Rz
# corrections of all k gates go right after the train (virtual Z, no pulses inside the train, so this is
# equivalent), and compute_iswap_t1 expands each marker into the k pulse times. ISWAP_LEAD is the
# idle between the previous operation and the first pulse's RF;
# ISWAP_CONSECUTIVE_GAP is not used. Read at call time.
ISWAP_DG645 = None

# Active reset instead of the passive Reset at the start of every GST circuit
# (qqea.schedules.active_reset.add_active_reset).
# None = passive Reset (default). Otherwise a dict:
#   "rounds": number of reset rounds; "wait": s or {qubit_name: s} after TRIGGER_DELAY before the conditional X
#   (resonator ring-down); "settle": idle after each round's last conditional X (default 1 us);
#   "lead": idle before the first round so the previous circuit's readout field has decayed (default 5 us);
#   "post": idle after the last round before the circuit's gates (default 5 us). Leftover photons of the last reset
#           readout dephase the qubit (most of all the qubit read last in a round), so "post" should be several
#           resonator photon lifetimes; the loss of Ramsey contrast against passive reset shows whether it is enough.
# The reset-round reads use the schedule's bin mode (one bin mode per sequencer); with APPEND each shot takes
# 1 + rounds bins per qubit, so circuits x shots x (1 + rounds) <= 131072 per batch (e.g. 3 rounds, 3000 shots: <= 10).
# The reset reads share each qubit's acq_channel (quantify cannot retrieve APPEND data from two channels on one
# sequencer); GST_schedule returns only the circuits' readouts, relabelled 0..n-1.
# With it on, the final readouts of the qubits are staggered by READOUT_TRIGGER_STAGGER (simultaneous readouts on
# feedback-enabled sequencers raise TRIGGER_NETWORK_CONFLICT) and GST_schedule wraps the run in ic.stop() and drops
# the reset-round acquisition channels from the returned dataset. GST_pre_build and GST_schedule both read it, so the
# iSWAP timing used for the corrections matches. Read at call time.
#
# Engines (ACTIVE_RESET["engine"], default "quantify"):
#   "quantify": qqea.schedules.active_reset.add_active_reset (ConditionalOperation); the reset reads are real
#               acquisitions that share the circuit readout's channel, so with APPEND every shot takes 1 + rounds bins
#               per qubit.
#   "q1asm":    qqea.schedules.active_reset.add_simultaneous_reset, interleaved layout, hand-written conditional X and
#               inline reset readouts into one scratch bin (1-bin index added after compile) -> exactly the bins of the
#               passive schedule, batches as large as with passive Reset. Needs ACTIVE_RESET["quantum_device"] and
#               ["cluster"]; the run goes through qqea.schedules.active_reset.run_with_feedback. Optional: "layout"
#               ("interleaved" | "staggered" = simultaneous rounds), "reset_ro_freq" {qubit_name: Hz} = frequency of that
#               qubit's reset readouts (e.g. slightly detuned from its resonator, see add_simultaneous_reset).
#               Choose the number of rounds from the residual excitation after reset (raw P(not read 00), mean over
#               prepared 00/01/10/11), compared with a long passive reset.
# Applies to the GST, state-tomography and process-tomography builders (GST_*, tomography_*, process_tomography_*).
ACTIVE_RESET = None

# Once a readout sequencer has a feedback acquisition, every thresholded acquisition on it sends a trigger on the
# cluster trigger network. Two readouts ending at the same time then raise TRIGGER_NETWORK_CONFLICT and the binning
# breaks (averages over only a few shots). Readouts of different qubits in a schedule with active reset must
# therefore not end at the same time. Only exactly 0 gives TRIGGER_NETWORK_CONFLICT, although the Qblox docs allow one
# trigger per 252 ns on the network (the final-readout triggers are not used, so a late or dropped one is harmless).
# Keep it short: the later qubit waits this long without its own readout tone and can relax while waiting.
# Read at call time by the block readout of the tomography / GST builders (ACTIVE_RESET on) and as the default stagger of
# active_reset.add_simultaneous_reset(layout="staggered").
READOUT_TRIGGER_STAGGER = 16e-9

# Individual per-qubit AC-Stark phase correction (dissertation part 3), applied on every
# iSWAP occurrence. Unlike parts 1+2 (_detuning_residual), this isn't derived from calibrated
# f01/pump frequency -- it's a single constant per qubit, measured directly by experiment.
#
# The live values are the iSWAP edge parameters <edge>.iswap.ac_stark_phase_q1/q2
# (read by phase._ac_stark_phases, saved in every dataset snapshot). These two constants
# are only the fallback for an edge that does not have those parameters.
#
# They are consumed in exactly one place: _iswap_rz_corrections, which folds them into the
# same per-qubit phase register as parts 1+2 so the iSWAP's frame exchange propagates them.
# Do NOT reintroduce them as a bare constant Rz beside the gate -- that is correct only for
# the first iSWAP of a block and leaves floor(n/2)*(Q0 - Q1) of differential Z error after
# that (see _iswap_rz_corrections). Every scheduling path already routes through
# _iswap_rz_corrections, so the Clifford (RB/RPE/QPT) and pyGSTi-circuit (GST) builders stay
# in sync by construction. Note the corollary: they now apply only when phase correction is
# enabled at all, i.e. when quantum_device / correction_phase is supplied.
# The AC-Stark phases are not knobs: they are read only from the iSWAP edge (ac_stark_phase_q1 / _q2), which keeps
# them in every snapshot next to the pump point.

KNOBS = (
    "iSWAP_DELAY",
    "ISWAP_LEAD",
    "ISWAP_SETTLE",
    "ISWAP_CONSECUTIVE_GAP",
    "ISWAP_CONTEXT_PHASE",
    "PUMP_OFF_DBM",
    "ISWAP_DG645",
    "ACTIVE_RESET",
    "READOUT_TRIGGER_STAGGER",
)

_DEFAULTS = {name: copy.deepcopy(globals()[name]) for name in KNOBS}


def pump_latency() -> float:
    """Marker edge -> pump RF on chip (s): ``iSWAP_DELAY``, the one pump latency of every pump path. The single source
    for the marker lead, the idle that waits for the RF to switch off, and the RF times of ``compute_iswap_t1``.

    Raises ``ValueError`` if ``ISWAP_DG645`` still carries a ``"latency"`` that differs from ``iSWAP_DELAY`` (two
    latencies would put the gate at one of them silently; set ``iSWAP_DELAY`` and drop the key)."""
    mod = sys.modules[__name__]
    lat = float(mod.iSWAP_DELAY)
    dg = mod.ISWAP_DG645
    if dg and "latency" in dg and abs(float(dg["latency"]) - lat) > 1e-12:
        raise ValueError("ISWAP_DG645['latency'] = %.1f ns differs from iSWAP_DELAY = %.1f ns: the pump latency is the one "
                         "constant iSWAP_DELAY for every pump path; set iSWAP_DELAY and drop the 'latency' key"
                         % (float(dg["latency"]) * 1e9, lat * 1e9))
    return lat


def defaults() -> dict:
    """The default value of every knob (a fresh copy)."""
    return copy.deepcopy(_DEFAULTS)


def current() -> dict:
    """The current value of every knob (e.g. to store with a dataset). ``ACTIVE_RESET`` is returned as is, so it may
    hold the quantum device and cluster objects of the q1asm engine."""
    module = sys.modules[__name__]
    return {name: getattr(module, name) for name in KNOBS}


def reset() -> None:
    """Put every knob back to its default."""
    module = sys.modules[__name__]
    for name, value in defaults().items():
        setattr(module, name, value)


class KnobForwardingModule(types.ModuleType):
    """Module type whose ``KNOBS`` names read and write ``qqea.schedules.settings``.

    ``module.ISWAP_LEAD`` returns ``settings.ISWAP_LEAD`` at the time of access, and ``module.ISWAP_LEAD = x`` sets
    ``settings.ISWAP_LEAD``. Installed with :func:`forward_knobs`.
    """

    def __getattr__(self, name):
        # only reached when normal lookup fails; the knob names are kept out of the module's __dict__
        if name in KNOBS:
            return getattr(sys.modules[__name__], name)
        raise AttributeError(f"module {self.__name__!r} has no attribute {name!r}")

    def __setattr__(self, name, value):
        if name in KNOBS:
            setattr(sys.modules[__name__], name, value)
        else:
            super().__setattr__(name, value)

    def __delattr__(self, name):
        if name in KNOBS:
            raise AttributeError(f"{name} is a qqea.schedules.settings knob and cannot be deleted")
        super().__delattr__(name)

    def __dir__(self):
        return sorted(set(super().__dir__()) | set(KNOBS))


def forward_knobs(module_name: str, module_class: type = KnobForwardingModule) -> types.ModuleType:
    """Make the knob names of module ``module_name`` forward to this settings module (see
    :class:`KnobForwardingModule`). Any knob name already in the module's namespace is removed, so it cannot shadow
    the forwarded value."""
    module = sys.modules[module_name]
    for name in KNOBS:
        module.__dict__.pop(name, None)
    module.__class__ = module_class
    return module
