"""Drop-in replacement for the lab module ``pycqed_randomized_benchmarking.utils`` on top of ``qqea.schedules``.

It exposes every name the old module had -- the schedule builders and their private helpers, the ``iSWAP`` operation,
``RBAnalysis``, the run-time knobs, and the library names the old module imported into its namespace (``np``,
``Schedule``, ``Measure``, ``TwoQubitClifford``, ...) -- so ``import ... as _gu``, ``from ... import name`` and
``from ... import *`` keep working.

Two kinds of assignment behave as they did on the old module:

* Knobs (``qqea.schedules.settings.KNOBS``: ``ACTIVE_RESET``, ``ISWAP_LEAD``, ``ISWAP_DG645``, ``ISWAP_CONTEXT_PHASE``,
  ``READOUT_TRIGGER_STAGGER``, ...) are forwarded: ``_gu.ACTIVE_RESET = {...}`` sets
  ``qqea.schedules.settings.ACTIVE_RESET``, which every builder reads at call time, and ``_gu.ACTIVE_RESET`` reads it
  back.
* Any other name that the old module defined is patched where the builders look it up: ``_gu._gst_setup = f`` also
  replaces ``_gst_setup`` in every ``qqea.schedules`` module that bound the same object (here ``gst``), so
  ``GST_pre_build`` / ``GST_schedule`` call ``f`` -- exactly as they called the patched global of the old module. The
  same holds for ``_run_block_schedule``, ``_ar_templates``, ``index_to_operation``, ``compute_iswap_t1``, ... Restoring
  (``_gu._gst_setup = _gu._gst_setup_orig``) undoes it the same way. New names (``_gu._gst_setup_orig = ...``) are
  simply stored here.

Only the modules ported from the old file are patched (``gates``, ``phase``, ``rb``, ``iswap``, ``tomography``,
``gst``, ``active_reset_blocks``); ``qqea.schedules.active_reset`` and ``twpa`` stand for the separate lab modules
``active_reset_q1asm`` / ``TWPA_schedule`` and are left alone, as they were by assignments to the old module.

To make ``import pycqed_randomized_benchmarking.utils`` load this module, call ``qqea.compat.install_pycqed_utils()``
before the first import (see there).
"""

from __future__ import annotations

import math
import sys
import types as _types
from collections.abc import Iterable
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import pygsti
from quantify_core.analysis.single_qubit_timedomain import SingleQubitTimedomainAnalysis
from quantify_core.visualization.mpl_plotting import (
    set_suptitle_from_dataset,
    set_xlabel,
    set_ylabel,
)
from quantify_scheduler import Schedule
from quantify_scheduler.backends.qblox.constants import MIN_TIME_BETWEEN_OPERATIONS
from quantify_scheduler.operations import (
    X90,
    Y90,
    IdlePulse,
    MarkerPulse,
    Measure,
    Operation,
    Reset,
    ResetClockPhase,
    Rxy,
    Rz,
    ShiftClockPhase,
    X,
    Y,
)
from scipy.optimize import curve_fit

from qqea.fitting.rb import RBAnalysis
from qqea.schedules import active_reset_blocks as _active_reset_blocks
from qqea.schedules import gates as _gates
from qqea.schedules import gst as _gst
from qqea.schedules import iswap as _iswap
from qqea.schedules import phase as _phase
from qqea.schedules import rb as _rb
from qqea.schedules import settings as _settings
from qqea.schedules import tomography as _tomography
from qqea.schedules.active_reset import RESET_ACQ_CHANNEL_OFFSET, add_active_reset
from qqea.schedules.active_reset_blocks import (
    _AR_TEMPLATE_CACHE,
    _ar_engine,
    _ar_templates,
    _block_measure,
    _block_reset,
    _block_schedule_end,
    _run_block_schedule,
)
from qqea.schedules.clifford.clifford_group import (
    SingleQubitClifford,
    TwoQubitClifford,
    common_cliffords,
)
from qqea.schedules.clifford.randomized_benchmarking import randomized_benchmarking_sequence
from qqea.schedules.gates import index_to_operation, iSWAP
from qqea.schedules.gst import (
    GST_pre_build,
    GST_schedule,
    _gst_build,
    _gst_setup,
    _is_iswap_entry,
    _iswap_run_starts,
    gst_iswap_runs,
    pygsti_circuit_to_gate_decomposition,
    pygsti_circuit_to_operation,
)
from qqea.schedules.iswap import (
    iswap_delay_schedule,
    iswap_pulsed_pump_schedule,
    iswap_RPE_d,
    iswap_RPE_f,
    iswap_RPE_theta_sum,
    iswap_tail_1q_schedule,
    iswap_virtual_z_schedule,
    pump_probe_ramsey_schedule,
    pump_probe_swap_schedule,
)
from qqea.schedules.phase import (
    _ac_stark_phases,
    _detuning_residual,
    _iswap_pulse_duration,
    _iswap_pump_amp,
    _iswap_rz_corrections,
    compute_iswap_t1,
    iswap_context_phases,
)
from qqea.schedules.rb import (
    randomized_benchmarking_schedule,
    simultaneous_randomized_benchmarking_schedule,
)
from qqea.schedules.tomography import (
    _qpt_build,
    _qpt_setup,
    _tomo_build,
    _tomo_setup,
    process_tomography_pre_build,
    process_tomography_schedule,
    tomography_pre_build,
    tomography_schedule,
)
from qqea.schedules.twpa import TWPA_DELAY, TWPA_RINGUP, TWPA_TAIL

# The qqea modules that together replace the old file: a non-knob assignment on this module is applied to them too.
_PORTED_MODULES = (_gates, _phase, _rb, _iswap, _tomography, _gst, _active_reset_blocks)
_MISSING = object()


class _RbUtilsModule(_settings.KnobForwardingModule):
    """Knobs forward to ``qqea.schedules.settings``; other assignments also patch the ported modules."""

    def __setattr__(self, name, value):
        if name in ("AC_STARK_PHASE_Q0", "AC_STARK_PHASE_Q1"):
            # removed: the AC-Stark phases are read only from the iSWAP edge
            raise AttributeError(f"{name} no longer exists: set the iSWAP edge's ac_stark_phase_q1 / ac_stark_phase_q2.")
        if name in _settings.KNOBS:
            setattr(_settings, name, value)
            return
        old = self.__dict__.get(name, _MISSING)
        if old is not _MISSING and not name.startswith("__"):
            for module in _PORTED_MODULES:
                if module.__dict__.get(name, _MISSING) is old:
                    setattr(module, name, value)
        _types.ModuleType.__setattr__(self, name, value)


# ``from ... import *`` exports what the old module exported (every public name, knobs included).
__all__ = sorted(
    [name for name in list(globals()) if not name.startswith("_")] + list(_settings.KNOBS)
)

_settings.forward_knobs(__name__, _RbUtilsModule)
