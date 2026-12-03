"""Two-qubit schedules: RB, iSWAP characterisation, state/process tomography and GST.

The builders live in their own modules (``gates``, ``phase``, ``rb``, ``iswap``,
``tomography``, ``gst``, ``active_reset_blocks``). This module re-exports them, so imports
from ``qqea.schedules.two_qubit`` keep working. ``RBAnalysis`` moved to ``qqea.fitting.rb``
and is re-exported here too.

The run-time knobs (``iSWAP_DELAY``, ``ISWAP_LEAD``, ``ACTIVE_RESET``, ... see
``qqea.schedules.settings.KNOBS``) are not copies: reading ``two_qubit.ISWAP_LEAD`` returns
``settings.ISWAP_LEAD`` and assigning ``two_qubit.ISWAP_LEAD = x`` sets it.
"""

from __future__ import annotations

from qqea.fitting.rb import RBAnalysis
from qqea.schedules import settings as _settings
from qqea.schedules.gates import (
    index_to_operation,
    iSWAP,
)
from qqea.schedules.gst import (
    GST_pre_build,
    GST_schedule,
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
    compute_iswap_t1,
    iswap_context_phases,
)
from qqea.schedules.rb import (
    randomized_benchmarking_schedule,
    simultaneous_randomized_benchmarking_schedule,
)
from qqea.schedules.tomography import (
    process_tomography_pre_build,
    process_tomography_schedule,
    tomography_pre_build,
    tomography_schedule,
)

__all__ = [
    *_settings.KNOBS,
    "iSWAP",
    "index_to_operation",
    "compute_iswap_t1",
    "iswap_context_phases",
    "randomized_benchmarking_schedule",
    "simultaneous_randomized_benchmarking_schedule",
    "iswap_pulsed_pump_schedule",
    "iswap_tail_1q_schedule",
    "pump_probe_ramsey_schedule",
    "pump_probe_swap_schedule",
    "iswap_virtual_z_schedule",
    "iswap_RPE_f",
    "iswap_RPE_theta_sum",
    "iswap_RPE_d",
    "iswap_delay_schedule",
    "tomography_pre_build",
    "tomography_schedule",
    "process_tomography_pre_build",
    "process_tomography_schedule",
    "pygsti_circuit_to_gate_decomposition",
    "pygsti_circuit_to_operation",
    "gst_iswap_runs",
    "GST_pre_build",
    "GST_schedule",
    "RBAnalysis",
]

_settings.forward_knobs(__name__)
