"""Process tomography of a two-qubit gate from per-run data: readout-aware pooled + per-run reconstruction.

Modules: ``analysis`` (summarize, the iSWAP targets; the reconstruction is qqea.tomography.process.reconstruct) and ``driver``
(load npz runs, pooled and per-run fits, CLI ``python -m qqea.tomography.qpt.driver``); ``design`` (any rotation design from the
tomo_design dataset attribute, linear SPAM-corrected maps usc / wopt / ebpt / raw, Eq. 15 targets and fit, run bootstrap; the
reported number), ``mle`` (readout- and ZZ-aware CPTP maximum likelihood for any design) and ``fidelity`` (reported-number CLI
``python -m qqea.tomography.qpt.fidelity``).
"""
from .analysis import U_ISWAP, U_iswap_zz, as_unitary, summarize  # noqa: F401

__all__ = ["U_ISWAP", "U_iswap_zz", "as_unitary", "summarize"]
