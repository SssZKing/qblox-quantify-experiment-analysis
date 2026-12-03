"""Calibration parameters of a transmon that quantify's ``BasicTransmonElement`` does not have.

The e-f (1-2) pi pulse lives on the element, as ``rxy12``, next to the element's own ``rxy`` (0-1) and ``clock_freqs.f12``:
a Gaussian DRAG pulse played on ``<element>:fs`` with clock ``<element>.12``. Being a qcodes submodule, it is part of every
snapshot of the quantum device (so every dataset records it) and is restored with the element's other parameters; each
qubit has its own value.

Two ways to get it:

* :func:`add_rxy12` attaches the submodule to an existing ``BasicTransmonElement`` (idempotent, e.g. in a running session);
* :class:`TransmonElementEF` is a ``BasicTransmonElement`` that creates it itself and accepts ``rxy12={...}`` in its
  constructor, so quantify's element serialization round trip (``to_json`` / ``from_json``) keeps it.

The e-f builders of :mod:`qqea.schedules.single_qubit` take an explicit ``e2f_amp`` / ``e2f_duration`` first, then the
element's ``rxy12`` (:func:`element_rxy12`).
"""

from __future__ import annotations

import math

from qcodes.instrument import Instrument
from quantify_scheduler.device_under_test.transmon_element import BasicTransmonElement, RxyDRAG

RXY12_DEFAULT_DURATION = 400e-9     # default e-f pulse length (a pulse-shape choice, not a calibration)


class Rxy12(RxyDRAG):
    """Parameters of the e-f (1-2) pi pulse: ``amp180`` (NaN until calibrated), ``motzoi``, ``duration``."""

    def __init__(self, parent, name: str = "rxy12", *, amp180: float = math.nan, motzoi: float = 0.0,
                 duration: float = RXY12_DEFAULT_DURATION, **kwargs) -> None:
        super().__init__(parent=parent, name=name, amp180=amp180, motzoi=motzoi, duration=duration, **kwargs)


def add_rxy12(element: BasicTransmonElement, **values) -> Rxy12:
    """Attach an ``rxy12`` submodule to ``element`` (or return the one it has) and set the given parameter values."""
    sub = element.submodules.get("rxy12")
    if sub is None:
        sub = Rxy12(parent=element, name="rxy12")
        element.add_submodule("rxy12", sub)
    for par, value in values.items():
        getattr(sub, par)(value)
    return sub


class TransmonElementEF(BasicTransmonElement):
    """``BasicTransmonElement`` with the e-f pulse submodule ``rxy12`` (:class:`Rxy12`)."""

    def __init__(self, name: str, **kwargs) -> None:
        rxy12 = kwargs.pop("rxy12", {})
        super().__init__(name, **kwargs)
        self.add_submodule("rxy12", Rxy12(parent=self, name="rxy12", **rxy12))
        self.rxy12: Rxy12
        """Submodule :class:`Rxy12`."""


def element_rxy12(qubit) -> Rxy12 | None:
    """The ``rxy12`` submodule of ``qubit`` (an element, or the name of an element that exists in this process), or None."""
    element = qubit
    if isinstance(qubit, str):
        try:
            element = Instrument.find_instrument(qubit)
        except KeyError:
            return None
    subs = getattr(element, "submodules", None)
    return subs.get("rxy12") if subs is not None else None
