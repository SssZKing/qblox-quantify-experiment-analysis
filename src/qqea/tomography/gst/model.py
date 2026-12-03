"""The two-qubit iSWAP target model for GST (pyGSTi explicit model with a custom iSWAP_RPE gate) and the germ sets per theta_p.

build_model, germs_for_theta_p. Angles are in DEGREES.
"""
from __future__ import annotations

import numpy as np

from ..iswap import iSWAP_RPE

# Germ sets keyed by theta_p (deg): each the exact output of a pyGSTi find_germs run, verified amplificationally complete
# (test_germ_set_infl) for its theta_p at phi_zz = -80.75 deg. Germ sets do not transfer across theta_p (the 90 deg set fails at
# 45 deg and ~5.7 deg), hence one set per supported angle. GST designs carry their own germ list (design json); these are the
# original full sets.
GERM_STRINGS_BY_THETA_P_DEG = {
    90.0: [
        "Gi:0@(0,1)", "Gi:1@(0,1)", "Gxpi2:0@(0,1)", "Gxpi2:1@(0,1)", "Gypi2:0@(0,1)", "Gypi2:1@(0,1)", "Giswap:0:1@(0,1)",
        "Gxpi2:0Gxpi2:1Gypi2:0Gypi2:0Gypi2:1Gxpi2:1@(0,1)",
        "Gxpi2:0Gxpi2:0Gxpi2:1Gypi2:1Gxpi2:1@(0,1)",
        "Gi:0Gxpi2:0Giswap:0:1Giswap:0:1Giswap:0:1Gxpi2:0@(0,1)",
        "Gxpi2:0Gypi2:0Giswap:0:1Giswap:0:1Giswap:0:1Gypi2:0@(0,1)",
        "Gxpi2:1Gxpi2:1Giswap:0:1Giswap:0:1Giswap:0:1Gypi2:0@(0,1)",
        "Gxpi2:0Gxpi2:0Giswap:0:1Gypi2:1Giswap:0:1Gypi2:1@(0,1)",
        "Gxpi2:1Gypi2:0Giswap:0:1Giswap:0:1Gypi2:0@(0,1)",
        "Gxpi2:0Giswap:0:1Giswap:0:1Gypi2:0Gypi2:1Gypi2:1@(0,1)",
        "Gi:0Gypi2:0Gypi2:0Giswap:0:1Gxpi2:1@(0,1)",
        "Gi:0Gypi2:1Giswap:0:1Gxpi2:0Gxpi2:0@(0,1)",
        "Gxpi2:0Gxpi2:1Gxpi2:1Gypi2:0Giswap:0:1Giswap:0:1@(0,1)",
        "Gxpi2:1Giswap:0:1Giswap:0:1Giswap:0:1Gypi2:0Gypi2:0@(0,1)",
        "Gxpi2:0Giswap:0:1Giswap:0:1Gypi2:1Giswap:0:1Gxpi2:1@(0,1)",
        "Gxpi2:0Gxpi2:1Gypi2:0Gypi2:0@(0,1)",
    ],
    0.0: [
        "Gi:0@(0,1)", "Gi:1@(0,1)", "Gxpi2:0@(0,1)", "Gxpi2:1@(0,1)", "Gypi2:0@(0,1)", "Gypi2:1@(0,1)", "Giswap:0:1@(0,1)",
        "Gxpi2:0Gxpi2:1Gypi2:0Gypi2:0Gypi2:1Gxpi2:1@(0,1)",
        "Gi:0Gypi2:0Gypi2:0Gxpi2:0Gypi2:1Gypi2:1@(0,1)",
        "Gxpi2:0Gxpi2:0Gxpi2:1Gypi2:1Gypi2:1@(0,1)",
        "Gxpi2:1Gypi2:0Gypi2:1Giswap:0:1Gypi2:1@(0,1)",
        "Gxpi2:0Gypi2:1Giswap:0:1Giswap:0:1Gypi2:1@(0,1)",
        "Gxpi2:0Gypi2:0Giswap:0:1Giswap:0:1Gxpi2:1Gypi2:0@(0,1)",
        "Gxpi2:1Gxpi2:1Gypi2:0Giswap:0:1Giswap:0:1Giswap:0:1@(0,1)",
        "Gxpi2:1Gypi2:0Giswap:0:1Giswap:0:1Gypi2:0@(0,1)",
        "Gxpi2:0Gypi2:1Gxpi2:1Giswap:0:1Giswap:0:1Gxpi2:1@(0,1)",
    ],
}
THETA_P_MATCH_TOL_DEG = 1e-6
MAX_LENGTHS = [1, 2, 4]
GATE_NAMES = ["Gi", "Gxpi2", "Gypi2", "Giswap"]
AVAILABILITY = {"Gi": [(0,), (1,)], "Gxpi2": [(0,), (1,)], "Gypi2": [(0,), (1,)], "Giswap": [(0, 1)]}


def germs_for_theta_p(theta_p_deg: float) -> list:
    """The germ set calibrated for this theta_p (deg); no fallback to another angle's set."""
    for key, germ_strings in GERM_STRINGS_BY_THETA_P_DEG.items():
        if abs(theta_p_deg - key) < THETA_P_MATCH_TOL_DEG:
            return germ_strings
    supported = ", ".join(f"{k:g}" for k in sorted(GERM_STRINGS_BY_THETA_P_DEG))
    raise ValueError(f"No germ set for theta_p={theta_p_deg:g} deg. Supported: {supported} deg.")


def build_model(theta_p_deg: float, phi_zz_deg: float, simulator: str = "map", idle: str = "split"):
    """The iSWAP_RPE two-qubit model (angles in degrees).

    idle: "split" (Gi:0 and Gi:1), "single" (one idle gate Gi:0: on the hardware both qubits wait one single-qubit gate time) or
    "none". simulator "map" is ~18x faster than "matrix" for the GST fits; the germ tests need "matrix".
    The POVM is an UnconstrainedPOVM (equivalent effects) to sidestep a pyGSTi 0.9.14.3 bug in the CPTP conversion of a
    ComputationalBasisPOVM; no effect on full / full TP / TP fits."""
    import pygsti
    from pygsti.modelmembers.povms import UnconstrainedPOVM

    U = iSWAP_RPE((np.deg2rad(theta_p_deg), 0, 0, 0, np.deg2rad(phi_zz_deg)))
    U = U.full() if hasattr(U, "full") else np.asarray(U)
    availability = dict(AVAILABILITY)
    gate_names = list(GATE_NAMES)
    if idle == "single":
        availability["Gi"] = [(0,)]
    elif idle == "none":
        gate_names.remove("Gi"); availability.pop("Gi")
    elif idle != "split":
        raise ValueError("idle must be 'split', 'single' or 'none'")
    pspec = pygsti.processors.QubitProcessorSpec(num_qubits=2, gate_names=gate_names, nonstd_gate_unitaries={"Giswap": U},
                                                 availability=availability)
    mdl = pygsti.models.create_explicit_model(pspec, simulator=simulator, ideal_gate_type="full")
    old_povm = mdl.povms["Mdefault"]
    mdl.povms["Mdefault"] = UnconstrainedPOVM(dict(old_povm.items()), old_povm.evotype, old_povm.state_space)
    return mdl


def fiducials():
    """(prep, meas) fiducials of the designs: pyGSTi modelpack smq2Q_XYICNOT."""
    from pygsti.modelpacks import smq2Q_XYICNOT
    return smq2Q_XYICNOT.prep_fiducials(), smq2Q_XYICNOT.meas_fiducials()
