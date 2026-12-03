"""Readout-aware QPT of a two-qubit gate: fidelities and angles of a reconstruction.

The reconstruction itself is qqea.tomography.process.reconstruct (MLE of the identity reference = SPAM map, MLE of the
SPAM-corrected gate, closest unitary), with forward_matrix(readout) folding each run's measured readout into the forward model.
Contents: summarize, U_ISWAP, the target U(pi/2, 0, 0, phi_ZZ)
(iSWAP family U(theta_p, theta_1, theta_2, phi_ZZ), paper Eq. 15).
"""
import numpy as np

from ..iswap import extract_angles
from ..process import avg_gate_fidelity, closest_unitary, forward_matrix, proc_fid_to_unitary, reconstruct  # noqa: F401

U_ISWAP = np.array([[1, 0, 0, 0], [0, 0, 1j, 0], [0, 1j, 0, 0], [0, 0, 0, 1]])


def as_unitary(U):
    return U.full() if hasattr(U, "full") else np.asarray(U, complex)


def U_iswap_zz(phi_zz_deg):
    """U(pi/2, 0, 0, phi_ZZ) of the iSWAP family (paper Eq. 15): iSWAP with the residual conditional phase phi_ZZ (deg) on |11>."""
    U = U_ISWAP.astype(complex).copy()
    U[3, 3] = np.exp(1j * np.radians(phi_zz_deg))
    return U


def summarize(rec, U_target=None, phi_p=0.0):
    """Process fidelities of a reconstruction. F_corr is to the gate's own closest unitary (U_fit) unless U_target is given, so a
    coherent miscalibration does not count as incoherent error. phi_p goes to extract_angles: 0 for an iSWAP (phi_p unobservable),
    None for an idle (theta_p ~ 0)."""
    U = rec["U_fit"] if U_target is None else U_target
    s = {"F_corr": proc_fid_to_unitary(rec["corr"], U),
         "F_ref": proc_fid_to_unitary(rec["ref"], closest_unitary(rec["ref"])[0]),
         "angles_deg": {k: float(np.degrees(v)) for k, v in extract_angles(as_unitary(rec["U_fit"]), phi_p=phi_p).items()}}
    if "raw" in rec:
        s["F_raw"] = proc_fid_to_unitary(rec["raw"], U)
    return s
