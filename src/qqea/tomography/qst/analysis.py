"""Two-qubit state tomography analysis.

(1) tomo_iswapN: QST after X90 on the source qubit + N back-to-back iSWAPs (N = 1..4). Readout-aware: the 4 calibration circuits
    of each run give the assignment matrix A (p_meas = A p_true); linear inversion in the Pauli basis with the exact pre-rotation
    unitaries (pyGSTi conventions: Gxpi2 = exp(-i pi/4 X), qubit 0 = first tensor factor), projection to a physical state. Per
    (source, N, repeat): fidelity to the ideal state (target iSWAP with phi_zz), transverse Bloch phase (measured - ideal) and
    length of the qubit that should hold the excitation, excitation left on the other qubit; then phase(N) = a + b N.
(2) helpers: mle_state (= qqea.tomography.state.mle_rho), state_fidelity, pooled_fidelity.

Library use:
    from qqea.tomography.qst import analysis as qs
    res = qs.tomo_iswapN("tomo_iswapN.json", phi_zz=-45, datadir=<quantify data dir>)
CLI:
    python -m qqea.tomography.qst.analysis tomo-iswapN <record.json> --phi-zz -45 --datadir D [--out file.json]
        default out: <record>_result_zz<phi>.json next to the record
"""
import argparse
import json
import os

import numpy as np
from scipy.linalg import expm, sqrtm

from ..iswap import iSWAP_RPE
from ..state import mle_rho

I2 = np.eye(2); X = np.array([[0, 1], [1, 0]]); Y = np.array([[0, -1j], [1j, 0]]); Z = np.diag([1, -1])
P1 = {"I": I2, "X": X, "Y": Y, "Z": Z}
U_PRE = {"Z": I2, "X": expm(-1j * np.pi / 4 * Y), "Y": expm(-1j * np.pi / 4 * X)}   # pre-rotations of the tomo_iswapN acquisition
GX = expm(-1j * np.pi / 4 * X)
PAULI_PAIRS = [(a, b) for a in "IXYZ" for b in "IXYZ"]
PROJ = [np.diag(v) for v in np.eye(4)]                                            # |00>, |01>, |10>, |11> (q0 q1)


# ---- (2) QST helpers ----
def mle_state(rho_lin):
    """MLE density matrix from a linear-inversion one (qqea.tomography.state.mle_rho)."""
    return mle_rho(rho_lin)


def state_fidelity(rho, ideal):
    s = sqrtm(ideal)
    return float(np.abs(sqrtm(s @ rho @ s).trace()) ** 2)


def pooled_fidelity(lin_rhos, ideal, n_boot=200, seed=0):
    """Mean of the runs' linear-inversion rhos, one MLE, <ideal> overlap; bootstrap over runs for the error bar."""
    f = lambda L: float(np.real(np.trace(ideal @ mle_state(np.mean(L, axis=0)))))
    lin = np.asarray(lin_rhos); rng = np.random.default_rng(seed)
    return f(lin), float(np.std([f(lin[rng.integers(0, len(lin), len(lin))]) for _ in range(n_boot)]))


def physical(rho):
    """Closest physical state by eigenvalue clipping."""
    w, v = np.linalg.eigh((rho + rho.conj().T) / 2)
    w = np.clip(w, 0, None); w /= w.sum()
    return (v * w) @ v.conj().T


def bloch(rho, q):
    red = rho.reshape(2, 2, 2, 2)
    r1 = np.trace(red, axis1=1, axis2=3) if q == 0 else np.trace(red, axis1=0, axis2=2)
    return np.real([np.trace(r1 @ X), np.trace(r1 @ Y), np.trace(r1 @ Z)])


# ---- (1) X90 + N iSWAPs ----
def iswap_unitary(phi_zz):
    U = iSWAP_RPE((np.pi / 2, 0, 0, 0, np.deg2rad(phi_zz)))
    return np.asarray(U.full() if hasattr(U, "full") else U)


def ideal_state(src, N, U_is):
    psi = np.zeros(4, complex); psi[0] = 1
    psi = (np.kron(GX, I2) if src == 0 else np.kron(I2, GX)) @ psi
    for _ in range(N):
        psi = U_is @ psi
    return np.outer(psi, psi.conj())


def outcome_probs(tuid):
    """Joint outcome probabilities per circuit from a thresholded dataset (y0 = qubit1, y1 = qubit2; shots x circuits)."""
    from quantify_core.data.handling import load_dataset
    ds = load_dataset(tuid)
    q0, q1 = ds.y0.values, ds.y1.values
    out = np.zeros((q0.shape[1], 4))
    for j, (a, b) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
        out[:, j] = np.mean((q0 == a) & (q1 == b), axis=0)
    return out


def reconstruct(p, meta, A, src, N):
    """Readout-corrected linear inversion of the (src, N) circuits of one run -> physical rho."""
    rows, rhs = [], []
    for i, m in enumerate(meta):
        if m.get("src") != src or m.get("N") != N:
            continue
        pt = np.linalg.lstsq(A, p[i], rcond=None)[0]
        U = np.kron(U_PRE[m["basis"][0]], U_PRE[m["basis"][1]])
        for o in range(4):
            E = U.conj().T @ PROJ[o] @ U
            rows.append([np.real(np.trace(E @ np.kron(P1[a], P1[b]))) / 4 for a, b in PAULI_PAIRS]); rhs.append(pt[o])
    r = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)[0]
    return physical(sum(r[k] * np.kron(P1[a], P1[b]) for k, (a, b) in enumerate(PAULI_PAIRS)) / (r[0] if abs(r[0]) > 0.5 else 1.0))


def tomo_iswapN(record, phi_zz, datadir, Ns=(1, 2, 3, 4), verbose=True):
    """record: tomo_iswapN*.json ({"meta": [...], "tuids": [...]}) -> {(src, N): [(F, phase error deg, |xy|, P1 other), per repeat]}."""
    from quantify_core.data.handling import set_datadir
    set_datadir(datadir)
    rec = json.load(open(record))
    meta, tuids = rec["meta"], rec["tuids"]
    U_is = iswap_unitary(phi_zz)
    cal = {m["cal"]: i for i, m in enumerate(meta) if "cal" in m}
    res = {}
    for tu in tuids:
        p = outcome_probs(tu)
        A = np.stack([p[cal[s]] for s in ("00", "01", "10", "11")], axis=1)   # column = prepared state
        for src in (0, 1):
            for N in Ns:
                rho = reconstruct(p, meta, A, src, N)
                rid = ideal_state(src, N, U_is)
                F = float(np.real(np.trace(rid @ rho)))                  # ideal state is pure: F = <psi|rho|psi>
                hold = (1 - src) if N % 2 else src
                bm, bi = bloch(rho, hold), bloch(rid, hold)
                dphi = (np.degrees(np.arctan2(bm[1], bm[0]) - np.arctan2(bi[1], bi[0])) + 180) % 360 - 180
                other = bloch(rho, 1 - hold)
                res.setdefault((src, N), []).append((F, float(dphi), float(np.hypot(bm[0], bm[1])), float((1 - other[2]) / 2)))
    if verbose:
        print_tomo_iswapN(res, phi_zz, Ns)
    return res


def phase_fit(res, src, Ns=(1, 2, 3, 4)):
    Ns = np.array(Ns); y = np.array([np.mean([x[1] for x in res[(src, N)]]) for N in Ns])
    b, a = np.polyfit(Ns, y, 1); b2, a2 = np.polyfit(Ns[1:], y[1:], 1)
    return {"a": float(a), "b": float(b), "residuals": [float(v) for v in y - (a + b * Ns)], "a_2to4": float(a2), "b_2to4": float(b2),
            "predict_N1": float(a2 + b2), "measured_N1": float(y[0])}


def print_tomo_iswapN(res, phi_zz, Ns=(1, 2, 3, 4)):
    print("ideal states: target iSWAP with phi_zz %.0f deg; phase = transverse Bloch phase of the qubit holding the excitation, measured - ideal" % phi_zz)
    print("src  N | fidelity        | phase error (deg)   | |xy| (ideal 1)  | P1 on other qubit | per repeat phase")
    se = lambda v: v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else float("nan")
    for src in (0, 1):
        for N in Ns:
            v = np.array(res[(src, N)])
            print(" q%d  %d | %.4f +- %.4f | %+6.2f +- %.2f     | %.3f +- %.3f   | %.3f             | %s" % (
                src, N, v[:, 0].mean(), se(v[:, 0]), v[:, 1].mean(), se(v[:, 1]), v[:, 2].mean(), se(v[:, 2]), v[:, 3].mean(),
                " ".join("%+.1f" % x for x in v[:, 1])))
    print("\nlinear model phase(N) = a + b N:")
    for src in (0, 1):
        f = phase_fit(res, src, Ns)
        print("  source q%d: all N: %+.2f %+.2f*N deg (residuals %s) | N=2..4 only: %+.2f %+.2f*N -> predicts N=1 %+.2f vs measured %+.2f" % (
            src, f["a"], f["b"], np.round(f["residuals"], 2), f["a_2to4"], f["b_2to4"], f["predict_N1"], f["measured_N1"]))


def tomo_iswapN_json(res):
    """Same layout as the older *_result.json files: {"<src>_<N>": [[F, phase, |xy|, P1 other], ...]}."""
    return {"%d_%d" % k: [list(map(float, x)) for x in v] for k, v in res.items()}


def _cli(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tomo-iswapN")
    t.add_argument("record")
    t.add_argument("--phi-zz", type=float, required=True)
    t.add_argument("--datadir", required=True, help="quantify data directory of the runs")
    t.add_argument("--out", default=None)
    a = p.parse_args(argv)
    if a.cmd == "tomo-iswapN":
        record = a.record
        res = tomo_iswapN(record, a.phi_zz, datadir=a.datadir)
        out = a.out or record.replace(".json", "_result_zz%.0f.json" % a.phi_zz)
        json.dump(tomo_iswapN_json(res), open(out, "w"), indent=1)
        print("written", out.replace("\\", "/"))


if __name__ == "__main__":
    _cli()
