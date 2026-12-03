"""qqea.tomography.qst.analysis on synthetic data: the readout-corrected linear inversion of the tomo_iswapN circuits recovers a
known state, and the helpers agree with qqea.tomography.state."""
import numpy as np

from qqea.tomography.qst import analysis as qs
from qqea.tomography.state import mle_rho


def _record(rho, src, N, A):
    """meta + outcome probabilities of the 9 pre-rotation pairs of one (src, N) block, measured through the assignment matrix A."""
    meta, P = [], []
    for a in "ZXY":
        for b in "ZXY":
            U = np.kron(qs.U_PRE[a], qs.U_PRE[b])
            meta.append({"src": src, "N": N, "basis": a + b})
            P.append(A @ np.real(np.diag(U @ rho @ U.conj().T)))
    return meta, np.array(P)


def test_reconstruct_recovers_state():
    U = qs.iswap_unitary(-45.0)
    A = np.array([[0.97, 0.03, 0.04, 0.0], [0.02, 0.95, 0.0, 0.04], [0.01, 0.0, 0.94, 0.03], [0.0, 0.02, 0.02, 0.93]])
    for src in (0, 1):
        for N in (1, 2):
            rho = qs.ideal_state(src, N, U)
            meta, P = _record(rho, src, N, A)
            rec = qs.reconstruct(P, meta, A, src, N)
            assert np.allclose(rec, rho, atol=1e-8)
            assert abs(np.real(np.trace(rho @ rec)) - 1) < 1e-8


def test_ideal_state_moves_the_excitation():
    U = qs.iswap_unitary(-60.0)
    r = qs.ideal_state(0, 1, U)                         # X90 on q0, one iSWAP: the superposition moves to q1
    assert abs(qs.bloch(r, 1)[2]) < 1e-12 and np.hypot(*qs.bloch(r, 1)[:2]) > 0.999
    r2 = qs.ideal_state(0, 2, U)                        # two iSWAPs: back on q0
    assert np.hypot(*qs.bloch(r2, 0)[:2]) > 0.999


def test_phase_fit_and_helpers():
    res = {(0, N): [(1.0, -5.0 - 3.0 * N, 1.0, 0.0)] for N in (1, 2, 3, 4)}
    f = qs.phase_fit(res, 0)
    assert abs(f["a"] + 5) < 1e-9 and abs(f["b"] + 3) < 1e-9 and abs(f["predict_N1"] - f["measured_N1"]) < 1e-9
    rho = np.diag([0.0, 0.5, 0.5, 0.0]).astype(complex); rho[1, 2] = rho[2, 1] = 0.45
    assert np.allclose(qs.mle_state(rho), mle_rho(rho))
    assert abs(qs.state_fidelity(rho, rho) - 1) < 1e-9
    j = qs.tomo_iswapN_json({(0, 1): [(0.9, -1.0, 0.8, 0.01)]})
    assert j == {"0_1": [[0.9, -1.0, 0.8, 0.01]]}
