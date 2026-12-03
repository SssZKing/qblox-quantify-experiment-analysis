"""Readout-aware (and optionally ZZ-aware) maximum-likelihood QPT for any design of qpt.design.

Forward model: p(prep s, meas m, outcome o) = Tr[E_(m,o) Lambda(rho_s)] with
    rho_s   = Zpre X_s |00><00| X_s^dag Zpre^dag,                  X_s = rotation unitary of preparation s
    E_(m,o) = (X_m Zpost)^dag M_o (X_m Zpost),                    M_o = diag_ab r1(o1|a) r2(o2|b) (measured readout)
r(0|0) = F_g, r(1|1) = F_e of each qubit, averaged over the pooled runs (exact: p is linear in M_o). Lambda is the channel qutip
associates with the Choi matrix being fitted (rows built through qt.to_super), as in qqea.tomography.process.forward_matrix,
which this reproduces for the legacy design, ideal ZZ and outcome 00.

Static ZZ (optional): H_zz = 2 pi zz |11><11| in the EDGE convention (conditional phase -360 deg x zz x t under exp(-iHt)),
acting during the tomography rotations, the 16 ns buffer before each rotation and the idle pads pre (between the preparation
rotation and the reconstructed block) and post (between the block and the measurement buffer). Code that writes
H_zz = -2 pi zz |11><11| uses minus this convention. Use the measured ZZ of the operating point (or a model value), never one fitted
from the QPT chi2. To reconstruct the gate pulse alone, put any idle between the preparation and the pulse into pre.

Reconstruction (as qqea.tomography.process.reconstruct): MLE of the identity reference (the SPAM map E, CPTP), then MLE of the gate
G with E^(1-p) G E^p (p = 0.5) folded into the forward model; both CPTP by construction (J = T T^dag, trace-preserving rescaling).
"""
import numpy as np
import qutip as qt
from scipy.linalg import expm, fractional_matrix_power

from .. import process as _proc
from . import design as qd

P11 = np.diag([0, 0, 0, 1.0]).astype(complex)
T_BUF_1Q = 16e-9
_SX = np.array([[0, 1], [1, 0]], complex)
_SY = np.array([[0, -1j], [1j, 0]])
_CACHE = {}


def zz_hamiltonian(zz_edge_hz):
    """H_zz (rad/s) = 2 pi zz |11><11|, edge convention: exp(-i H t) puts the phase -2 pi zz t on |11>."""
    return 2 * np.pi * zz_edge_hz * P11


def _drive(theta_deg, phi_deg, qubit):
    """Rotation generator (dimensionless): expm(-i H) = Rxy(theta, phi) on the given qubit (0 = Q1)."""
    th, ph = np.radians(theta_deg), np.radians(phi_deg)
    h = th / 2 * (np.cos(ph) * _SX + np.sin(ph) * _SY)
    return np.kron(h, np.eye(2)) if qubit == 0 else np.kron(np.eye(2), h)


def gauss_envelope(t1q=100e-9, dt=1e-9):
    """quantify DRAG Gaussian part (sigma = duration / 8, edge offset subtracted), sampled per dt, normalised to unit area."""
    t = np.arange(dt / 2, t1q, dt)
    e = np.exp(-0.5 * ((t - t1q / 2) / (t1q / 8)) ** 2)
    e = e - (e[0] + e[-1]) / 2
    return e / (e.sum() * dt)


def rotation_unitary(r1, r2, zz_edge_hz=0.0, t1q=100e-9, t_buffer=T_BUF_1Q, envelope="square", dt=1e-9):
    """16 ns buffer, then the simultaneous rotations r1 (Q1), r2 (Q2) = [theta_deg, phi_deg], with static ZZ throughout.
    envelope "square" (constant drive over t1q) or "gauss" (the hardware Gaussian envelope in dt slices; the DRAG derivative part is
    left out: zero net area)."""
    Hzz = zz_hamiltonian(zz_edge_hz)
    Hd = _drive(*r1, 0) + _drive(*r2, 1)
    if envelope == "gauss":
        U = np.eye(4, dtype=complex)
        for e in gauss_envelope(t1q, dt):
            U = expm(-1j * (Hzz + e * Hd) * dt) @ U
    elif envelope == "square":
        U = expm(-1j * (Hzz * t1q + Hd))
    else:
        raise ValueError(f"envelope must be 'square' or 'gauss', not {envelope!r}")
    return U @ expm(-1j * Hzz * t_buffer)


def readout_effects(readout=None, outcomes=(0, 1, 2, 3), weights=None):
    """Diagonal readout effects M_o (o = 2 q1 + q2) from [[F_g, F_e] Q1, [F_g, F_e] Q2], or the (weighted) mean over a stack of runs
    (n, 2, 2); None = ideal readout."""
    if readout is None:
        return [np.diag(np.eye(4)[o]) for o in outcomes]
    readout = np.asarray(readout, float)
    if readout.ndim == 3:
        Ms = [readout_effects(r, outcomes) for r in readout]
        w = np.ones(len(readout)) if weights is None else np.asarray(weights, float)
        return [sum(wi * m[k] for wi, m in zip(w, Ms)) / w.sum() for k in range(len(outcomes))]
    out = []
    for o in outcomes:
        r = [np.array([fg, 1 - fe]) if bit == 0 else np.array([1 - fg, fe]) for bit, (fg, fe) in zip(((o >> 1) & 1, o & 1), readout)]
        out.append(np.diag(np.kron(r[0], r[1])))
    return out


def forward(design, readout=None, outcomes=None, zz_edge_hz=0.0, pre=0.0, post=0.0, t1q=100e-9, t_buffer=T_BUF_1Q,
            envelope="square", readout_weights=None):
    """Forward matrix BC (n_prep * n_meas * n_outcomes, 256): p = real(BC @ J.ravel()) for J the qutip Choi matrix of the block.
    Rows in Run order: preparation major, then measurement, then outcome. readout: one (2, 2) array or a stack of runs (averaged,
    weighted by readout_weights, e.g. shots). Cached."""
    outs = tuple(design.outcome_list(outcomes))
    Ms = readout_effects(readout, outs, readout_weights)
    key = (design.prep, design.meas, outs, tuple(np.round(np.ravel(Ms), 12)), float(zz_edge_hz), round(pre * 1e12), round(post * 1e12),
           t1q, t_buffer, envelope)
    if key in _CACHE:
        return _CACHE[key]
    Hzz = zz_hamiltonian(zz_edge_hz)
    Zpre, Zpost = expm(-1j * Hzz * pre), expm(-1j * Hzz * post)
    rot = lambda r1, r2: rotation_unitary(r1, r2, zz_edge_hz, t1q, t_buffer, envelope) if (zz_edge_hz or envelope != "square") \
        else np.kron(qd.rxy(*r1), qd.rxy(*r2))
    rho00 = np.zeros((4, 4)); rho00[0, 0] = 1
    Xp = [Zpre @ rot(a, b) for a in design.prep[0] for b in design.prep[1]]
    Xm = [rot(c, d) @ Zpost for c in design.meas[0] for d in design.meas[1]]
    R = np.array([(X @ rho00 @ X.conj().T).ravel(order="F") for X in Xp]).T                            # (16, n_prep)
    E = np.array([(X.conj().T @ M @ X).T.ravel(order="F") for X in Xm for M in Ms])                  # (n_meas * n_out, 16)
    BC = np.empty((R.shape[1] * E.shape[0], 256), complex)
    for k in range(256):
        e = np.zeros(256); e[k] = 1
        S = qt.to_super(qt.Qobj(e.reshape(16, 16), dims=_proc.CHI_DIMS, superrep="choi")).full()
        BC[:, k] = (E @ S @ R).T.ravel()
    _CACHE[key] = BC
    return BC


def _spam_folded(BC, ref_super, p=0.5):
    """L with p = real(L @ J_G.ravel()) for the SPAM-corrected gate G, the measured block being E^(1-p) G E^p."""
    A = fractional_matrix_power(ref_super, 1 - p)
    B = fractional_matrix_power(ref_super, p)
    L = np.empty((BC.shape[0], 256), complex)
    for k in range(256):
        e = np.zeros(256); e[k] = 1
        S = qt.to_super(qt.Qobj(e.reshape(16, 16), dims=_proc.CHI_DIMS, superrep="choi")).full()
        J = qt.to_choi(qt.Qobj(A @ S @ B, dims=_proc.CHI_DIMS, superrep="super")).full()
        L[:, k] = BC @ J.ravel()
    return L


def _chi(S):
    return qt.to_chi(qt.Qobj(np.asarray(S), dims=_proc.CHI_DIMS, superrep="super"))


def _super(chi):
    return qt.to_super(chi).full()


def fit(L, p, n_shots, S_init, maxiter=2000):
    """CPTP maximum-likelihood fit of p = real(L @ J.ravel()) (binomial per row); S_init = starting superoperator. Returns the
    fitted superoperator."""
    chi, _ = _proc._mle_fit(L, np.asarray(p, float), n_shots, _chi(S_init), maxiter, False)
    return _super(chi)


def reconstruct(runs, outcomes=None, readout_aware=True, zz_edge_hz=0.0, pre=0.0, post=0.0, t1q=100e-9, envelope="square",
                p=0.5, maxiter=2000):
    """Pooled MLE of runs with one measurement design (stacked flip patterns are not supported here). readout_aware uses each run's
    Run.readout (required); otherwise ideal readout. Returns dict(ref, corr) superoperators (16 x 16, column-stacked)."""
    keys = {r.design.meas_key(outcomes) for r in runs}
    if len(keys) != 1:
        raise NotImplementedError("MLE of runs with different measurement rotations (flip patterns) is not supported")
    d = runs[0].design
    outs = list(d.outcome_list(outcomes))
    n = np.array([r.shots for r in runs], float)
    pg = sum(w * r.gate[:, outs].ravel() for w, r in zip(n, runs)) / n.sum()
    pr = sum(w * r.ref[:, outs].ravel() for w, r in zip(n, runs)) / n.sum()
    ro = None
    if readout_aware:
        if any(r.readout is None for r in runs):
            raise ValueError("readout_aware MLE needs Run.readout for every run (load_runs(..., readout=True))")
        ro = np.array([r.readout for r in runs])
    BC = forward(d, ro, outcomes, zz_edge_hz, pre, post, t1q, T_BUF_1Q, envelope, readout_weights=n)
    N = int(n.sum())
    P, I, S0, M0 = qd.pool(runs, outcomes)
    ref = fit(BC, pr, N, qd.spam_map(I, S0, M0), maxiter)                          # start: the linear SPAM map
    corr = fit(_spam_folded(BC, ref, p), pg, N, qd.reconstruct(P, I, S0, M0, "usc"), maxiter)
    return {"ref": ref, "corr": corr}
