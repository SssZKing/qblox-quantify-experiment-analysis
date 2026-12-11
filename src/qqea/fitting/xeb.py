"""Two-qubit cross-entropy benchmarking (XEB): random circuits, ideal simulation and analysis.

A cycle is one layer of random single-qubit pi/2 pulses (one physical pulse per qubit from +X/2, +Y/2, -X/2, -Y/2,
never the same pulse or its inverse twice in a row on a qubit) followed by the two-qubit gate under test; a final
single-qubit layer precedes the measurement, so the last gate's phases reach the Z-basis readout. No virtual Z is
used in the single-qubit layers, so no Z sign convention enters the comparison with simulation.

Basis: index = 2 * b(qubit A) + b(qubit B) (A = line 0, B = line 1).

Two-qubit gate model, U(theta_p, theta_1, theta_2, phi_ZZ) in degrees (optional swap phase chi)::

    U = [[1, 0, 0, 0],
         [0, e^{i theta_2} c, i e^{i(theta_2 + chi)} s, 0],
         [0, i e^{i(theta_1 - chi)} s, e^{i theta_1} c, 0],
         [0, 0, 0, e^{i(theta_1 + theta_2 + phi_ZZ)}]],   c, s = cos, sin(theta_p)

theta_p = 90 is a full iSWAP, theta_p = 45 a sqrt-iSWAP, theta_p = 0 an idle; theta_1, theta_2 are local phases and phi_ZZ
the conditional phase. Near theta_p = 90 the swap phase chi is degenerate with theta_1, theta_2 (only theta_2 + chi,
theta_1 - chi and theta_1 + theta_2 + phi_ZZ are measurable), so the fit drops it.

Analysis per depth m: least-squares fidelity F(m) of p_meas = F p_ideal + (1 - F)/D over all circuits at m (D = 4);
F(m) = A p^m. Speckle purity: lambda^2(m) = [Var_c(p_meas) - shot noise] / Var_c(p_ideal) = B u^m, and sqrt(u) is the
incoherent part of p. Unitary fit: maximise the summed squared correlation between ideal and measured deviations from
uniform over (theta_p, theta_1, theta_2, phi_ZZ) -> the gate actually applied. The summed F(m) is not used as the
objective: it blows up for nearly uniform models (Clifford circuits, e.g. phi_ZZ = 180 deg).

Model assumption: both qubits' pulses of a layer act at the same time and are instantaneous. Static ZZ acting during
finite pulses is not in the model; it shows up as small local phases (about -1 deg per cycle each for 100 ns pulses and
~440 kHz of ZZ) and a small coherent misfit. Layers that are applied one qubit after the other are outside the model
(build circuits for the pyGSTi path with :func:`qqea.schedules.xeb.circuit_string`, which brackets each layer).
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import curve_fit, minimize

D = 4
PULSES = ("Gxpi2", "Gypi2", "Gxmpi2", "Gympi2")
INVERSE = {"Gxpi2": "Gxmpi2", "Gxmpi2": "Gxpi2", "Gypi2": "Gympi2", "Gympi2": "Gypi2"}
#: Rotation axis (deg) of each pulse, as used by Rxy(90, axis).
AXIS = {"Gxpi2": 0.0, "Gypi2": 90.0, "Gxmpi2": 180.0, "Gympi2": 270.0}

_X = np.array([[0, 1], [1, 0]], complex)
_Y = np.array([[0, -1j], [1j, 0]], complex)
_I2 = np.eye(2)


def _rot(pauli, deg):
    return np.cos(np.radians(deg) / 2) * _I2 - 1j * np.sin(np.radians(deg) / 2) * pauli


U1 = {"Gxpi2": _rot(_X, 90), "Gypi2": _rot(_Y, 90), "Gxmpi2": _rot(_X, -90), "Gympi2": _rot(_Y, -90)}


def u2q(theta_p=90.0, theta_1=0.0, theta_2=0.0, phi_zz=0.0, chi=0.0):
    """U(theta_p, theta_1, theta_2, phi_ZZ) (degrees), basis |A B> = 00, 01, 10, 11; optional swap phase chi."""
    th, a1, a2, ph, ch = np.radians([theta_p, theta_1, theta_2, phi_zz, chi])
    c, s = np.cos(th), np.sin(th)
    return np.array([[1, 0, 0, 0],
                     [0, np.exp(1j * a2) * c, 1j * np.exp(1j * (a2 + ch)) * s, 0],
                     [0, 1j * np.exp(1j * (a1 - ch)) * s, np.exp(1j * a1) * c, 0],
                     [0, 0, 0, np.exp(1j * (a1 + a2 + ph))]])


def make_circuits(depths, n_per_depth, seed=1):
    """Random XEB circuits: a list of dicts ``{"m": m, "layers": [[g_A, g_B], ...]}`` with m + 1 layers per circuit
    (the two-qubit gate sits between consecutive layers). Reproducible from ``seed``."""
    rng = np.random.default_rng(seed)
    out = []
    for m in depths:
        for _ in range(n_per_depth):
            layers, prev = [], [None, None]
            for _l in range(int(m) + 1):
                lay = []
                for q in range(2):
                    ok = [g for g in PULSES if g != prev[q] and g != INVERSE.get(prev[q])]
                    g = ok[rng.integers(len(ok))]
                    lay.append(g)
                    prev[q] = g
                layers.append(lay)
            out.append({"m": int(m), "layers": layers})
    return out


_LAYER_CACHE: dict = {}


def _layers(c):
    """Single-qubit layer unitaries of a circuit (cached by identity; the circuit is kept alive in the cache)."""
    e = _LAYER_CACHE.get(id(c))
    if e is None or e[0] is not c:
        e = (c, [np.kron(U1[a], U1[b]) for a, b in c["layers"]])
        _LAYER_CACHE[id(c)] = e
    return e[1]


def ideal_probs(c, U):
    """Ideal output distribution of one circuit for the two-qubit gate U."""
    vs = _layers(c)
    psi = vs[0][:, 0].copy()
    for v in vs[1:]:
        psi = v @ (U @ psi)
    return np.abs(psi) ** 2


_GROUP_CACHE: dict = {}


def _groups(circs):
    """Depth groups with stacked layer unitaries: list of (m, index array, V array n x (m+1) x 4 x 4)."""
    e = _GROUP_CACHE.get(id(circs))
    if e is not None and e[0] is circs:
        return e[1]
    ms = np.array([c["m"] for c in circs])
    out = []
    for m in np.unique(ms):
        idx = np.where(ms == m)[0]
        out.append((int(m), idx, np.array([_layers(circs[i]) for i in idx])))
    _GROUP_CACHE[id(circs)] = (circs, out)
    return out


def ideal_all(circs, U):
    """Ideal output distributions of all circuits (n x 4), vectorised per depth."""
    P = np.zeros((len(circs), D))
    for m, idx, V in _groups(circs):
        psi = V[:, 0, :, 0].copy()
        for j in range(1, m + 1):
            psi = np.einsum("nij,nj->ni", V[:, j], psi @ U.T)
        P[idx] = np.abs(psi) ** 2
    return P


def counts_from_shots(y_a, y_b):
    """Joint outcome probabilities per circuit from thresholded single shots (arrays repetition x circuit, values 0/1)."""
    idx = 2 * np.asarray(y_a).astype(int) + np.asarray(y_b).astype(int)
    n = idx.shape[0]
    return np.stack([(idx == k).sum(0) for k in range(D)], 1) / n, n


def counts_from_dataset(ds):
    """Joint probabilities from an APPEND dataset with y0 = qubit A, y1 = qubit B (dims repetition x acquisition index)."""
    return counts_from_shots(ds.y0.values, ds.y1.values)


def fidelity_per_depth(circs, P_meas, U):
    """Least-squares F(m) per depth for the model U; returns ({m: F}, P_ideal)."""
    P_id = ideal_all(circs, U)
    res = {}
    for m, idx, _ in _groups(circs):
        a = P_id[idx] - 1 / D
        b = P_meas[idx] - 1 / D
        res[m] = float(np.sum(a * b) / np.sum(a * a)) if np.sum(a * a) > 0 else np.nan
    return res, P_id


def _score(circs, P_meas, U):
    P_id = ideal_all(circs, U)
    s = 0.0
    for m, idx, _ in _groups(circs):
        a = P_id[idx] - 1 / D
        b = P_meas[idx] - 1 / D
        den = np.sum(a * a) * np.sum(b * b)
        s += float(np.sum(a * b) ** 2 / den) if den > 0 else 0.0
    return s


def speckle_purity(circs, P_meas, P_id, shots):
    """lambda^2(m) = [Var_c(p_meas) - shot noise] / Var_c(p_ideal) per depth."""
    ms = np.array([c["m"] for c in circs])
    out = {}
    for m in np.unique(ms):
        k = ms == m
        v_meas = np.var(P_meas[k], axis=0).mean()
        v_id = np.var(P_id[k], axis=0).mean()
        shot = np.mean(P_meas[k] * (1 - P_meas[k])) / shots
        out[int(m)] = float((v_meas - shot) / v_id) if v_id > 0 else np.nan
    return out


def fit_decay(fm, floor=0.02):
    """Fit y(m) = A p^m to a {m: y} dict (points <= floor are skipped); returns (A, p, sigma_p)."""
    m = np.array(sorted(fm))
    f = np.array([fm[x] for x in m])
    ok = np.isfinite(f) & (f > floor)
    (A, p), cov = curve_fit(lambda x, A, p: A * p ** x, m[ok], f[ok], p0=[0.9, 0.97], bounds=([0, 0], [1.5, 1]))
    return float(A), float(p), float(np.sqrt(np.diag(cov))[1])


def errors_from_p(p):
    """Pauli (process) and average error per cycle from the depolarising parameter p."""
    return {"pauli_err": (1 - p) * (1 - 1 / D ** 2), "avg_err": (1 - p) * (D - 1) / D}


def fit_unitary(circs, P_meas, x0=(90.0, 0.0, 0.0, 0.0), m_max=None):
    """Fit (theta_p, theta_1, theta_2, phi_ZZ) by Nelder-Mead on the squared-correlation score; returns (x, result)."""
    sel = [i for i, c in enumerate(circs) if m_max is None or c["m"] <= m_max]
    cs = [circs[i] for i in sel]
    pm = P_meas[sel]
    x0 = np.array(x0[:4], float)
    steps = np.array([4.0, 8.0, 8.0, 8.0])
    simplex = np.vstack([x0] + [x0 + np.eye(4)[i] * steps[i] for i in range(4)])
    r = minimize(lambda x: -_score(cs, pm, u2q(*x)), x0, method="Nelder-Mead",
                 options={"xatol": 0.02, "fatol": 1e-9, "maxiter": 3000, "initial_simplex": simplex})
    return r.x, r


def coarse_phi(circs, P_meas, theta=0.0, step=10.0, m_max=None):
    """Grid over phi_ZZ (theta_1 = theta_2 = 0) -> the best start value for :func:`fit_unitary`."""
    sel = [i for i, c in enumerate(circs) if m_max is None or c["m"] <= m_max]
    cs = [circs[i] for i in sel]
    pm = P_meas[sel]
    grid = np.arange(-180.0, 180.0, step)
    sc = [_score(cs, pm, u2q(theta, 0.0, 0.0, ph)) for ph in grid]
    return float(grid[int(np.argmax(sc))])


def analyse(circs, P_meas, shots, model=(90.0, 0.0, 0.0, 0.0), fit_model=True, verbose=True):
    """Full analysis: nominal model, speckle purity, fitted gate. Returns a dict with "nominal", "purity", "fitted"."""
    out = {}
    fm, P_id = fidelity_per_depth(circs, P_meas, u2q(*model))
    A, p, dp = fit_decay(fm)
    out["nominal"] = dict(model=list(model), F=fm, A=A, p=p, dp=dp, **errors_from_p(p))
    lam = speckle_purity(circs, P_meas, P_id, shots)
    try:
        B, u, du = fit_decay(lam)
        out["purity"] = dict(lambda2=lam, B=B, u=u, p_incoh=float(np.sqrt(u)),
                             **{"incoh_" + k: v for k, v in errors_from_p(np.sqrt(u)).items()})
    except Exception as e:  # noqa: BLE001 -- a failed purity fit must not stop the analysis
        out["purity"] = dict(lambda2=lam, error=str(e))
    if fit_model:
        x, _ = fit_unitary(circs, P_meas, x0=model)
        fm2, _ = fidelity_per_depth(circs, P_meas, u2q(*x))
        A2, p2, dp2 = fit_decay(fm2)
        out["fitted"] = dict(params=dict(zip(["theta_p", "theta_1", "theta_2", "phi_zz"], map(float, x))), F=fm2,
                             A=A2, p=p2, dp=dp2, **errors_from_p(p2))
    if verbose:
        n = out["nominal"]
        print("XEB nominal model %s: p %.4f +- %.4f, Pauli err per cycle %.2f %%, avg err %.2f %%" % (
            n["model"], n["p"], n["dp"], 100 * n["pauli_err"], 100 * n["avg_err"]))
        if "u" in out["purity"]:
            print("XEB purity: p_incoh %.4f -> incoherent Pauli err per cycle %.2f %%" % (
                out["purity"]["p_incoh"], 100 * out["purity"]["incoh_pauli_err"]))
        if fit_model:
            f = out["fitted"]
            print("XEB fitted gate %s: p %.4f +- %.4f, Pauli err per cycle %.2f %%" % (
                {k: round(v, 2) for k, v in f["params"].items()}, f["p"], f["dp"], 100 * f["pauli_err"]))
    return out
