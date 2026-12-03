"""Linear, SPAM-corrected process tomography for an arbitrary rotation design.

A run's design is the JSON dataset attribute ``tomo_design`` (version 1) written by the qqea.schedules QPT builders::

    {"version": 1, "kind": "qpt", "qubits": ["qubit1", "qubit2"],          # bit order = y0, y1
     "prep": {"qubit1": [[theta_deg, phi_deg], ...], "qubit2": [...]},
     "meas": {"qubit1": [[theta_deg, phi_deg], ...], "qubit2": [...]},     # rotations actually played (flip applied)
     "outcomes": "all" | "00", "flip": {"qubit1": 0 | 1, "qubit2": 0 | 1},
     "order": "prep_major", "reference": "interleaved" | "none", "preset": "cardinal6" | "tetra4" | ... | null}

Conventions: Rxy(theta, phi) = exp(-i theta/2 (cos phi X + sin phi Y)) (quantify's Rxy); [0, 0] is an idle of the same length;
preparation acts on |00>, the measurement rotation is applied before the Z readout. Setting index
((a * n_p2 + b) * n_m1 + c) * n_m2 + d over (prep Q1, prep Q2, meas Q1, meas Q2); with an interleaved reference, even acquisitions
are the gate and odd ones the identity reference of the same setting. Outcome index o = 2 * q1 + q2 (bits y0 = Q1, y1 = Q2, 1 = excited).
Datasets without ``tomo_design`` are read as the legacy 6-rotation design: preset ``cardinal6``.

Reconstruction (no positivity constraint, never projected to CPTP maps):
    S0 = [vec(R_s |00><00| R_s^dag)]_s  (16 x n_states),   M0 = [vec(R_m^dag Pi_o R_m)^dag]_(m, o)  (n_effects x 16)
    E = M0+ I S0+,   G = (M0 E^(1-w))+ P (E^w S0)+
w = 0.5 is the equal split of Maurya et al. (their appendix form, the default "usc" map);
w_opt minimises the negative Choi weight; "ebpt" is Blume-Kohout, Rudinger, Proctor (arXiv:2412.16293) Eq. 11; "raw" is G0 = M0+ P S0+.
Runs are pooled before the reconstruction: within a group of runs with the same design, P is the shot-weighted mean; groups with
different measurement rotations (e.g. readout-flip patterns) are stacked as extra effect rows, each weighted by the square root of its
shot share (weighted least squares). Bits are never un-flipped: M0 comes from the rotations actually played, which stays exact with
imperfect pulses.

iSWAP family (paper Eq. 15; basis |Q1 Q2> = 00, 01, 10, 11), angles in degrees here:
    U(theta_p, theta_1, theta_2, phi_ZZ) = [[1, 0, 0, 0],
                                            [0, e^{i th2} cos th_p, i e^{i th2} sin th_p, 0],
                                            [0, i e^{i th1} sin th_p, e^{i th1} cos th_p, 0],
                                            [0, 0, 0, e^{i (th1 + th2 + phi_ZZ)}]]
theta_p = 90 deg for iSWAP, 45 deg for sqrt(iSWAP).
Reported number (default): F_avg = (4 F_pro + 1)/5 of the w = 0.5 map to the target U(90, 0, 0, phi_ZZ),
phi_ZZ fitted on a 1 deg grid (with the -i swap, U(90, 180, 180, phi_ZZ), also tried), then refined to 0.1 deg (sign convention:
U_target). Optional metric "eq15": the full fit over (theta_p, theta_1, theta_2, phi_ZZ). Gauge-free cross-checks from the same map: the eigenvalue F
(pyGSTi eigenvalue_avg_gate_infidelity) and the non-unitary invariant F = 1 - 3/4 (1 - sqrt(u)), u = (sum |lambda|^2 - 1)/15.
Errors: bootstrap over runs (gate and reference of a run stay paired), phi refitted within +-20 deg, B = 200, numpy default_rng(7).
"""
import json
from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import expm, sqrtm

from .._paulis import PAULI_2Q, sigma_x, sigma_y

U_ISWAP = np.array([[1, 0, 0, 0], [0, 0, 1j, 0], [0, 1j, 0, 0], [0, 0, 0, 1]])
QUBITS = ("qubit1", "qubit2")
TETRA = float(np.degrees(np.arccos(-1 / 3)))                     # 109.47 deg

PRESETS = {
    # the legacy 6 rotations, in their order: I, X180, Y90, -Y90, -X90, X90
    "cardinal6": [[0, 0], [180, 0], [90, 90], [-90, 90], [-90, 0], [90, 0]],
    # |0> and three states on the tetrahedron
    "tetra4": [[0, 0], [TETRA, 0], [TETRA, 120], [TETRA, 240]],
    # Z, X, Y measurement bases (I, Y90, -X90) and the same bases with the readout projector inverted (X180, -Y90, X90)
    "pauli3": [[0, 0], [90, 90], [-90, 0]],
    "pauli3_flip": [[180, 0], [-90, 90], [90, 0]],
}


# ----------------------------------------------------------------------------- design
def rxy(theta_deg, phi_deg):
    """Rxy(theta, phi) = exp(-i theta/2 (cos phi X + sin phi Y)), angles in degrees."""
    th, ph = np.radians(theta_deg), np.radians(phi_deg)
    return expm(-0.5j * th * (np.cos(ph) * sigma_x + np.sin(ph) * sigma_y))


def vec(A):
    """Column-stacking vectorisation (qutip's convention: vec(A X B) = (B^T kron A) vec(X))."""
    return np.asarray(A).ravel(order="F")


@dataclass
class Design:
    """Preparation and measurement rotations of one QPT run (lists of [theta_deg, phi_deg] per qubit, Q1 first)."""
    prep: tuple
    meas: tuple
    outcomes: str = "all"
    reference: str = "interleaved"
    flip: dict = field(default_factory=lambda: {q: 0 for q in QUBITS})
    preset: str = None
    qubits: tuple = QUBITS

    def __post_init__(self):
        self.prep = tuple(tuple(map(tuple, p)) for p in self.prep)
        self.meas = tuple(tuple(map(tuple, m)) for m in self.meas)
        if self.outcomes not in ("all", "00"):
            raise ValueError(f"outcomes must be 'all' or '00', not {self.outcomes!r}")
        if self.reference not in ("interleaved", "none"):
            raise ValueError(f"reference must be 'interleaved' or 'none', not {self.reference!r}")

    # -- construction
    @classmethod
    def from_record(cls, rec):
        """From the ``tomo_design`` record (dict or JSON string)."""
        rec = json.loads(rec) if isinstance(rec, (str, bytes)) else dict(rec)
        if rec.get("version") != 1:
            raise ValueError(f"tomo_design version {rec.get('version')!r} is not supported (expected 1)")
        if rec.get("kind", "qpt") != "qpt":
            raise ValueError(f"tomo_design kind {rec.get('kind')!r} is not a QPT design")
        if rec.get("order", "prep_major") != "prep_major":
            raise ValueError(f"tomo_design order {rec.get('order')!r} is not supported")
        q = tuple(rec.get("qubits", QUBITS))
        return cls(prep=[rec["prep"][k] for k in q], meas=[rec["meas"][k] for k in q], outcomes=rec.get("outcomes", "all"),
                   reference=rec.get("reference", "interleaved"), flip=dict(rec.get("flip", {k: 0 for k in q})),
                   preset=rec.get("preset"), qubits=q)

    @classmethod
    def legacy(cls, outcomes="00"):
        """The legacy design: 6 x 6 preparations x 6 x 6 measurement rotations, interleaved identity reference."""
        c = PRESETS["cardinal6"]
        return cls(prep=[c, c], meas=[c, c], outcomes=outcomes, reference="interleaved", preset="cardinal6")

    @classmethod
    def from_presets(cls, prep, meas, outcomes="all", flip=(0, 0)):
        """prep / meas: a preset name (both qubits) or a pair of names, e.g. from_presets("tetra4", ("pauli3", "pauli3_flip"))."""
        pp = (prep, prep) if isinstance(prep, str) else prep
        mm = (meas, meas) if isinstance(meas, str) else meas
        return cls(prep=[PRESETS[p] for p in pp], meas=[PRESETS[m] for m in mm], outcomes=outcomes,
                   flip=dict(zip(QUBITS, flip)), preset=prep if isinstance(prep, str) else None)

    def record(self):
        """The ``tomo_design`` record of this design (JSON string)."""
        return json.dumps({"version": 1, "kind": "qpt", "qubits": list(self.qubits),
                           "prep": {q: [list(r) for r in p] for q, p in zip(self.qubits, self.prep)},
                           "meas": {q: [list(r) for r in m] for q, m in zip(self.qubits, self.meas)},
                           "outcomes": self.outcomes, "flip": dict(self.flip), "order": "prep_major",
                           "reference": self.reference, "preset": self.preset})

    # -- sizes
    @property
    def n_prep(self):
        return len(self.prep[0]) * len(self.prep[1])

    @property
    def n_meas(self):
        return len(self.meas[0]) * len(self.meas[1])

    @property
    def n_settings(self):
        return self.n_prep * self.n_meas

    @property
    def n_acq(self):
        return self.n_settings * (2 if self.reference == "interleaved" else 1)

    def outcome_list(self, outcomes=None):
        o = self.outcomes if outcomes is None else outcomes
        return (0, 1, 2, 3) if o == "all" else (0,)

    def meas_key(self, outcomes=None):
        """Runs with the same key pool by averaging; different keys are stacked as separate effect rows."""
        return (self.meas, tuple(self.outcome_list(outcomes)))

    # -- matrices
    def states(self):
        """S0: 16 x n_prep, columns vec(R_a kron R_b |00><00| (...)^dag), prep Q1 major."""
        r00 = np.zeros((4, 4)); r00[0, 0] = 1
        cols = []
        for a in self.prep[0]:
            for b in self.prep[1]:
                U = np.kron(rxy(*a), rxy(*b))
                cols.append(vec(U @ r00 @ U.conj().T))
        return np.array(cols).T

    def effects(self, outcomes=None):
        """M0: (n_meas * n_outcomes) x 16, rows vec(R^dag Pi_o R)^dag, meas Q1 major, outcome fastest."""
        rows = []
        for c in self.meas[0]:
            for d in self.meas[1]:
                U = np.kron(rxy(*c), rxy(*d))
                for o in self.outcome_list(outcomes):
                    Pi = np.zeros((4, 4)); Pi[o, o] = 1
                    rows.append(vec(U.conj().T @ Pi @ U).conj())
        return np.array(rows)


# ----------------------------------------------------------------------------- data
@dataclass
class Run:
    """One run: outcome probabilities per setting for the gate and the identity reference (shape n_settings x 4)."""
    design: Design
    gate: np.ndarray
    ref: np.ndarray
    shots: int
    tuid: str = None
    readout: np.ndarray = None          # [[F_g, F_e] Q1, [F_g, F_e] Q2] of the run's readout calibration (MLE methods only)

    def matrices(self, outcomes=None):
        """(P, I): (n_meas * n_outcomes) x n_prep, rows ordered as Design.effects."""
        outs = list(self.design.outcome_list(outcomes))
        d = self.design

        def mat(x):
            x = np.asarray(x).reshape(d.n_prep, d.n_meas, 4)[:, :, outs]          # [prep, meas, outcome]
            return x.transpose(1, 2, 0).reshape(d.n_meas * len(outs), d.n_prep)
        return mat(self.gate), mat(self.ref)


def design_of(ds):
    """Design of a quantify dataset: its ``tomo_design`` attribute, or the legacy 6-rotation design."""
    rec = ds.attrs.get("tomo_design")
    if rec is not None:
        return Design.from_record(rec)
    d = Design.legacy()
    if ds["y0"].shape[-1] != d.n_acq:
        raise ValueError(f"dataset {ds.attrs.get('tuid')} has no tomo_design attribute and {ds['y0'].shape[-1]} acquisitions, "
                         f"not the {d.n_acq} of the legacy design")
    return d


def run_from_dataset(ds, outcomes=None):
    """Run from a dataset with per-shot thresholded bits y0 (Q1), y1 (Q2) of shape (repetition, acquisition).
    outcomes overrides the design's outcome mode ('all' / '00'); the per-shot bits always give all four."""
    d = design_of(ds)
    if outcomes is not None:
        d = Design(prep=d.prep, meas=d.meas, outcomes=outcomes, reference=d.reference, flip=d.flip, preset=d.preset, qubits=d.qubits)
    y0, y1 = np.asarray(ds["y0"].values), np.asarray(ds["y1"].values)
    if y0.ndim != 2:
        raise ValueError("expected per-shot bits y0, y1 with dims (repetition, acquisition)")
    if y0.shape[1] != d.n_acq:
        raise ValueError(f"{y0.shape[1]} acquisitions, design expects {d.n_acq}")
    b0, b1 = np.rint(y0).astype(int), np.rint(y1).astype(int)
    q = np.stack([((b0 == i) & (b1 == j)).mean(0) for i in (0, 1) for j in (0, 1)], -1)      # (acq, 4), o = 2 q1 + q2
    if d.reference == "interleaved":
        gate, ref = q[0::2], q[1::2]
    else:
        gate, ref = q, np.full_like(q, np.nan)
    return Run(design=d, gate=gate, ref=ref, shots=int(y0.shape[0]), tuid=ds.attrs.get("tuid"))


def load_runs(tuids, outcomes=None, readout=False):
    """Runs from quantify dataset tuids (the quantify data directory must be set). readout=True also attaches each run's measured
    readout (readout_for_run), needed by the MLE methods."""
    from quantify_core.data.handling import load_dataset
    runs = []
    for t in tuids:
        r = run_from_dataset(load_dataset(t), outcomes)
        if readout:
            r.readout = readout_for_run(r.tuid, r.design.qubits)
        runs.append(r)
    return runs


def run_from_npz(path, outcomes="00"):
    """Run from a pooled-P(00) npz file (keys p00, ref_p00, shots, readout; optional tomo_design)."""
    z = np.load(path, allow_pickle=False)
    d = Design.from_record(str(z["tomo_design"])) if "tomo_design" in z.files else Design.legacy("00")
    if outcomes != "00" and d.outcomes != "all":
        raise ValueError("an npz file with P(00) only supports outcomes '00'")
    g = np.full((d.n_settings, 4), np.nan); r = np.full((d.n_settings, 4), np.nan)
    g[:, 0] = np.ravel(z["p00"]); r[:, 0] = np.ravel(z["ref_p00"])
    d = Design(prep=d.prep, meas=d.meas, outcomes="00", reference=d.reference, flip=d.flip, preset=d.preset, qubits=d.qubits)
    return Run(design=d, gate=g, ref=r, shots=int(z["shots"]), tuid=str(path),
               readout=np.asarray(z["readout"], float) if "readout" in z.files else None)


# readout of a run: the last multiplexed readout calibration before it, classified with the run's own thresholds
CAL_NAME = "Multiplexed Readout Calibration"


def readout_calibration_before(tuid, datadir=None):
    """tuid of the last CAL_NAME dataset saved before tuid in the quantify data directory (searching back over earlier days)."""
    import glob
    import os
    from quantify_core.data.handling import get_datadir
    root = datadir or get_datadir()
    days = sorted(d for d in os.listdir(root) if len(d) == 8 and d.isdigit() and d <= tuid[:8])
    for day in reversed(days):
        cands = sorted(os.path.basename(p)[:26] for p in glob.glob(os.path.join(root, day, "*"))
                       if os.path.basename(p)[27:] == CAL_NAME and os.path.basename(p)[:26] < tuid[:26])
        if cands:
            return cands[-1]
    raise FileNotFoundError(f"no {CAL_NAME!r} dataset before {tuid}")


def readout_from_calibration(cal_tuid, run_tuid, qubits=QUBITS):
    """[[F_g, F_e] per qubit] from the calibration's IQ shots (x0 = prepared state; y0, y1 = I, Q of the first qubit, y2, y3 of the
    second), classified with the acq_rotation / acq_threshold in the run's snapshot (Qblox thresholded acquisition: rotate I + iQ by
    exp(+i rot) and call the shot excited if the real part >= threshold)."""
    from quantify_core.data.handling import load_dataset, load_snapshot
    ds = load_dataset(cal_tuid)
    st = ds.x0.values
    inst = load_snapshot(run_tuid)["instruments"]
    out = []
    for k, q in enumerate(qubits):
        m = inst[q]["submodules"]["measure"]["parameters"]
        rot, thr = m["acq_rotation"]["value"], m["acq_threshold"]["value"]
        z = ds[f"y{2 * k}"].values + 1j * ds[f"y{2 * k + 1}"].values
        exc = (z * np.exp(1j * np.radians(rot))).real >= thr
        out.append((float(1 - exc[st == 0].mean()), float(exc[st == 1].mean())))
    return np.array(out)


def readout_for_run(tuid, qubits=QUBITS, datadir=None):
    """Measured readout of a run: the last calibration before it, classified with the run's thresholds."""
    return readout_from_calibration(readout_calibration_before(tuid, datadir), tuid, qubits)


def pool(runs, outcomes=None):
    """Pooled (P, I, S0, M0) for the reconstruction: shot-weighted mean within each measurement group, groups stacked as effect rows
    weighted by sqrt(shot share). All runs must share the preparation set."""
    if not runs:
        raise ValueError("no runs")
    prep = runs[0].design.prep
    groups = {}
    for r in runs:
        if r.design.prep != prep:
            raise ValueError("runs with different preparation sets cannot be pooled")
        groups.setdefault(r.design.meas_key(outcomes), []).append(r)
    total = sum(r.shots for r in runs)
    S0 = runs[0].design.states()
    Ps, Is, Ms = [], [], []
    for grp in groups.values():
        n = np.array([r.shots for r in grp], float)
        mats = [r.matrices(outcomes) for r in grp]
        P = sum(w * m[0] for w, m in zip(n, mats)) / n.sum()
        I = sum(w * m[1] for w, m in zip(n, mats)) / n.sum()
        s = np.sqrt(n.sum() / total)
        Ps.append(s * P); Is.append(s * I); Ms.append(s * grp[0].design.effects(outcomes))
    return np.vstack(Ps), np.vstack(Is), S0, np.vstack(Ms)


# ----------------------------------------------------------------------------- reconstruction
def _power(E, a):
    """E^a by eigendecomposition (principal branch); a = 0.5 equals scipy's sqrtm for a diagonalisable E."""
    w, V = np.linalg.eig(E)
    return V @ np.diag(w.astype(complex) ** a) @ np.linalg.inv(V)


def spam_map(I, S0, M0):
    """E = M0+ I S0+ from the identity reference."""
    return np.linalg.pinv(M0) @ I @ np.linalg.pinv(S0)


def reconstruct(P, I, S0, M0, method="usc", w=0.5):
    """16 x 16 column-stacked superoperator of the gate.
    method: "usc" (split w of the SPAM map; w = 0.5 = Maurya et al. equal split), "wopt" (w minimising the Choi negativity),
    "ebpt" (EBPT Eq. 11, rank-16 truncation), "raw" (no SPAM correction)."""
    if method == "raw":
        return np.linalg.pinv(M0) @ P @ np.linalg.pinv(S0)
    if method == "ebpt":
        return _ebpt(P, I, S0, M0)
    if method == "wopt":
        w = optimal_split(P, I, S0, M0)
    elif method != "usc":
        raise ValueError(f"unknown method {method!r}")
    E = spam_map(I, S0, M0)
    if w == 0.5:
        Eh = sqrtm(E)
        return np.linalg.pinv(M0 @ Eh) @ P @ np.linalg.pinv(Eh @ S0)
    return np.linalg.pinv(M0 @ _power(E, 1 - w)) @ P @ np.linalg.pinv(_power(E, w) @ S0)


def _truncate(A, k=16):
    u, s, vh = np.linalg.svd(A)
    s[k:] = 0
    return (u[:, :len(s)] * s) @ vh[:len(s)]


def _ebpt(P, I, S0, M0, truncate_P=True):
    It = _truncate(I)
    Pt = _truncate(P) if truncate_P else P
    Sm = np.linalg.pinv(M0) @ It
    Mm = It @ np.linalg.pinv(Sm)
    Ms = It @ np.linalg.pinv(S0)
    Ss = np.linalg.pinv(Ms) @ It
    E = np.linalg.pinv(Mm) @ It @ np.linalg.pinv(Ss)
    Eh = sqrtm(E)
    return np.linalg.pinv(Mm @ Eh) @ Pt @ np.linalg.pinv(Eh @ Ss)


def choi(S):
    """Choi matrix J = sum_ij |i><j| kron S(|i><j|) (trace 4 for a trace-preserving map)."""
    S = np.asarray(S)
    J = np.zeros((16, 16), complex)
    for i in range(4):
        for j in range(4):
            Eij = np.zeros((4, 4)); Eij[i, j] = 1
            J += np.kron(Eij, (S @ vec(Eij)).reshape(4, 4, order="F"))
    return J


def choi_negativity(S):
    """Sum of the negative eigenvalues of the (Hermitised) Choi matrix; 0 for a completely positive map."""
    J = choi(S)
    v = np.linalg.eigvalsh((J + J.conj().T) / 2)
    return float(v[v < 0].sum())


def optimal_split(P, I, S0, M0, bounds=(0.0, 0.5)):
    """Split w in [0, 0.5] whose map has the smallest Choi negativity."""
    from scipy.optimize import minimize_scalar
    res = minimize_scalar(lambda w: -choi_negativity(reconstruct(P, I, S0, M0, "usc", w)), bounds=bounds, method="bounded",
                          options=dict(xatol=1e-3))
    return float(res.x)


# ----------------------------------------------------------------------------- metrics
def F_pro(S, U):
    """Process fidelity Tr(S_U^dag S) / 16 to a unitary, S_U = U* kron U (no renormalisation)."""
    U = np.asarray(U, complex)
    return float(np.real(np.trace(np.kron(U.conj(), U).conj().T @ S)) / 16)


def F_avg(F_pro_value, d=4):
    return (d * F_pro_value + 1) / (d + 1)


def U15(theta_p, theta_1, theta_2, phi_zz):
    """Paper Eq. 15, angles in degrees: the iSWAP family U(theta_p, theta_1, theta_2, phi_ZZ) (module docstring)."""
    tp, t1, t2, pz = np.radians([theta_p, theta_1, theta_2, phi_zz])
    c, s = np.cos(tp), np.sin(tp)
    return np.array([[1, 0, 0, 0],
                     [0, np.exp(1j * t2) * c, 1j * np.exp(1j * t2) * s, 0],
                     [0, 1j * np.exp(1j * t1) * s, np.exp(1j * t1) * c, 0],
                     [0, 0, 0, np.exp(1j * (t1 + t2 + pz))]])


def U_target(phi_zz_deg, sign=1):
    """The reported target U(90, 0, 0, phi_ZZ) of Eq. 15 (sign = -1: the -i swap, U(90, 180, 180, phi_ZZ)).

    Sign convention (do not "fix" it): the reconstruction frame is the complex conjugate of exp(-iHt). In it
    phi_ZZ = +360 deg x zeta_ZZ x t and the swap appears as +i.
    Under exp(-iHt) every angle changes sign and the swap is -i: U15(tp, t1, t2, pz).conj() is Eq. 15 with -i in place of i and the
    angles (tp, -t1, -t2, -pz); in particular U_target(phi, +1).conj() == U_target(-phi, -1). Quote which convention an angle
    belongs to."""
    return U15(90.0, 0.0, 0.0, phi_zz_deg) if sign > 0 else U15(90.0, 180.0, 180.0, phi_zz_deg)


def ptm(S):
    """16 x 16 Pauli transfer matrix R_ij = Tr[P_i S(P_j)] / 4 (Paulis in II, IX, ..., ZZ order, Q1 first)."""
    S = np.asarray(S)
    return np.real(np.array([[np.trace(Pi @ (S @ vec(Pj)).reshape(4, 4, order="F")) / 4 for Pj in PAULI_2Q] for Pi in PAULI_2Q]))


def invariant(S):
    """Non-unitary F_avg from the PTM eigenvalue magnitudes: 1 - 3/4 (1 - sqrt(u)), u = (sum |lambda|^2 - 1) / 15."""
    u = (np.sum(np.abs(np.linalg.eigvals(ptm(S))) ** 2) - 1) / 15
    return float(1 - 0.75 * (1 - np.sqrt(u)))


def _phi_grid(center=None, half=20.0):
    """Coarse 1 deg grid: all angles, or +-half around center."""
    return np.arange(-180, 180, 1.0) if center is None else np.arange(center - half, center + half + 0.5, 1.0)


def _phi_fine(p0):
    """0.1 deg refinement within +-1 deg of a coarse optimum."""
    return np.round(p0 + np.arange(-1.0, 1.05, 0.1), 1)


def target_fidelity(S, phi=None, sign=None, center=None):
    """F_avg to the target U(90, 0, 0, phi_ZZ): phi_ZZ fixed, or fitted (1 deg grid over all angles or +-20 deg around center, both
    swap signs unless sign is given, then 0.1 deg refinement within +-1 deg of the optimum at its sign). Returns (F_avg, phi_ZZ, sign)."""
    f = lambda p, s: F_avg(F_pro(S, U_target(p, s)))
    if phi is not None:
        s = sign if sign is not None else max((1, -1), key=lambda x: f(phi, x))
        return f(phi, s), float(phi), s
    signs = [sign] if sign is not None else (1, -1)
    _, p0, s0 = max(((f(p, s), float(p), s) for s in signs for p in _phi_grid(center)), key=lambda x: x[0])
    return max(((f(p, s0), float(p), s0) for p in _phi_fine(p0)), key=lambda x: x[0])


def eigenvalue_fidelity(S, phi=None, center=None):
    """Eigenvalue F_avg to U(90, 0, 0, phi_ZZ) (pyGSTi eigenvalue_avg_gate_infidelity on the PTMs), phi_ZZ fixed or fitted as in
    target_fidelity (1 deg grid, then 0.1 deg within +-1 deg). Returns (F, phi_ZZ). The spectrum is the same for both swap signs
    (phi_ZZ -> -phi_ZZ), so +i is used."""
    from pygsti.baseobjs import Basis
    from pygsti.report import reportables as rp
    pb = Basis.cast("pp", 16)
    A = ptm(S)
    f = lambda p: 1 - float(rp.eigenvalue_avg_gate_infidelity(A, ptm(np.kron(U_target(p).conj(), U_target(p))), pb))
    if phi is not None:
        return f(phi), float(phi)
    _, p0 = max(((f(p), float(p)) for p in _phi_grid(center)), key=lambda x: x[0])
    return max(((f(p), float(p)) for p in _phi_fine(p0)), key=lambda x: x[0])


def closest_unitary(S):
    """Unitary of the dominant Choi eigenvector (polar decomposition)."""
    J = choi(S)
    w, v = np.linalg.eigh((J + J.conj().T) / 2)
    K = v[:, -1].reshape(4, 4).T
    u, _, vh = np.linalg.svd(K)
    return u @ vh


def eq15_fit(S, start=None, sign=1):
    """Full Eq. 15 fit: maximise F_pro over (theta_p, theta_1, theta_2, phi_ZZ) (Nelder-Mead from start = (90, 0, 0, phi_ZZ of the
    target fit), or (90, 180, 180, phi_ZZ) for the -i swap). Returns (F_avg, dict of the four angles in degrees)."""
    from scipy.optimize import minimize
    if start is None:
        _, pz, sign = target_fidelity(S)
        start = (90.0, 0.0, 0.0, pz) if sign > 0 else (90.0, 180.0, 180.0, pz)
    x0 = np.asarray(start, float)
    # explicit 1 deg starting simplex: scipy's default steps are 0.00025 for parameters that start at 0 (theta_1, theta_2), and the
    # search can then stop on the flat theta_1 - theta_2 direction before the optimum
    simplex = np.vstack([x0, x0 + np.eye(4)])
    res = minimize(lambda x: -F_pro(S, U15(*x)), x0, method="Nelder-Mead",
                   options=dict(xatol=1e-4, fatol=1e-13, maxiter=8000, initial_simplex=simplex))
    ang = dict(zip(("theta_p", "theta_1", "theta_2", "phi_zz"), map(float, res.x)))
    return F_avg(-res.fun), ang


def own_fidelity(S):
    """F_avg to the map's own closest unitary (split-dependent; for an idle)."""
    return F_avg(F_pro(S, closest_unitary(S)))


# ----------------------------------------------------------------------------- analysis
METHODS = ("usc", "wopt", "ebpt", "raw", "mle", "mle0")
METRICS = ("target", "eq15", "dressed", "own", "invariant", "eigen")


def zz_unitary(zz_edge_hz, t):
    """exp(-i H t) of static ZZ, H = 2 pi zz |11><11| in the edge convention (phase -2 pi zz t on |11>), in this module's frame."""
    return np.diag([1, 1, 1, np.exp(-2j * np.pi * zz_edge_hz * t)])


def dressed(U, zz_edge_hz, t):
    """U_zz(t) U U_zz(t): a gate dressed with static ZZ for t on each side. With static ZZ during the idle gaps between pulse layers,
    a gate run has a gap g before and after the gate block and the identity reference one gap g; the equal-split (w = 0.5) map then
    is the gate dressed with t = g / 2 (E^1/2 removes half of the reference gap on each side), not the bare gate."""
    Z = zz_unitary(zz_edge_hz, t)
    return Z @ np.asarray(U, complex) @ Z


def eigenvalue_fidelity_to(S, U):
    """Eigenvalue F_avg to any 4 x 4 unitary (pyGSTi eigenvalue_avg_gate_infidelity on the PTMs; gauge-independent)."""
    from pygsti.baseobjs import Basis
    from pygsti.report import reportables as rp
    U = np.asarray(U, complex)
    return 1 - float(rp.eigenvalue_avg_gate_infidelity(ptm(S), ptm(np.kron(U.conj(), U)), Basis.cast("pp", 16)))


def evaluate(S, gate="iswap", eigen=True, phi=None, sign=None, center=None, eq15=True, U_target=None, dress=None):
    """Metrics of one map: F (the reported metric), invariant, own, choi_neg, and
      - U_target given (any 4 x 4 unitary, in this module's rotation convention rxy): target = F_avg to it, eigen = eigenvalue F to it;
        with dress = (zz_edge_hz, t) also dressed / eigen_dressed = the same to dressed(U_target, zz_edge_hz, t);
      - gate "iswap" (default): target = F_avg to U(90, 0, 0, phi_ZZ) with phi_zz, sign fitted; eq15 (+ eq15_angles); eigen (phi_zz_eigen);
      - gate "idle": F = own closest unitary."""
    out = {"invariant": invariant(S), "choi_neg": choi_negativity(S), "own": own_fidelity(S)}
    if U_target is not None:
        U = np.asarray(U_target, complex)
        out["F"] = out["target"] = F_avg(F_pro(S, U))
        if eigen:
            out["eigen"] = eigenvalue_fidelity_to(S, U)
        if dress is not None:
            Ud = dressed(U, *dress)
            out["dressed"] = F_avg(F_pro(S, Ud))
            if eigen:
                out["eigen_dressed"] = eigenvalue_fidelity_to(S, Ud)
        return out
    if dress is not None:
        raise ValueError("dress needs U_target (for the iSWAP family the fitted phi_ZZ already absorbs static ZZ)")
    if gate == "idle":
        out["F"] = out["target"] = out["own"]
        return out
    out["F"], out["phi_zz"], out["sign"] = target_fidelity(S, phi, sign, center)
    out["target"] = out["F"]
    if eq15:
        st = (90.0, 0.0, 0.0, out["phi_zz"]) if out["sign"] > 0 else (90.0, 180.0, 180.0, out["phi_zz"])
        out["eq15"], out["eq15_angles"] = eq15_fit(S, start=st)
    if eigen:
        out["eigen"], out["phi_zz_eigen"] = eigenvalue_fidelity(S, center=None if center is None else out["phi_zz"])
    return out


def _map(runs, method, outcomes, w, mle_kw):
    if method in ("mle", "mle0"):
        from . import mle
        return mle.reconstruct(runs, outcomes, readout_aware=(method == "mle"), **mle_kw)["corr"]
    P, I, S0, M0 = pool(runs, outcomes)
    return reconstruct(P, I, S0, M0, "usc" if method == "wopt" else method, w)


def _resample_metrics(Sb, res, gate, eigen, eq15, phi, U_target, dress):
    """The bootstrap's metrics of one resampled map (phi_ZZ refitted near the pooled value, Eq. 15 started from the pooled fit)."""
    m = {"own": own_fidelity(Sb), "invariant": invariant(Sb)}
    if U_target is not None:
        U = np.asarray(U_target, complex)
        m["F"] = F_avg(F_pro(Sb, U))
        if eigen:
            m["eigen"] = eigenvalue_fidelity_to(Sb, U)
        if dress is not None:
            Ud = dressed(U, *dress)
            m["dressed"] = F_avg(F_pro(Sb, Ud))
            if eigen:
                m["eigen_dressed"] = eigenvalue_fidelity_to(Sb, Ud)
        return m
    if gate == "idle":
        m["F"] = m["own"]
        return m
    m["F"], m["phi_zz"], _ = target_fidelity(Sb, phi=phi, sign=res["sign"], center=None if phi is not None else res["phi_zz"])
    if eq15:
        a = res["eq15_angles"]
        m["eq15"], ab = eq15_fit(Sb, start=(a["theta_p"], a["theta_1"], a["theta_2"], a["phi_zz"]))
        m.update(theta_p=ab["theta_p"], theta_1=ab["theta_1"], theta_2=ab["theta_2"], eq15_phi_zz=ab["phi_zz"])
    if eigen:
        m["eigen"] = eigenvalue_fidelity(Sb, phi=phi, center=res["phi_zz_eigen"])[0]
    return m


def analyze(runs, method="usc", outcomes=None, gate="iswap", boot=200, seed=7, eigen=True, w=None, phi=None, eq15=True,
            U_target=None, dress=None, **mle_kw):
    """Pooled reconstruction of runs and its metrics, with a bootstrap over runs (gate and reference paired; for the iSWAP family
    phi_ZZ is refitted within +-20 deg of the pooled phi_ZZ with the same swap sign; for "wopt" the pooled w is kept).
    method: usc (default, the reported map), wopt, ebpt, raw (linear); mle (readout-aware, needs Run.readout), mle0 (ideal readout).
    Target: the iSWAP family U(90, 0, 0, phi_ZZ) (default, phi fixes phi_ZZ instead of fitting it), gate="idle" (own closest
    unitary), or U_target = any 4 x 4 unitary (then eq15 and phi do not apply); dress = (zz_edge_hz, t) adds the F to
    dressed(U_target, zz_edge_hz, t) (see dressed()). mle_kw go to mle.reconstruct (zz_edge_hz, pre, post, envelope, ...).
    Returns a dict with the pooled metrics (evaluate), the bootstrap standard deviations ("sd"), w, the number of runs, the
    summed shots and the map."""
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, not {method!r}")
    if method in ("usc", "wopt"):
        if w is None:
            w = optimal_split(*pool(runs, outcomes)) if method == "wopt" else 0.5
    eq15 = eq15 and U_target is None and gate == "iswap"
    S = _map(runs, method, outcomes, w, mle_kw)
    res = evaluate(S, gate, eigen, phi=phi, eq15=eq15, U_target=U_target, dress=dress)
    res.update(method=method, w=w if method in ("usc", "wopt") else None, runs=len(runs),
               shots=int(sum(r.shots for r in runs)), map=S)
    if boot and len(runs) >= 3:
        rng = np.random.default_rng(seed)
        vals = {}
        for _ in range(boot):
            ix = rng.integers(0, len(runs), len(runs))
            Sb = _map([runs[i] for i in ix], method, outcomes, w, mle_kw)
            for k, v in _resample_metrics(Sb, res, gate, eigen, eq15, phi, U_target, dress).items():
                vals.setdefault(k, []).append(v)
        res["sd"] = {k: float(np.nanstd(v)) for k, v in vals.items()}
        res["sd"]["target"] = res["sd"]["F"]
    return res
