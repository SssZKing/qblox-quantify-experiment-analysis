"""qqea.tomography.qpt.design: design-based linear SPAM-corrected QPT.

Known-truth tests use noiseless data generated with the design's own states and effects, a gate (U(90, 0, 0, phi_ZZ) of Eq. 15 followed by amplitude
damping on both qubits) and an asymmetric readout confusion. Readout error is a SPAM error that is the same with and without the gate,
so the equal-split map is a similarity transform of the true gate: its PTM eigenvalues (the invariant) are exact, its F to the target
is not (the known equal-split offset, about +0.1 %).
"""
import json

import numpy as np
import pytest
from scipy.linalg import sqrtm

from qqea.tomography.qpt import design as qd

PHI = -60.0


def amp_damp_kraus(g):
    """Kraus operators of amplitude damping with probability g on one qubit."""
    return [np.array([[1, 0], [0, np.sqrt(1 - g)]]), np.array([[0, np.sqrt(g)], [0, 0]])]


def two_qubit_damping(g1, g2):
    """Column-stacked superoperator sum_k K* kron K of independent damping, K = K1 kron K2 (Q1 first)."""
    return sum(np.kron(np.kron(a, b).conj(), np.kron(a, b)) for a in amp_damp_kraus(g1) for b in amp_damp_kraus(g2))


@pytest.fixture(scope="module")
def true_gate():
    U = qd.U_target(PHI)
    return two_qubit_damping(0.008, 0.011) @ np.kron(U.conj(), U)


def confusion(fg=(0.98, 0.97), fe=(0.92, 0.93)):
    """C[measured o, true o'] for o = 2 q1 + q2."""
    c = [np.array([[fg[q], 1 - fe[q]], [1 - fg[q], fe[q]]]) for q in (0, 1)]
    return np.kron(c[0], c[1])


def simulate(design, G, C):
    """Noiseless outcome probabilities (n_settings x 4) of gate and reference for a design, gate superoperator G, readout C."""
    S0 = design.states()
    E_true = design.effects("all")                                           # rows (meas, o')
    nm = design.n_meas
    gate, ref = [], []
    for X, out in ((G, gate), (np.eye(16), ref)):
        p_true = (E_true @ X @ S0).reshape(nm, 4, design.n_prep)            # [meas, o', prep]
        p_meas = np.einsum("ab,mbp->pma", C, p_true)                         # [prep, meas, o]
        out.append(np.real(p_meas).reshape(-1, 4))
    return gate[0], ref[0]


def maurya_frozen(p00, ref_p00, S0, M0):
    """Frozen copy of the Maurya et al. appendix form (equal-split linear SPAM correction) for the legacy design."""
    P = np.asarray(p00, float).reshape(36, 36).T
    I = np.asarray(ref_p00, float).reshape(36, 36).T
    E = np.linalg.pinv(M0) @ I @ np.linalg.pinv(S0)
    Eh = sqrtm(E)
    return np.linalg.pinv(M0 @ Eh) @ P @ np.linalg.pinv(Eh @ S0)


def test_rxy_and_presets():
    X180 = qd.rxy(180, 0)
    assert np.allclose(X180, -1j * np.array([[0, 1], [1, 0]]))
    # Y90 maps |0> to |+>, -X90 maps |0> to |+i>
    assert np.allclose(np.abs(qd.rxy(90, 90) @ [1, 0]) ** 2, [0.5, 0.5])
    psi = qd.rxy(-90, 0) @ np.array([1, 0])
    assert np.isclose(psi[1] / psi[0], 1j)
    # tetrahedral states are informationally complete; the flipped Pauli set inverts each basis projector
    assert np.linalg.matrix_rank(qd.Design.from_presets("tetra4", "pauli3").states()) == 16
    for a, b in zip(qd.PRESETS["pauli3"], qd.PRESETS["pauli3_flip"]):
        Pa = qd.rxy(*a).conj().T @ np.diag([1, 0]) @ qd.rxy(*a)
        Pb = qd.rxy(*b).conj().T @ np.diag([1, 0]) @ qd.rxy(*b)
        assert np.allclose(Pa + Pb, np.eye(2))


def test_sign_convention():
    """The conjugate frame: U_target(phi, +1)* == U_target(-phi, -1), and both give the same F for conjugate maps."""
    for phi in (-60.0, 10.0):
        assert np.allclose(qd.U_target(phi, 1).conj(), qd.U_target(-phi, -1))
    U = qd.U_target(-60.0)
    S = np.kron(U.conj(), U)
    F, phi, sign = qd.target_fidelity(S)
    assert (round(phi, 1), sign) == (-60.0, 1) and abs(F - 1) < 1e-12
    F2, phi2, sign2 = qd.target_fidelity(S.conj())
    assert (round(phi2, 1), sign2) == (60.0, -1) and abs(F2 - 1) < 1e-12


def test_record_round_trip():
    d = qd.Design.from_presets("tetra4", ("pauli3", "pauli3_flip"), flip=(0, 1))
    rec = d.record()
    assert json.loads(rec)["meas"]["qubit2"] == [list(map(float, r)) for r in qd.PRESETS["pauli3_flip"]] or \
        json.loads(rec)["meas"]["qubit2"] == [list(r) for r in qd.PRESETS["pauli3_flip"]]
    d2 = qd.Design.from_record(rec)
    assert d2.prep == d.prep and d2.meas == d.meas and d2.flip == {"qubit1": 0, "qubit2": 1}
    assert (d2.n_prep, d2.n_meas, d2.n_acq) == (16, 9, 2 * 144)
    with pytest.raises(ValueError):
        qd.Design.from_record(json.dumps({**json.loads(rec), "version": 2}))


def test_legacy_matches_maurya(true_gate):
    d = qd.Design.legacy("00")
    g, r = simulate(d, true_gate, confusion())
    run = qd.Run(d, g, r, shots=400)
    P, I, S0, M0 = qd.pool([run])
    S = qd.reconstruct(P, I, S0, M0, "usc")
    S_ref = maurya_frozen(g[:, 0], r[:, 0], d.states(), d.effects("00"))
    assert np.allclose(S, S_ref, atol=1e-10)


@pytest.mark.parametrize("outcomes", ["00", "all"])
def test_known_truth_readout(true_gate, outcomes):
    d = qd.Design.legacy(outcomes)
    g, r = simulate(d, true_gate, confusion())
    P, I, S0, M0 = qd.pool([qd.Run(d, g, r, shots=400)])
    S = qd.reconstruct(P, I, S0, M0, "usc")
    F_true = qd.target_fidelity(true_gate, phi=PHI, sign=1)[0]
    F, phi, sign = qd.target_fidelity(S)
    assert sign == 1 and abs(phi - PHI) < 0.15
    assert 0 < F - F_true < 0.003                                  # the equal-split offset with readout error
    assert abs(qd.invariant(S) - qd.invariant(true_gate)) < 1e-8   # eigenvalues are gauge-free
    assert qd.choi_negativity(S) < -0.05                           # not CP: the split acting on readout error
    assert qd.choi_negativity(true_gate) > -1e-12


def test_known_truth_ideal_readout(true_gate):
    d = qd.Design.from_presets("tetra4", "pauli3", outcomes="all")
    g, r = simulate(d, true_gate, np.eye(4))
    P, I, S0, M0 = qd.pool([qd.Run(d, g, r, shots=400)])
    for method in ("usc", "ebpt", "raw"):
        assert np.allclose(qd.reconstruct(P, I, S0, M0, method), true_gate, atol=1e-9), method


def test_flip_patterns_stack(true_gate):
    """Runs with the four readout-flip patterns pool by stacking effect rows; the invariant stays exact, and the result equals one
    run of the union design."""
    C = confusion()
    runs = []
    for f1 in (0, 1):
        for f2 in (0, 1):
            d = qd.Design.from_presets("tetra4", ("pauli3_flip" if f1 else "pauli3", "pauli3_flip" if f2 else "pauli3"),
                                       outcomes="all", flip=(f1, f2))
            g, r = simulate(d, true_gate, C)
            runs.append(qd.Run(d, g, r, shots=400))
    P, I, S0, M0 = qd.pool(runs)
    assert P.shape == (4 * 9 * 4, 16) and M0.shape == (144, 16)
    S = qd.reconstruct(P, I, S0, M0, "usc")
    assert abs(qd.invariant(S) - qd.invariant(true_gate)) < 1e-8
    # same runs repeated: identical pooled map
    P2, I2, _, M02 = qd.pool(runs + runs)
    assert np.allclose(qd.reconstruct(P2, I2, S0, M02, "usc"), S, atol=1e-10)


def test_wopt_reduces_negativity(true_gate):
    d = qd.Design.legacy("all")
    g, r = simulate(d, true_gate, confusion())
    P, I, S0, M0 = qd.pool([qd.Run(d, g, r, shots=400)])
    w = qd.optimal_split(P, I, S0, M0)
    assert 0 <= w < 0.5
    assert qd.choi_negativity(qd.reconstruct(P, I, S0, M0, "usc", w)) >= qd.choi_negativity(qd.reconstruct(P, I, S0, M0, "usc")) - 1e-9


def test_run_from_dataset_bits(true_gate):
    xr = pytest.importorskip("xarray")
    rng = np.random.default_rng(1)
    d = qd.Design.from_presets("tetra4", "pauli3", outcomes="all")
    g, r = simulate(d, true_gate, confusion())
    n = 3000
    acq = np.empty((d.n_acq, 4)); acq[0::2] = g; acq[1::2] = r
    o = np.array([rng.choice(4, size=n, p=np.clip(p, 0, None) / np.clip(p, 0, None).sum()) for p in acq]).T   # (rep, acq)
    ds = xr.Dataset({"y0": (("repetition", "acq_index_0"), (o // 2).astype(float)),
                     "y1": (("repetition", "acq_index_0"), (o % 2).astype(float))}, attrs={"tomo_design": d.record(), "tuid": "x"})
    run = qd.run_from_dataset(ds)
    assert run.design.meas == d.meas and run.shots == n
    assert np.abs(run.gate - g).max() < 0.05 and np.abs(run.ref - r).max() < 0.05
    res = qd.analyze([run] * 3, boot=0, eigen=False)
    assert res["F"] > 0.95
    # no attribute and the wrong number of acquisitions: not the legacy design
    del ds.attrs["tomo_design"]
    with pytest.raises(ValueError):
        qd.design_of(ds)


# ----------------------------------------------------------------------------- Eq. 15 fit, MLE, ZZ-aware forward, CLI
def test_eq15_fit_recovers_angles():
    U = qd.U15(88.5, 2.0, -1.5, -60.0)
    S = two_qubit_damping(0.008, 0.011) @ np.kron(U.conj(), U)
    F, ang = qd.eq15_fit(S)
    for k, v in zip(("theta_p", "theta_1", "theta_2", "phi_zz"), (88.5, 2.0, -1.5, -60.0)):
        assert abs(ang[k] - v) < 0.02, k
    assert F >= qd.target_fidelity(S)[0]
    assert abs(qd.eq15_fit(np.kron(U.conj(), U))[0] - 1) < 1e-9


def test_mle_forward_matches_legacy():
    from qqea.tomography import process as pr
    from qqea.tomography.qpt import mle
    d = qd.Design.legacy("00")
    for ro in (None, np.array([[0.98, 0.92], [0.97, 0.93]])):
        assert np.abs(mle.forward(d, ro) - pr.forward_matrix(ro)).max() < 1e-12


def test_zz_sign_edge_convention():
    from qqea.tomography.qpt import mle
    U = mle.rotation_unitary((0, 0), (0, 0), zz_edge_hz=1e6, t1q=80e-9, t_buffer=20e-9)
    assert np.isclose(np.degrees(np.angle(U[3, 3])), -360 * 1e6 * 100e-9)          # conditional phase -360 deg x zz x t


def _choi_vec(S):
    import qutip as qt
    return qt.to_choi(qt.Qobj(S, dims=[[[2, 2], [2, 2]], [[2, 2], [2, 2]]], superrep="super")).full().ravel()


def _mle_runs(design, BC, G, ro, n_runs=2, shots=4000):
    p = np.real(BC @ _choi_vec(G)); r = np.real(BC @ _choi_vec(np.eye(16)))
    g = np.full((design.n_settings, 4), np.nan); f = np.full((design.n_settings, 4), np.nan)
    g[:, 0], f[:, 0] = p, r
    return [qd.Run(design, g, f, shots=shots, readout=ro) for _ in range(n_runs)]


def test_mle_known_truth_readout(true_gate):
    from qqea.tomography.qpt import mle
    d = qd.Design.legacy("00")
    ro = np.array([[0.98, 0.92], [0.97, 0.93]])
    runs = _mle_runs(d, mle.forward(d, ro), true_gate, ro)
    F_true = qd.own_fidelity(true_gate)
    S = mle.reconstruct(runs, readout_aware=True)["corr"]
    assert abs(qd.own_fidelity(S) - F_true) < 1e-3
    assert qd.choi_negativity(S) > -1e-6                                    # CPTP by construction


def test_mle_zz_aware(true_gate):
    """Data with static ZZ (edge +0.8 MHz) during the rotations, buffers and a 30 ns pre pad: the ZZ-aware forward recovers the
    block, the ZZ-blind one does not."""
    from qqea.tomography.qpt import mle
    d = qd.Design.legacy("00")
    ro = np.array([[0.98, 0.92], [0.97, 0.93]])
    kw = dict(zz_edge_hz=0.8e6, pre=30e-9)
    runs = _mle_runs(d, mle.forward(d, ro, **kw), true_gate, ro)
    F_true = qd.own_fidelity(true_gate)
    F_zz = qd.own_fidelity(mle.reconstruct(runs, **kw)["corr"])
    F_blind = qd.own_fidelity(mle.reconstruct(runs)["corr"])
    assert abs(F_zz - F_true) < 2e-4
    assert abs(F_blind - F_true) > 10 * abs(F_zz - F_true)          # the ZZ-blind error can have either sign


def test_npz_and_cli(tmp_path, true_gate, capsys):
    from qqea.tomography.qpt import fidelity
    d = qd.Design.legacy("00")
    ro = np.array([[0.98, 0.92], [0.97, 0.93]])
    g, r = simulate(d, true_gate, confusion((0.98, 0.97), (0.92, 0.93)))
    files = []
    for k in range(3):
        f = tmp_path / f"run_{k}.npz"
        np.savez(f, p00=g[:, 0], ref_p00=r[:, 0], shots=2000, readout=ro)
        files.append(str(f))
    run = qd.run_from_npz(files[0])
    assert run.shots == 2000 and np.allclose(run.readout, ro) and run.design.outcomes == "00"
    assert fidelity.main(files + ["--metric", "eq15"]) == 0
    out = capsys.readouterr().out
    assert "QPTFID method usc   metric eq15" in out and "theta_p" in out



# ----------------------------------------------------------------------------- general target, ZZ-dressed target
def _run_from_superops(design, X_gate, X_ref, shots=400):
    """Noiseless Run for ideal readout: gate run M0 X_gate S0, reference M0 X_ref S0 (superoperators between the pulse layers)."""
    S0, M0 = design.states(), design.effects("all")
    nm, npr = design.n_meas, design.n_prep

    def to_run(X):
        p = np.real(M0 @ X @ S0).reshape(nm, 4, npr)                 # [meas, o, prep]
        return p.transpose(2, 0, 1).reshape(npr * nm, 4)
    return qd.Run(design, to_run(X_gate), to_run(X_ref), shots=shots)


def _sup(U):
    U = np.asarray(U, complex)
    return np.kron(U.conj(), U)


def test_general_target_known_truth():
    U = np.kron(qd.rxy(90, 0), qd.rxy(90, 90))
    G = two_qubit_damping(0.004, 0.006) @ _sup(U)
    d = qd.Design.from_presets("tetra4", "pauli3", outcomes="all")
    g, r = simulate(d, G, confusion())
    P, I, S0, M0 = qd.pool([qd.Run(d, g, r, shots=400)])
    S = qd.reconstruct(P, I, S0, M0, "usc")
    m = qd.evaluate(S, U_target=U)
    assert -1e-9 <= m["target"] - qd.F_avg(qd.F_pro(G, U)) < 0.003
    assert abs(m["eigen"] - qd.eigenvalue_fidelity_to(G, U)) < 1e-6          # gauge-free
    assert "eq15" not in m and "phi_zz" not in m


def test_equal_split_returns_zz_dressed_gate():
    """Static ZZ during a gap g before and after the gate, one gap g in the reference: the w = 0.5 map is U_zz(g/2) G U_zz(g/2)."""
    zz, g = 0.8e6, 120e-9
    U = np.kron(qd.rxy(90, 0), qd.rxy(90, 90))
    Zg = _sup(qd.zz_unitary(zz, g))
    d = qd.Design.from_presets("tetra4", "pauli3", outcomes="all")
    run = _run_from_superops(d, Zg @ _sup(U) @ Zg, Zg)                      # prep | gap | U | gap | meas ; reference prep | gap | meas
    P, I, S0, M0 = qd.pool([run])
    S = qd.reconstruct(P, I, S0, M0, "usc")
    assert np.allclose(S, _sup(qd.dressed(U, zz, g / 2)), atol=1e-9)
    m = qd.evaluate(S, U_target=U, dress=(zz, g / 2))
    assert abs(m["dressed"] - 1) < 1e-9 and m["target"] < 0.99
    with pytest.raises(ValueError):
        qd.evaluate(S, dress=(zz, g / 2))                                    # dressing needs a general target


def test_cli_general_target(tmp_path, capsys):
    from qqea.tomography.qpt import fidelity
    zz, g = 0.8e6, 120e-9
    U = np.kron(qd.rxy(90, 0), qd.rxy(90, 90))
    Zg = _sup(qd.zz_unitary(zz, g))
    d = qd.Design.legacy("00")
    run = _run_from_superops(d, Zg @ _sup(U) @ Zg, Zg)
    files = []
    for k in range(3):
        f = tmp_path / f"run_{k}.npz"
        np.savez(f, p00=run.gate[:, 0], ref_p00=run.ref[:, 0], shots=2000)
        files.append(str(f))
    assert fidelity.main(files + ["--target-rxy", "90,0,90,90", "--dress-zz-mhz", "0.8", "--dress-ns", "60", "--all"]) == 0
    out = capsys.readouterr().out
    assert "metric dressed   | F_avg 1.0000" in out and "metric eq15" not in out
