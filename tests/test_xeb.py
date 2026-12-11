"""XEB analysis: synthetic recovery of the gate and the decay, speckle purity, circuit rules, pyGSTi layer bracketing."""

from __future__ import annotations

import numpy as np
import pytest

from qqea.fitting import xeb


def _synth(truth, p, depths, n, seed, shots=1000, rng_seed=0):
    circs = xeb.make_circuits(depths, n, seed=seed)
    P_id = xeb.ideal_all(circs, xeb.u2q(*truth))
    m = np.array([c["m"] for c in circs])
    P = p ** m[:, None] * P_id + (1 - p ** m[:, None]) / 4.0
    rng = np.random.default_rng(rng_seed)
    return circs, np.array([rng.multinomial(shots, pr / pr.sum()) / shots for pr in P])


@pytest.mark.parametrize("truth, x0", [((88.0, 5.0, -3.0, -85.0), (90.0, 0.0, 0.0, -80.0)),
                                       ((45.0, 4.0, -6.0, -20.0), (45.0, 0.0, 0.0, -20.0)),
                                       ((0.0, 3.0, -2.0, -60.0), (0.0, 0.0, 0.0, -60.0))])
def test_unitary_fit_recovers_gate(truth, x0):
    circs, P = _synth(truth, 0.98, [1, 2, 4, 8, 16, 24], 30, seed=11)
    x, _ = xeb.fit_unitary(circs, P, x0=x0)
    assert np.allclose(x, truth, atol=1.5), x


def test_decay_purity_and_errors():
    p = 0.975
    circs, P = _synth((90.0, 0.0, 0.0, -50.0), p, [1, 2, 4, 8, 16, 24, 32], 40, seed=5, shots=4000)
    out = xeb.analyse(circs, P, 4000, model=(90.0, 0.0, 0.0, -50.0), fit_model=False, verbose=False)
    assert abs(out["nominal"]["p"] - p) < 0.004
    assert abs(out["purity"]["p_incoh"] - p) < 0.01          # global depolarising noise is fully incoherent
    assert out["nominal"]["pauli_err"] == pytest.approx((1 - out["nominal"]["p"]) * 15 / 16)


def test_coarse_phi_finds_the_conditional_phase():
    circs, P = _synth((0.0, 0.0, 0.0, -60.0), 0.99, [1, 2, 4, 8, 16], 30, seed=2)
    assert abs(xeb.coarse_phi(circs, P, theta=0.0, step=10.0) + 60.0) <= 10.0


def test_counts_from_shots():
    ya = np.array([[0, 1], [1, 1], [0, 0], [1, 0]])
    yb = np.array([[0, 1], [0, 1], [1, 0], [1, 0]])
    P, n = xeb.counts_from_shots(ya, yb)
    assert n == 4
    assert P.shape == (2, 4)                                  # circuits x outcomes 00, 01, 10, 11
    assert np.allclose(P[0], 0.25) and np.allclose(P[1], [0.5, 0.0, 0.0, 0.5])


def test_circuits_never_repeat_or_invert_a_pulse():
    for c in xeb.make_circuits([8], 20, seed=1):
        assert len(c["layers"]) == 9
        for q in range(2):
            seq = [lay[q] for lay in c["layers"]]
            for a, b in zip(seq, seq[1:]):
                assert b != a and b != xeb.INVERSE[a]


@pytest.mark.parametrize("m", [1, 4, 48])
def test_circuit_string_keeps_layers_simultaneous(m):
    from qqea.schedules.xeb import circuit_string
    c = xeb.make_circuits([m], 1, seed=3)[0]
    s = circuit_string(c)
    assert s.count("[") == m + 1 and s.count("Giswap") == m
    pygsti = pytest.importorskip("pygsti")
    assert pygsti.circuits.Circuit(s).depth == 2 * m + 1     # m + 1 two-qubit-wide 1Q layers + m gate layers
