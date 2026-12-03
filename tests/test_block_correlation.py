"""qqea.fitting.block_correlation on synthetic records with known coherences, retentions and per-batch SPAM.

Run in the qblox_dev env (never qblox_env):  python -m pytest tests
"""

import json

import numpy as np
import pytest

from qqea.fitting.block_correlation import (
    PHASES,
    SETTINGS,
    analyze,
    conditional_coherence,
    eigenvalue_magnitudes,
    invariant_fidelity,
    load_records,
    markov_model,
    quantities,
)


def _record(c1, c2, cp, cm, r1, r2, phi=(0.3, -0.7, 1.1, 0.2), contrast=(1.0, 1.0)):
    """Exact moments for coherences c1, c2, C+, C-, excited-state retentions r1, r2, arbitrary Ramsey phases and a
    readout contrast per qubit (SPAM: scales every moment of that qubit)."""
    k1, k2 = contrast
    rec = {}
    for i, (kind, a, b) in enumerate(SETTINGS):
        if kind == "both":
            e12 = (cp * np.cos(PHASES[a] + PHASES[b] - phi[2]) + cm * np.cos(PHASES[a] - PHASES[b] - phi[3])) / 2
            rec[str(i)] = [0.0, 0.0, k1 * k2 * e12]
        elif kind == "q1":
            s1 = c1 * np.cos(PHASES[a] - phi[0])
            rec[str(i)] = [k1 * s1, k2 * 1.0, k1 * k2 * s1]
        elif kind == "q2":
            s2 = c2 * np.cos(PHASES[b] - phi[1])
            rec[str(i)] = [k1 * 1.0, k2 * s2, k1 * k2 * s2]
        else:
            s1, s2 = 1 - 2 * r1 * a, 1 - 2 * r2 * b
            rec[str(i)] = [k1 * s1, k2 * s2, k1 * k2 * s1 * s2]
    return rec


def test_quantities_exact():
    q = quantities(_record(0.9, 0.8, 0.7, 0.6, 0.95, 0.9))
    assert np.allclose(q, [0.9, 0.8, 0.7, 0.6, 0.95, 0.9, 0.95 * 0.9])
    assert np.allclose(conditional_coherence(_record(0.9, 0.8, 0.7, 0.6, 0.95, 0.9)), [0.9, 0.8])


def test_invariant_fidelity():
    assert invariant_fidelity(np.ones(7)) == pytest.approx(1.0)
    r = np.array([0.99, 0.98, 0.97, 0.99, 0.995, 0.99, 0.985])
    u = np.mean(eigenvalue_magnitudes(r) ** 2)
    assert invariant_fidelity(r) == pytest.approx(1 - 0.75 * (1 - np.sqrt(u)))
    assert len(eigenvalue_magnitudes(r)) == 15


def test_missing_setting():
    rec = _record(1, 1, 1, 1, 1, 1)
    rec.pop("5")
    with pytest.raises(ValueError, match="lacks"):
        quantities(rec)


def test_analyze_removes_spam_and_recovers_decay(tmp_path):
    tau0, taus = 100e-9, [100e-9, 300e-9, 600e-9]
    T1, T2E = (50e-6, 40e-6), (30e-6, 20e-6)
    truth = {round(tau * 1e9): m for tau, (m, _) in zip(taus, markov_model(taus, tau0, T1, T2E))}
    base = np.array([0.95, 0.93, 0.9, 0.88, 0.97, 0.96])         # quantities at tau0 (state preparation, residual dephasing)
    recs = []
    for batch, contrast in enumerate([(0.9, 0.85), (0.8, 0.9), (0.95, 0.7)]):   # SPAM differs per schedule
        for tau in taus:
            m = truth[round(tau * 1e9)]
            c1, c2, cp, cm = base[:4] * m[:4]
            r1, r2 = base[4] * m[4], base[5] * m[5]
            recs.append(dict(tag="x", batch=batch, tau=tau, res=_record(c1, c2, cp, cm, r1, r2, contrast=contrast)))
    p = tmp_path / "b.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in recs + [dict(tag="other", batch=9, tau=tau0, res={})]))
    rows = analyze(load_records(str(p), "x"), tau0=tau0)
    assert [round(r["T"] * 1e9) for r in rows] == [0, 200, 500] and rows[0]["rounds"] == 3
    for r in rows:
        assert np.allclose(r["ratio"], truth[round(r["tau"] * 1e9)], atol=1e-12)
        assert np.allclose(r["sem"], 0, atol=1e-12)
        assert r["infidelity"] == pytest.approx(1 - invariant_fidelity(truth[round(r["tau"] * 1e9)]))
    assert rows[0]["infidelity"] == pytest.approx(0, abs=1e-12)
    with pytest.raises(ValueError, match="no tau0"):
        analyze(load_records(str(p), "x"), tau0=50e-9)


def test_markov_model_with_noise_phases():
    rng = np.random.default_rng(1)
    sig = lambda tau: 1e5 * tau                                    # phase spread growing with the block
    phases = lambda tau: (sig(tau) * rng.standard_normal(20000), sig(tau) * rng.standard_normal(20000))
    (m, n), = markov_model([500e-9], 100e-9, (1e9, 1e9), (1e9, 1e9), phases)
    expect = np.exp(-(sig(500e-9) ** 2 - sig(100e-9) ** 2) / 2)  # Gaussian phase noise, independent qubits
    assert n[0] == pytest.approx(expect, rel=0.02) and n[2] == pytest.approx(expect ** 2, rel=0.03)
    assert np.allclose(m[4:], 1.0, atol=1e-6)
