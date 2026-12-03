"""qqea.tomography.qpt.driver on synthetic runs: a known gate (U(pi/2, 0, 0, phi_ZZ = -45 deg), paper Eq. 15) and an identity reference, exact
probabilities through the forward model with each run's own readout, two runs with different readout pooled."""
import numpy as np
import pytest
import qutip as qt

from qqea.tomography.process import forward_matrix
from qqea.tomography.qpt import driver as qd
from qqea.tomography.qpt.analysis import U_iswap_zz

READOUTS = [np.array([[0.985, 0.93], [0.975, 0.94]]), np.array([[0.98, 0.95], [0.97, 0.92]])]


def _p00(U, readout):
    choi = qt.to_choi(qt.to_super(qt.Qobj(U, dims=[[2, 2], [2, 2]]))).full()
    return np.clip(np.real(forward_matrix(readout) @ choi.ravel()), 0, 1)


@pytest.fixture(scope="module")
def runs_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("qpt")
    for i, ro in enumerate(READOUTS):
        np.savez(d / ("qpt_test_run%d.npz" % (i + 1)), p00=_p00(U_iswap_zz(-45.0), ro), ref_p00=_p00(np.eye(4), ro), readout=ro,
                 shots=3000, tuid="20000101-0000%02d-000-test%02d" % (i, i), null="none")
    return d


def test_load_runs(runs_dir):
    runs = qd.load_runs(str(runs_dir), "qpt_test_*.npz", verbose=False)
    assert len(runs) == 2 and runs[0]["file"] == "qpt_test_run1.npz"
    with pytest.raises(FileNotFoundError):
        qd.load_runs(str(runs_dir), "nothing_*.npz", verbose=False)


def test_pooled_readout_aware_reconstruction(runs_dir):
    out = qd.analyze(qd.load_runs(str(runs_dir), "qpt_test_*.npz", verbose=False), per_run=False, verbose=False)
    p = out["pooled"]
    assert p["F_pro"] > 0.995 and p["F_ref"] > 0.995 and p["F_zz"] > 0.995     # exact data: the gate and the reference come back
    assert abs(p["angles"]["phi_zz"] + 45.0) < 0.5 and abs(p["angles"]["theta_p"] - 90.0) < 0.5
    assert p["F_iswap"] < p["F_zz"]                                            # the plain iSWAP misses the -45 deg phi_ZZ
    assert out["meta"]["shots"] == 3000 and len(out["meta"]["files"]) == 2
