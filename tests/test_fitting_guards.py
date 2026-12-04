"""Fit guards and additions: all-0/1 data, static ZZ, single-quadrature DRAG, RB bootstrap error."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
import xarray as xr

from qqea.fitting import fits
from qqea.fitting.rb import rb_simple_fit
from qqea.fitting.single_qubit import DRAG_fit, all_zero_or_one, ramsey_chevron_fit, t1_and_t2_fit, zz_static_fit

RNG_SEED = 5


def _flat_dataset(x0, x1, y0, y1, **attrs):
    return xr.Dataset(
        {"y0": ("dim_0", np.asarray(y0, float)), "y1": ("dim_0", np.asarray(y1, float))},
        coords={"x0": ("dim_0", np.asarray(x0, float)), "x1": ("dim_0", np.asarray(x1, float))},
        attrs=attrs,
    )


def test_all_zero_or_one():
    assert all_zero_or_one([0, 0, 1, 1.0])
    assert all_zero_or_one([np.nan, 0.0])
    assert all_zero_or_one([])
    assert not all_zero_or_one([0, 0.5, 1])


def test_new_names_in_the_old_helpers_namespace():
    for name in ("all_zero_or_one", "zz_static_fit"):
        assert callable(getattr(fits, name))


def test_t1_and_t2_fit_skips_dead_repeats():
    """A repeat whose thresholded data are all 0 gives NaN instead of a 'perfect' flat-line fit."""
    rng = np.random.default_rng(RNG_SEED)
    tau = np.linspace(0, 150e-6, 40)
    x0, x1, y0 = [], [], []
    for rep in range(2):
        for case, decay in ((1, 30e-6), (2, 20e-6), (3, 15e-6)):
            x0 += list(tau)
            x1 += [case] * tau.size
            if rep == 1:
                y0 += [0.0] * tau.size                                   # dead readout in the second repeat
            elif case == 3:
                y0 += list(0.4 * np.exp(-tau / decay) * np.cos(2 * np.pi * 100e3 * tau) + 0.5
                           + rng.normal(0, 0.004, tau.size))
            else:
                y0 += list(0.8 * np.exp(-tau / decay) + 0.1 + rng.normal(0, 0.005, tau.size))
    q0, _ = t1_and_t2_fit(_flat_dataset(x0, x1, y0, np.full(len(y0), np.nan)))
    t1, t2, t2r, fr = q0
    assert t1[0] == pytest.approx(30, rel=0.05) and np.isnan(t1[1])
    assert t2[0] == pytest.approx(20, rel=0.05) and np.isnan(t2[1])
    assert np.isfinite(t2r[0]) and np.isnan(t2r[1]) and np.isnan(fr[1])


def test_ramsey_chevron_fit_refuses_all_zero_data(monkeypatch):
    tau = np.linspace(0, 10e-6, 20)
    det = np.linspace(-1e6, 1e6, 5)
    x0, x1 = np.meshgrid(tau, det)
    ds = _flat_dataset(x0.ravel(), x1.ravel(), np.zeros(x0.size), np.zeros(x0.size), xlen=tau.size, ylen=det.size)
    from qqea.fitting import single_qubit
    monkeypatch.setattr(single_qubit, "load_dataset", lambda tuid: ds)
    monkeypatch.setattr(single_qubit, "load_snapshot", lambda tuid: {
        "instruments": {"q": {"submodules": {"clock_freqs": {"parameters": {"f01": {"value": 5e9}}}}}}})
    assert ramsey_chevron_fit("20000101-000000-000-000000", "q", real_imag=False) is None


def _cond_ramsey(f0, f1, rng):
    tau = np.linspace(0, 10e-6, 120)
    x0, x1, y0 = [], [], []
    for c, f in ((0, f0), (1, f1)):
        x0 += list(tau)
        x1 += [c] * tau.size
        y0 += list(0.4 * np.exp(-tau / 20e-6) * np.cos(2 * np.pi * f * tau) + 0.5 + rng.normal(0, 0.003, tau.size))
    return _flat_dataset(x0, x1, y0, np.zeros(len(y0)))


def test_zz_static_fit_recovers_zeta_and_rejects_a_fold():
    rng = np.random.default_rng(RNG_SEED)
    det, zeta = 500e3, 120e3
    assert zz_static_fit(_cond_ramsey(det, det + zeta, rng), det, real_imag=False) == pytest.approx(zeta, rel=0.02)
    assert zz_static_fit(_cond_ramsey(det, det - zeta, rng), -det, real_imag=False) == pytest.approx(zeta, rel=0.02)
    # |zeta| beyond the detuning: the fringe folds through zero, so the result is refused
    assert zz_static_fit(_cond_ramsey(100e3, 700e3, rng), 100e3, real_imag=False) is None


def _drag_dataset(diff, rng):
    g1 = rng.normal(0, 1, diff.size) + 1j * rng.normal(0, 1, diff.size)
    inter = np.empty(2 * diff.size, complex)
    inter[0::2], inter[1::2] = g1 + diff, g1
    return xr.Dataset({"y0": ("acq", inter)})


def test_drag_fit_uses_one_quadrature_when_the_other_is_noise():
    rng = np.random.default_rng(RNG_SEED)
    motzoi = np.linspace(-1, 1, 21)
    diff = (motzoi - 0.23) * 1.0 + 1j * rng.normal(0, 0.3, motzoi.size)      # imag quadrature: flat noise
    assert DRAG_fit(_drag_dataset(diff, rng), list(motzoi), plot=False) == pytest.approx(0.23, abs=0.02)
    noise = rng.normal(0, 0.3, motzoi.size) + 1j * rng.normal(0, 0.3, motzoi.size)
    assert DRAG_fit(_drag_dataset(noise, rng), list(motzoi), plot=False) is None


def _rb_dataset(alpha, n_seeds, rng):
    m = np.array([1, 5, 10, 20, 40, 80])
    x0, x1, amp, ph = [], [], [], []
    g, e = 1.0 + 0j, -1.0 + 0j
    for s in range(n_seeds):
        pg = 0.5 * alpha ** m + 0.5 + rng.normal(0, 0.01, m.size)
        z = list(pg * g + (1 - pg) * e) + [g, e]
        x0 += list(m) + [m[-1] + 1, m[-1] + 2]
        x1 += [s] * (m.size + 2)
        amp += list(np.abs(z)); ph += list(np.degrees(np.angle(z)))
    return xr.Dataset({"y0": ("dim_0", np.array(amp)), "y1": ("dim_0", np.array(ph))},
                      coords={"x0": ("dim_0", np.array(x0, float)), "x1": ("dim_0", np.array(x1, float))},
                      attrs={"tuid": "20000101-000000-000-000000"})


def test_rb_simple_fit_bootstrap_error():
    rng = np.random.default_rng(RNG_SEED)
    ds = _rb_dataset(0.99, 12, rng)
    fid = rb_simple_fit(ds, plot=False)
    fid2, err = rb_simple_fit(ds, plot=False, return_err=True, n_boot=200)
    assert fid2 == fid and len(err) == 1
    assert 0 < err[0] < 0.01
