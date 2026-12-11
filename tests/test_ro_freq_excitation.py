"""Readout frequency from fidelity and readout-induced excitation together: column split and the selection rule (best
fidelity outside an excitation window, with a guard band)."""
import numpy as np
import xarray as xr

from qqea.fitting.readout import (
    _split_gxe_shots,
    ro_freq_excitation_select,
)

F0 = 7.0e9


def test_split_orders_the_three_readouts():
    ds = xr.Dataset({0: (("repetition", "acq_index_0"), np.arange(12.0).reshape(2, 6))})
    g1, g2, e = _split_gxe_shots(ds)
    assert g1.tolist() == [[0, 3], [6, 9]] and g2.tolist() == [[1, 4], [7, 10]] and e.tolist() == [[2, 5], [8, 11]]


def test_fidelity_alone_lands_in_the_window_the_limit_does_not():
    f = F0 + 25e3 * np.arange(-6, 7)
    fid = 0.97 - 0.02 * ((f - F0) / 150e3) ** 2                             # best fidelity at the centre
    exc = np.where(np.abs(f - F0) <= 50e3, 0.05, 0.008)                       # ... which the readout excites
    assert ro_freq_excitation_select(f, fid, exc, max_excitation=None, smooth=1) == F0
    chosen = ro_freq_excitation_select(f, fid, exc, smooth=1)
    assert abs(chosen - F0) == 100e3                                        # nearest point with a quiet guard neighbour


def test_guard_rejects_a_single_quiet_point():
    f = F0 + 25e3 * np.arange(7)
    fid = np.array([0.90, 0.91, 0.92, 0.99, 0.92, 0.91, 0.90])
    exc = np.array([0.0, 0.0, 0.05, 0.0, 0.05, 0.0, 0.0])
    assert ro_freq_excitation_select(f, fid, exc, guard=0, smooth=1) == f[3]
    assert ro_freq_excitation_select(f, fid, exc, guard=1, smooth=1) in (f[0], f[6])


def test_none_when_everything_excites():
    f = F0 + 25e3 * np.arange(5)
    assert ro_freq_excitation_select(f, np.full(5, 0.95), np.full(5, 0.05)) is None
    assert ro_freq_excitation_select(f, np.full(5, 0.95), np.full(5, 0.05), max_excitation=None) is not None


def test_unusable_input_gives_none():
    assert ro_freq_excitation_select([], [], []) is None
    assert ro_freq_excitation_select([1.0, 2.0], [0.9], [0.0, 0.0]) is None
