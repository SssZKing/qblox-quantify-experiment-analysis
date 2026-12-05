"""readout_excitation_select: the frequency closest to the current readout frequency that a readout tone does not
excite, with one grid step of quiet neighbour on the side away from the excitation window."""
import numpy as np

from qqea.fitting.fits import readout_excitation_select

F0 = 7.0e9
STEP = 25e3
OFFS = STEP * np.arange(-12, 13)
F = F0 + OFFS


def plateau(lo, hi, level=0.06, base=0.001):
    """Excitation ``level`` for offsets in [lo, hi] (Hz), ``base`` elsewhere."""
    return np.where((OFFS >= lo - 1) & (OFFS <= hi + 1), level, base)


def test_no_window_keeps_the_current_frequency():
    assert readout_excitation_select(F, plateau(1e9, 2e9), F0) == F0


def test_window_starting_at_the_current_frequency_moves_just_below_it():
    assert readout_excitation_select(F, plateau(0, 225e3), F0) == F0 - STEP


def test_window_ending_at_the_current_frequency_moves_just_above_it():
    assert readout_excitation_select(F, plateau(-200e3, 0), F0) == F0 + STEP


def test_window_around_the_current_frequency_takes_the_nearest_clean_side():
    chosen = readout_excitation_select(F, plateau(-100e3, 150e3), F0)
    assert chosen == F0 - 125e3


def test_a_quiet_neighbour_of_the_current_frequency_inside_the_window_is_not_enough():
    exc = plateau(-50e3, 250e3)
    assert readout_excitation_select(F, exc, F0) == F0 - 75e3


def test_an_isolated_quiet_point_inside_a_noisy_plateau_is_not_chosen():
    exc = plateau(-100e3, 225e3)
    exc[OFFS == 125e3] = 0.001          # one noise dip inside the plateau, its outer neighbour still excites
    exc[OFFS == 150e3] = 0.06
    assert readout_excitation_select(F, exc, F0) == F0 - 125e3


def test_noisy_baseline_below_threshold_is_safe():
    rng = np.random.default_rng(1)
    exc = plateau(0, 200e3) + rng.normal(0, 0.0015, OFFS.size)
    exc = np.where(np.abs(OFFS) > 1e9, exc, np.minimum(exc, np.where(OFFS < 0, 0.004, 1)))
    assert readout_excitation_select(F, exc, F0) == F0 - STEP


def test_nothing_within_max_shift_returns_none():
    assert readout_excitation_select(F, plateau(-250e3, 250e3), F0, max_shift=200e3) is None


def test_current_frequency_off_the_grid_returns_none():
    assert readout_excitation_select(F, plateau(0, 200e3), F0 + 1e6) is None      # outside the swept range


def test_unusable_input_returns_none():
    assert readout_excitation_select(F, np.full(F.size, np.nan), F0) is None
    assert readout_excitation_select(F[:2], [0.0, 0.0], F0) is None
