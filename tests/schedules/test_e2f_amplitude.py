"""The e-f pulse amplitude is a device calibration: no package default, an explicit value or the module setting is used."""
import pytest

from qqea.schedules import single_qubit as sq


def test_e2f_amplitude_has_no_package_default(monkeypatch):
    monkeypatch.setattr(sq, "E2F_G_AMP", None)
    with pytest.raises(ValueError, match="e-f pulse amplitude not set"):
        sq._e2f_pulse(None, None)


def test_e2f_amplitude_from_argument_or_module_setting(monkeypatch):
    monkeypatch.setattr(sq, "E2F_G_AMP", None)
    assert sq._e2f_pulse(0.25, None) == (0.25, sq.E2F_DURATION)
    monkeypatch.setattr(sq, "E2F_G_AMP", 0.3)
    assert sq._e2f_pulse(None, 200e-9) == (0.3, 200e-9)


def test_e2f_amplitude_only_needed_when_the_e_f_pulse_is_played(monkeypatch):
    monkeypatch.setattr(sq, "E2F_G_AMP", None)
    assert sq._e2f_pulse(None, None, needed=False) == (None, sq.E2F_DURATION)
