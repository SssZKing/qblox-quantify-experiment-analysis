"""The pump latency is ONE constant, settings.iSWAP_DELAY, for every pump path (marker-gated or DG645-gated)."""
import pytest

from qqea.schedules import settings


@pytest.fixture(autouse=True)
def _restore():
    saved = (settings.iSWAP_DELAY, settings.ISWAP_DG645)
    yield
    settings.iSWAP_DELAY, settings.ISWAP_DG645 = saved


def test_marker_gated_path_uses_iswap_delay():
    settings.ISWAP_DG645 = None
    settings.iSWAP_DELAY = 84e-9
    assert settings.pump_latency() == 84e-9


def test_dg645_path_uses_the_same_constant():
    settings.iSWAP_DELAY = 128e-9
    settings.ISWAP_DG645 = {"width": 244e-9, "gap": 16e-9}
    assert settings.pump_latency() == 128e-9


def test_old_latency_key_accepted_only_when_equal():
    settings.iSWAP_DELAY = 128e-9
    settings.ISWAP_DG645 = {"latency": 128e-9, "width": 244e-9, "gap": 16e-9}
    assert settings.pump_latency() == 128e-9
    settings.ISWAP_DG645 = {"latency": 120e-9, "width": 244e-9, "gap": 16e-9}
    with pytest.raises(ValueError, match="iSWAP_DELAY"):
        settings.pump_latency()
