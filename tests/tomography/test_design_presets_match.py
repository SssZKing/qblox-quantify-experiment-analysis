"""The rotation presets of the schedule builder (qqea.schedules.tomo_design) and of the QPT analysis
(qqea.tomography.qpt.design) are the same: a dataset's ``tomo_design`` record written by one is read by the other."""
import numpy as np
import pytest


def test_builder_and_analysis_presets_agree():
    pytest.importorskip("quantify_scheduler")
    from qqea.schedules.tomo_design import PRESETS as BUILD, TomoDesign
    from qqea.tomography.qpt.design import PRESETS as ANALYSIS, Design

    assert set(BUILD) == set(ANALYSIS)
    for name in BUILD:
        np.testing.assert_allclose(np.asarray(BUILD[name], float), np.asarray(ANALYSIS[name], float), atol=1e-12, err_msg=name)
    # the record round trip: builder -> JSON -> analysis
    rec = TomoDesign.from_presets("tetra4", "pauli3", flip=(1, 0)).record(["qubit1", "qubit2"])
    d = Design.from_record(rec)
    assert d.n_settings == 144 and d.flip == {"qubit1": 1, "qubit2": 0}
    np.testing.assert_allclose(np.asarray(d.meas[0], float), np.asarray(BUILD["pauli3_flip"], float))
