"""qqea.tomography.gst.analysis on synthetic data only: a design built here (L <= 1 circuits), a run log and a quantify snapshot in
a temp folder. Reference cases on measured data are device tests and live with the device."""
import json
import os

import pytest

pygsti = pytest.importorskip("pygsti")
from qqea.tomography.gst import analysis as ga, model  # noqa: E402


@pytest.fixture(autouse=True)
def _clean_config():
    saved = dict(ga._CFG)
    yield
    ga._CFG.clear(); ga._CFG.update(saved)


def _write_design(folder, name, germs, idle="split"):
    m = model.build_model(90, -60, idle=idle)
    prep, meas = model.fiducials()
    G = [pygsti.circuits.Circuit(pygsti.circuits.Circuit(s).layertup, line_labels=(0, 1)) for s in germs]
    circs = list(dict.fromkeys(pygsti.circuits.Circuit(c.layertup, line_labels=(0, 1))
                               for c in pygsti.circuits.create_lsgst_circuits(m, prep, meas, G, [1])))
    (folder / (name + ".txt")).write_text("\n".join(c.str for c in circs))
    (folder / (name + ".json")).write_text(json.dumps({"name": name, "theta_p": 90.0, "phi_zz": -60.0, "idle": idle, "germs": germs,
                                                       "circuit_file": name + ".txt"}))
    return name + ".json"


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    d = tmp_path_factory.mktemp("gst")
    full = _write_design(d, "synth_full", model.germs_for_theta_p(90))
    poor = _write_design(d, "synth_poor", model.germs_for_theta_p(90)[:7])
    return d, full, poor


def test_unconfigured_settings_raise():
    ga._CFG.update(gst_dir=None, datadir=None, design=None)
    with pytest.raises(ValueError, match="design not set"):
        ga.setup(-45)


def test_configure_from_device(tmp_path):
    (tmp_path / "device.yaml").write_text("paths: {gst_dir: g, data_dir: d, gst_run_log: g/runs.jsonl, zz_model_table: m/zz.json}\n"
                                          "gst: {design: x.json}\n")
    c = ga.configure_from_device(str(tmp_path / "device.yaml"))
    assert c["gst_dir"] == os.path.join(str(tmp_path), "g") and c["design"] == "x.json"
    assert c["run_log"] == os.path.join(str(tmp_path), "g/runs.jsonl") and c["model_table"].endswith("zz.json")


def test_circuit_helpers():
    assert ga.pad_string("Gxpi2:0Giswap:0:1Giswap:0:1Gypi2:1") == "Gxpi2:0Gi:0Giswap:0:1Giswap:0:1Gi:0Gypi2:1"
    c = pygsti.circuits.Circuit("Gxpi2:0Giswap:0:1Giswap:0:1Gypi2:1Giswap:0:1@(0,1)")
    assert ga._iswap_runs(c) == [2, 1]
    assert ga.context_relabel(c).str.count("Gisw2") == 1
    lone = pygsti.circuits.Circuit("Giswap:0:1@(0,1)")
    assert ga._effective_germ(lone, True).str.startswith("Gisw2")        # a lone iSWAP germ repeats as the later pulse
    assert ga._effective_germ(pygsti.circuits.Circuit("Gxpi2:0Giswap:0:1@(0,1)"), True).str.count("Gisw2") == 0


def test_check_design_complete_and_incomplete(synth):
    d, full, poor = synth
    ga.configure(gst_dir=str(d), datadir=str(d))
    c = ga.check_design(None, -45.0, full, context=False)
    s = c["standard"]
    assert c["ok"] and s["germ_ok"] and s["n_unamplified"] == 0 and s["fiducial_prep_ok"] and s["fiducial_meas_ok"]
    assert s["rank_deficiency"] == 0 and s["germ_score"] < s["threshold"]
    z = ga.check_design(None, 0.0, full, context=False)["standard"]          # phi_zz 0: some directions are no longer amplified
    assert not z["germ_ok"] and z["n_unamplified"] > 0
    p = ga.check_design(None, -45.0, poor, context=False)                    # single-gate germs cannot be complete
    assert not p["ok"] and p["standard"]["n_unamplified"] > 100
    with pytest.raises(ga.DesignIncomplete):
        ga.require_complete_design(-45.0, poor, context=False, verbose=False)


def test_sim_fit_recovers_target(synth):
    d, full, _ = synth
    ga.configure(gst_dir=str(d), datadir=str(d))
    r = ga.analyze(["SIM1"], -45.0, design=full, ctx=False, out_dir=False, verbose=False)[0]
    b = r["base"]
    assert abs(b["iswap"]["angles"]["phi_zz"] + 45) < 1.0 and abs(b["iswap"]["angles"]["theta_p"] - 90) < 0.5
    assert 0.98 < b["iswap"]["F_avg"] < 0.995                               # SIM data: target depolarized by 2 %
    assert r["meta"]["phi_zz_source"] == "given" and r["meta"]["design_check"]["ok"]


def _fake_run(tmp_path, tuid, zz_snapshot=None, zz_log=None):
    gst_dir, datadir = tmp_path / "gst", tmp_path / "data"
    gst_dir.mkdir(exist_ok=True)
    folder = datadir / tuid[:8] / (tuid + "-GST")
    folder.mkdir(parents=True, exist_ok=True)
    inst = {}
    if zz_snapshot is not None:
        inst["qubit1_qubit2"] = {"submodules": {"iswap": {"parameters": {"zz_phase": {"value": zz_snapshot}}}}}
    (folder / "snapshot.json").write_text(json.dumps({"instruments": inst}))
    with open(gst_dir / "gst_dg645_runs.jsonl", "a") as fh:
        fh.write(json.dumps({"kind": "gst_run", "tuid": tuid, "label": "GST FLUX 250ns 0.700mA run 1", "gate_w": 250e-9,
                             "pump_f": 250.0e6, "pump_p": -10.0, "dg645": {"gap": 16e-9}}) + "\n")
        if zz_log is not None:
            fh.write(json.dumps({"kind": "iswap_ctx_run", "tuid": tuid, "run": 1, "zz": [zz_log, 500.0e3]}) + "\n")
    table = tmp_path / "zz_points.json"
    table.write_text(json.dumps({"points": [{"label": "P1", "bias_mA": 0.700, "width_ns": 250.0, "floquet_phi_zz": -42.5}]}))
    ga.configure(gst_dir=str(gst_dir), datadir=str(datadir), model_table=str(table))


def test_resolve_phi_zz(tmp_path):
    t1, t2, t3 = "20000101-000001-000-aaaaaa", "20000101-000002-000-bbbbbb", "20000101-000003-000-cccccc"
    _fake_run(tmp_path, t1, zz_snapshot=-41.25)
    _fake_run(tmp_path, t2, zz_log=-41.5)
    _fake_run(tmp_path, t3)
    assert ga.resolve_phi_zz(t1, -40) == (-40.0, "given")
    v, src = ga.resolve_phi_zz(t1, "edge"); assert v == -41.25 and src.startswith("edge (snapshot")
    v, src = ga.resolve_phi_zz(t2, "edge"); assert v == -41.5 and src.startswith("edge (run log")
    with pytest.raises(ValueError, match="not resolved"):
        ga.resolve_phi_zz(t3, "edge")
    v, src = ga.resolve_phi_zz(t3, "auto"); assert v == -42.5 and src.startswith("model")
    assert ga.gate_point(t3)["bias_mA"] == 0.700
    with pytest.raises(ValueError):
        ga.resolve_phi_zz(t3, "bogus")
    with pytest.raises(ValueError, match="different phi_zz"):
        ga.resolve_for([t1, t2, t3], "auto", tol_deg=0.1)
