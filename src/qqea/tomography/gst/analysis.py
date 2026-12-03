"""Two-qubit iSWAP GST analysis (hybrid design, DG645 path): standard fit + context fit.

(1) standard fit: full TP, L <= 1, 2, 4 on the acquired subset, target U(pi/2, 0, 0, phi_ZZ) (paper Eq. 15) with phi_ZZ = the MEASURED residual conditional phase
    (edge calibration or model table, see resolve_phi_zz; a design's nominal phi_zz is not the right target). 2DeltaLogL/dof, N_sigma, misfit per
    circuit by iSWAP train length k = 0/1/2/4, iSWAP F_avg vs target, eigenvalue non-unitary F, closest-unitary angles, 1Q / idle F.
(2) context fit: every Giswap that directly follows another Giswap (2nd..4th pulse of a DG645 train) becomes its own gate Gisw2
    ("first" = Giswap, "later" = Gisw2). Likelihood-ratio gain vs the extra parameters (240) and the eigenphases of
    D = U(Gisw2) U(Giswap)^dag (gauge-invariant) = context phase per extra pulse.

Variants: pad=True for the padded design (every iSWAP run acquired as Gi:0 . run . Gi:0); the train gap (a gap scan)
changes no circuit, so it is the standard analysis with the gap recorded (taken from gst_dg645_runs.jsonl if not given).

Library use:
    import gst_analysis as ga
    S = ga.setup(phi_zz=-45)                       # model, design, acquired circuits, L lists
    a = ga.fit(S, [tuid], ctx=False); b = ga.fit(S, [tuid], ctx=True)
    res = ga.analyze([tuid], phi_zz=-45)           # both fits (+ pooled when several tuids), printed and written as json
CLI:
    python -m qqea.tomography.gst.analysis <tuid> [<tuid> ...] --phi-zz -45 [--pad] [--gap-ns 100] [--standard-only] [--no-pool]
                           [--design design.json] [--gst-dir D] [--datadir D] [--out-dir D] [--report]
    Output: <out-dir>/iswap_hyb_an_<last tuid[:15]>_zz<phi>[_pad][_gap<g>].json (default out-dir: <gst-dir>/context_fits).
    tuid SIM<n> = self-test on data simulated from a depolarized target.
    python -m qqea.tomography.gst.analysis --check-design --phi-zz -45 [--design f] [--pad] [--strict-context]   (exit 1 if incomplete)
    --phi-zz also takes edge | model | auto: resolve_phi_zz(tuid, mode) reads the edge zz_phase at acquisition (the run's
    snapshot, else gst_dg645_runs.jsonl) or the model estimate at the run's gate point (table --model-table); auto = edge, else
    model. The resolved value and its source are printed and stored in meta (phi_zz_source); unresolvable -> error.
Design check: every fit first runs check_design(theta_p, phi_zz, design) on the target it fits against (germ amplification,
fiducial completeness, rank of the Jacobian over the acquired circuits; standard and context model) and stops on an incomplete
design unless allow_incomplete / --allow-incomplete. Run --check-design for the phi_zz range a design covers; a U(pi/2, 0, 0, phi_ZZ)
design is typically incomplete at phi_zz 0 and 180 (germ amplification fails; parameters still identifiable).
Cores: qqea.tomography.gst.model (build_model), .dataset, qqea.tomography.process / iswap. Device settings: configure() or
configure_from_device(device.yaml); nothing device-specific is built in.
"""
import argparse
import json
import os
import re
import sys
import time

import numpy as np
import pygsti
import qutip as qt
from pygsti.baseobjs import Label
from pygsti.report import reportables as rp
from pygsti.tools import change_basis
from quantify_core.data.handling import load_dataset, set_datadir
from scipy.stats import chi2 as _chi2

from ..iswap import deg, extract_angles
from ..process import closest_unitary
from . import model as R
from .dataset import ds_from_dataset_txt, gst_ds_to_pygsti_dataset_txt

# ---- device settings: explicit arguments, or configure() / configure_from_device(); nothing device-specific is built in
_CFG = {"gst_dir": None, "datadir": None, "design": None, "run_log": None, "model_table": None, "edge": "qubit1_qubit2"}
DESIGN = GST_DIR = DATA_DIR = ZZ_MODEL_TABLE = None      # defaults of the function arguments: resolved from _CFG at use


def configure(**kw):
    """Set the device settings used when an argument is not given: gst_dir (designs, circuit files), datadir (quantify data),
    design (design json name), run_log (GST run log, absolute or relative to gst_dir), model_table (phi_zz model points), edge."""
    bad = set(kw) - set(_CFG)
    if bad:
        raise KeyError("unknown settings %s" % sorted(bad))
    _CFG.update({k: v for k, v in kw.items() if v is not None})
    return dict(_CFG)


def configure_from_device(device_yaml):
    """configure() from a device.yaml (structure proposal section 3): paths are relative to the file's folder."""
    import yaml
    d = yaml.safe_load(open(device_yaml, encoding="utf-8"))
    base, p = os.path.dirname(os.path.abspath(device_yaml)), d.get("paths", {})
    j = lambda k: os.path.join(base, p[k]) if p.get(k) else None
    return configure(gst_dir=j("gst_dir"), datadir=j("data_dir"), run_log=j("gst_run_log"), model_table=j("zz_model_table"),
                     design=(d.get("gst") or {}).get("design"))


def _need(key, value):
    v = value if value is not None else _CFG[key]
    if v is None:
        raise ValueError("%s not set: pass it, or call configure(%s=...) / configure_from_device(device.yaml)" % (key, key))
    return v


_g = lambda v: _need("gst_dir", v)
_d = lambda v: _need("datadir", v)
_des = lambda v: _need("design", v)
_m = lambda v: _need("model_table", v)


def _run_log(gst_dir):
    f = _CFG["run_log"] or "gst_dg645_runs.jsonl"
    return f if os.path.isabs(f) else os.path.join(_g(gst_dir), f)


def _iswap_runs(c):
    """Lengths of the back-to-back iSWAP runs of a circuit, in order (as pycqed utils.gst_iswap_runs)."""
    out, n = [], 0
    for l in c.layertup:
        if getattr(l, "name", None) == "Giswap":
            n += 1
        elif n:
            out.append(n); n = 0
    return out + ([n] if n else [])

DIMS = [[[2, 2], [2, 2]], [[2, 2], [2, 2]]]
OUTCOMES = ("00", "01", "10", "11")
ISW, ISW2 = Label("Giswap", (0, 1)), Label("Gisw2", (0, 1))
GI = Label("Gi", (0,))
FIT_OPTIONS = {"min_prob_clip": 1e-7}
ONEQ = ("Gxpi2", "Gypi2", "Gi")


def L01(c):
    return pygsti.circuits.Circuit(c.layertup, line_labels=(0, 1))


def pad_string(s):
    """Gi:0 on each side of every back-to-back iSWAP run (the padded design)."""
    return re.sub(r"(?:Giswap:0:1)+", lambda m: "Gi:0" + m.group(0) + "Gi:0", s)


class GSTSetup:
    """Target model, design, acquired circuit list and the L <= 1 / 2 / 4 lists (restricted to the acquired subset)."""

    def __init__(self, phi_zz, design=DESIGN, gst_dir=GST_DIR, pad=False):
        self.gst_dir, self.design_file, self.pad = gst_dir, design, bool(pad)
        design, gst_dir = _des(design), _g(gst_dir)
        self.D = json.load(open(os.path.join(gst_dir, design)))
        self.D["phi_zz"] = self.phi_zz = float(phi_zz)
        self.theta_p = self.D["theta_p"]
        self.model = R.build_model(self.theta_p, self.phi_zz, idle=self.D["idle"])
        self.prep, self.meas = R.fiducials()
        self.germs = [L01(pygsti.circuits.Circuit(s)) for s in self.D["germs"]]
        acq = [pygsti.circuits.Circuit(s) for s in open(os.path.join(gst_dir, self.D["circuit_file"])).read().split("\n") if s.strip()]
        sub = set(c.str for c in acq)
        ladder = lambda Ls: list(dict.fromkeys(L01(c) for c in pygsti.circuits.create_lsgst_circuits(self.model, self.prep, self.meas, self.germs, Ls)))
        lists = [[c for c in ladder([1, 2, 4][:k + 1]) if c.str in sub] for k in range(3)]
        if self.pad:
            acq = [pygsti.circuits.Circuit(pad_string(c.str)) for c in acq]
            lists = [list(dict.fromkeys(pygsti.circuits.Circuit(pad_string(c.str), line_labels=(0, 1)) for c in l)) for l in lists]
            assert all(c.str in {a.str for a in acq} for c in lists[-1]), "padded L list not in the padded acquisition list"
        self.acq, self.lists = acq, lists


def setup(phi_zz, design=DESIGN, gst_dir=GST_DIR, pad=False):
    return GSTSetup(phi_zz, design=design, gst_dir=gst_dir, pad=pad)


def context_relabel(c):
    """Giswap directly after a Giswap -> Gisw2 (later pulse of a train)."""
    lay, prev = [], None
    for l in c.layertup:
        lay.append(ISW2 if (l == ISW and prev == ISW) else l)
        prev = l
    return pygsti.circuits.Circuit(lay, line_labels=(0, 1))


def load_counts(S, tuids, datadir=DATA_DIR):
    """Counts per acquired circuit string, summed over the tuids (pooled)."""
    set_datadir(_d(datadir))
    key = lambda o: o[0] if isinstance(o, tuple) else o
    tot = {}
    for t in tuids:
        if t.startswith("SIM"):
            mn = S.model.copy(); mn.set_all_parameterizations("full TP"); mn = mn.depolarize(op_noise=0.02, spam_noise=0.05)
            ds = pygsti.data.simulate_data(mn, S.acq, 3000, seed=int(t[3:] or 1))
        else:
            ds = ds_from_dataset_txt(gst_ds_to_pygsti_dataset_txt(load_dataset(t), S.acq, mode="2q"))
        for c in S.acq:
            d = {key(o): v for o, v in ds[c].counts.items()}
            tot[c.str] = tot.get(c.str, 0) + np.array([d.get(o, 0) for o in OUTCOMES], float)
    return tot


def make_dataset(counts, relabel=None):
    ds = pygsti.data.DataSet(outcome_labels=list(OUTCOMES))
    for s, v in counts.items():
        c = pygsti.circuits.Circuit(s)
        ds.add_count_dict(relabel(c) if relabel else c, {o: float(x) for o, x in zip(OUTCOMES, v)})
    ds.done_adding_data()
    return ds


def run_fit(S, counts, relabel=None, new_labels=(), drop_iswap=False):
    """Full-TP long-sequence GST of the counts with the circuits relabelled. new_labels: extra 2Q gates started as copies of
    Giswap; drop_iswap removes Giswap itself (when every pulse gets a new label). Returns (estimate, dataset, L lists)."""
    ds = make_dataset(counts, relabel)
    m0 = S.model.copy()
    for l in new_labels:
        m0.operations[l] = m0.operations[ISW].copy()
    if drop_iswap:
        del m0.operations[ISW]
    m0.set_all_parameterizations("full TP")
    L = [list(dict.fromkeys(relabel(c) for c in l)) for l in S.lists] if relabel else S.lists
    res = pygsti.run_long_sequence_gst_base(ds, m0, L, advanced_options=dict(FIT_OPTIONS), verbosity=0,
                                            disable_checkpointing=True)          # no gst_checkpoints/ in the cwd
    return list(res.estimates.values())[0], ds, L


def gate_info(op, top, m, theta_p):
    """F_avg vs target (gauge-dependent), eigenvalue non-unitary F (gauge-invariant), closest unitary and its angles."""
    S = qt.Qobj(change_basis(op.to_dense(), "pp", "std").conj(), dims=DIMS, superrep="super")
    U, ev = closest_unitary(qt.to_chi(S))
    ang = {k: (float(v) if v is not None and np.isfinite(v) else float("nan"))
           for k, v in deg(extract_angles(U, phi_p=0 if theta_p == 90 else None)).items()}
    return {"F_avg": 1 - float(rp.avg_gate_infidelity(op, top, m.basis)),
            "F_avg_nonunitary": 1 - float(rp.eigenvalue_nonunitary_avg_gate_infidelity(op, top, m.basis)),
            "unitarity_proxy": float(ev.max() / ev.sum()), "angles": ang, "U": U}


def goodness(m, ds, cl):
    t = np.asarray(pygsti.tools.two_delta_logl_per_circuit(m, ds, circuits=cl), float)
    dof = 3 * len(cl) - m.num_params
    return t, dof


def summarize_fit(S, est, ds, L, tuids, ctx):
    m, tgt = est.models["stdgaugeopt"], est.models["target"]
    cl = L[-1]
    t, dof = goodness(m, ds, cl)
    grp = {}
    for c, v in zip(cl, t):
        r = _iswap_runs(pygsti.circuits.Circuit(c.str.replace("Gisw2", "Giswap")))
        grp.setdefault(r[0] if r else 0, []).append(v)
    out = {"tuids": list(tuids), "ctx": ctx, "n": len(cl), "sum2dl": float(t.sum()), "dof": dof, "ratio": float(t.sum() / dof),
           "N_sigma": float((t.sum() - dof) / np.sqrt(2 * dof)), "groups": {str(k): float(np.mean(v)) for k, v in sorted(grp.items())},
           "num_params": int(m.num_params)}
    gi = gate_info(m.operations[ISW], tgt.operations[ISW], m, S.theta_p)
    out["iswap"] = {k: v for k, v in gi.items() if k != "U"}
    out["oneq"] = {"%s:%s" % (l.name, ",".join(map(str, l.sslbls))): 1 - float(rp.avg_gate_infidelity(m.operations[l], tgt.operations[l], m.basis))
                   for l in m.operations if l.name in ONEQ}
    if ctx:
        g2 = gate_info(m.operations[ISW2], tgt.operations[ISW2], m, S.theta_p)
        out["iswap2"] = {k: v for k, v in g2.items() if k != "U"}
        Dm = (g2["U"] * gi["U"].dag()).full()
        ph = np.angle(np.linalg.eigvals(Dm)); ph = np.degrees(ph - ph[np.argmin(np.abs(ph))])
        out["context_eigphases_deg"] = sorted(float(x) for x in ph)
        dg = np.diag(Dm); dg = dg / (dg[0] / abs(dg[0]))
        out["context_diag_phases_deg"] = {"q1(10)": float(np.degrees(np.angle(dg[2]))), "q2(01)": float(np.degrees(np.angle(dg[1]))),
                                          "11": float(np.degrees(np.angle(dg[3]))), "offdiag_norm": float(np.linalg.norm(Dm - np.diag(np.diag(Dm))))}
    return out


def fit_estimate(S, tuids, ctx, datadir=DATA_DIR, counts=None):
    """(estimate, dataset, L) of the standard (ctx False) or context (ctx True) fit."""
    counts = load_counts(S, tuids, datadir) if counts is None else counts
    if ctx:
        return run_fit(S, counts, relabel=context_relabel, new_labels=(ISW2,))
    return run_fit(S, counts)


def fit(S, tuids, ctx, datadir=DATA_DIR, counts=None):
    """Standard (ctx False) or context (ctx True) fit -> summary dict."""
    est, ds, L = fit_estimate(S, tuids, ctx, datadir, counts)
    return summarize_fit(S, est, ds, L, tuids, ctx)


def likelihood_ratio(a, b):
    lr = a["sum2dl"] - b["sum2dl"]; extra = b["num_params"] - a["num_params"]
    return lr, extra, (float(_chi2.sf(lr, extra)) if lr > 0 else 1.0)


def run_info(tuid, gst_dir=GST_DIR):
    """Run number, label, DG645 gap (ns), padded flag and hardware context flag from gate_set_tomography/gst_dg645_runs.jsonl."""
    info = {}
    f = _run_log(gst_dir)
    if not os.path.exists(f) or tuid.startswith("SIM"):
        return info
    for line in open(f, encoding="utf-8"):
        if tuid not in line:
            continue
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("tuid") != tuid:
            continue
        if r.get("kind") == "gst_run":
            lab = r.get("label", "")
            info.update(label=lab, padded=" padded " in " %s " % lab)
            if r.get("dg645", {}).get("gap") is not None:
                info["gap_ns"] = round(float(r["dg645"]["gap"]) * 1e9, 1)
            m = re.search(r"\brun (\d+)\b", lab)
            if m:
                info["run"] = int(m.group(1))
        elif r.get("kind") == "iswap_ctx_run":
            info.update(run=r.get("run"), hw_context=r.get("ctx"))
    return info


def output_name(tuids, phi_zz, pad=False, gap_ns=None, prefix="iswap_hyb_an"):
    return "%s_%s_zz%.0f%s%s.json" % (prefix, tuids[-1][:15], phi_zz, "_pad" if pad else "", "_gap%.0f" % gap_ns if gap_ns is not None else "")


def print_result(r):
    a, b = r["base"], r.get("ctx")
    print("standard fit: 2dlogL/dof %.3f, N_sigma %.1f | misfit per circuit by train k %s" % (a["ratio"], a["N_sigma"], {k: round(v, 2) for k, v in a["groups"].items()}))
    print("  iSWAP F_avg vs target %.4f | non-unitary-only F %.4f | angles %s" % (a["iswap"]["F_avg"], a["iswap"]["F_avg_nonunitary"],
          {k: round(v, 1) for k, v in a["iswap"]["angles"].items() if np.isfinite(v)}))
    print("  1Q / idle F_avg %s" % {k: round(v, 4) for k, v in a["oneq"].items()})
    if b:
        print("context fit: 2dlogL/dof %.3f, N_sigma %.1f | misfit by k %s" % (b["ratio"], b["N_sigma"], {k: round(v, 2) for k, v in b["groups"].items()}))
        print("  LR gain %.1f for %d extra params (p = %.2g) | FIRST pulse F_avg %.4f non-unitary %.4f | LATER F_avg %.4f non-unitary %.4f" % (
            r["LR"], r["extra_params"], r["p"], b["iswap"]["F_avg"], b["iswap"]["F_avg_nonunitary"], b["iswap2"]["F_avg"], b["iswap2"]["F_avg_nonunitary"]))
        print("  context eigenphases %s deg | diag phases %s" % ([round(x, 1) for x in b["context_eigphases_deg"]],
              {k: round(v, 2) for k, v in b["context_diag_phases_deg"].items()}), flush=True)


PHI_MODES = ("edge", "model", "auto")


def gate_point(tuid, gst_dir=GST_DIR, datadir=DATA_DIR):
    """Gate point of a GST run: bias (mA, from the run label or the GS210 in the snapshot), pump frequency (Hz) and power (dBm),
    gate width (s), DG645 train gap (s), from gst_dg645_runs.jsonl."""
    gp = {}
    f = _run_log(gst_dir)
    if os.path.exists(f):
        for line in open(f, encoding="utf-8"):
            if tuid in line:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if r.get("tuid") == tuid and r.get("kind") == "gst_run":
                    gp.update(width=r.get("gate_w"), pump_f=r.get("pump_f"), pump_p=r.get("pump_p"), gap=(r.get("dg645") or {}).get("gap"))
                    m = re.search(r"(\d+\.\d+)\s*mA", r.get("label", ""))
                    if m:
                        gp["bias_mA"] = float(m.group(1))
    if "bias_mA" not in gp:
        try:
            set_datadir(_d(datadir))
            from quantify_core.data.handling import load_snapshot
            gs = load_snapshot(tuid)["instruments"].get("GS210_1", {}).get("parameters", {})
            cur = gs.get("current", {}).get("value")
            if cur is not None:
                gp["bias_mA"] = float(cur) * 1e3
        except Exception:
            pass
    return gp


def _edge_zz(tuid, gst_dir, datadir):
    """zz_phase of the iSWAP edge at acquisition: the run's own snapshot, else the run log (gst_log 'zz').
    A snapshot without the edge falls back to the run log."""
    try:
        set_datadir(_d(datadir))
        from quantify_core.data.handling import load_snapshot
        e = load_snapshot(tuid)["instruments"].get(_CFG["edge"])
        if e:
            v = e["submodules"]["iswap"]["parameters"].get("zz_phase", {}).get("value")
            if isinstance(v, (int, float)) and np.isfinite(v):
                return float(v), "edge (snapshot of %s)" % tuid[:15]
    except Exception:
        pass
    f = _run_log(gst_dir)
    if os.path.exists(f):
        for line in open(f, encoding="utf-8"):
            if tuid in line:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                z = r.get("zz") if r.get("tuid") == tuid else None
                if isinstance(z, list) and z and isinstance(z[0], (int, float)) and np.isfinite(z[0]):
                    return float(z[0]), "edge (run log, %s)" % r.get("kind")
    return None, "no edge zz_phase for %s (snapshot or run log)" % tuid[:15]


def _model_zz(gp, table, bias_tol_mA=0.002, width_tol_s=6e-9):
    """Model estimate from a table of Floquet points [{"bias_mA", "width_s", "phi_zz", ...}] (pump_model, petrescu_conv method):
    the point at the same bias and width. Until devices/<device>/models/zz.py exists this is a lookup, not an interpolation."""
    if not gp.get("bias_mA") or not gp.get("width"):
        return None, "no gate point (bias, width) for the model"
    table = _m(table)
    if not os.path.exists(table):
        return None, "no model table %s" % table.replace("\\", "/")
    rows = json.load(open(table, encoding="utf-8"))
    rows = rows.get("points", rows) if isinstance(rows, dict) else rows
    for r in rows:                                                 # the table may give the width in ns or in s
        if "width_s" not in r and "width_ns" in r:
            r["width_s"] = r["width_ns"] * 1e-9
        if "phi_zz" not in r and "floquet_phi_zz" in r:
            r["phi_zz"] = r["floquet_phi_zz"]
    hit = [r for r in rows if abs(r["bias_mA"] - gp["bias_mA"]) <= bias_tol_mA and abs(r["width_s"] - gp["width"]) <= width_tol_s]
    if not hit:
        return None, "no model point within %.0f uA / %.0f ns of %.4f mA, %.0f ns" % (bias_tol_mA * 1e3, width_tol_s * 1e9, gp["bias_mA"], gp["width"] * 1e9)
    r = min(hit, key=lambda r: (abs(r["bias_mA"] - gp["bias_mA"]), abs(r["width_s"] - gp["width"])))
    return float(r["phi_zz"]), "model (%s, %.4f mA, %.0f ns)" % (os.path.basename(table), r["bias_mA"], r["width_s"] * 1e9)


def resolve_phi_zz(tuid, mode, gst_dir=GST_DIR, datadir=DATA_DIR, model_table=ZZ_MODEL_TABLE):
    """Target phi_zz (deg) for a run. mode: a number (used as given), 'edge' (edge zz_phase at acquisition: snapshot, then run log),
    'model' (model estimate at the run's gate point), 'auto' (edge, else model). Returns (phi_zz, source). Raises ValueError when
    the mode cannot be resolved; nothing falls back silently to a default."""
    try:
        return float(mode), "given"
    except (TypeError, ValueError):
        pass
    if mode not in PHI_MODES:
        raise ValueError("phi_zz must be a number or one of %s, not %r" % (PHI_MODES, mode))
    tried = []
    if mode in ("edge", "auto"):
        v, src = _edge_zz(tuid, gst_dir, datadir)
        if v is not None:
            return v, src
        tried.append(src)
    if mode in ("model", "auto"):
        v, src = _model_zz(gate_point(tuid, gst_dir, datadir), model_table)
        if v is not None:
            return v, src
        tried.append(src)
    raise ValueError("phi_zz %r not resolved for %s: %s. Pass a number." % (mode, tuid[:15], "; ".join(tried)))


def resolve_for(tuids, mode, tol_deg=1.0, **kw):
    """One target for a fit over several tuids (pooled): every run must resolve to the same phi_zz within tol_deg."""
    vals = [resolve_phi_zz(t, mode, **kw) for t in tuids]
    if max(v for v, _ in vals) - min(v for v, _ in vals) > tol_deg:
        raise ValueError("runs resolve to different phi_zz (%s); fit them separately or pass a number" % ", ".join("%.1f" % v for v, _ in vals))
    return float(np.mean([v for v, _ in vals])), "; ".join(sorted({s for _, s in vals}))


def _phi_arg(s):
    """CLI value of --phi-zz: a number or edge / model / auto."""
    try:
        return float(s)
    except ValueError:
        if s in PHI_MODES:
            return s
        raise argparse.ArgumentTypeError("--phi-zz takes a number or one of %s" % ", ".join(PHI_MODES))


class DesignIncomplete(RuntimeError):
    """The GST design cannot determine every non-gauge parameter of the target model."""


_DESIGN_CHECKS = {}


def _effective_germ(g, ctx):
    """The germ as it appears inside a repetition: for the context model the second copy of germ.germ, relabelled
    (a lone Giswap germ repeats as Gisw2; Gx.Giswap stays Giswap)."""
    if not ctx:
        return g
    gg = context_relabel(pygsti.circuits.Circuit(list(g.layertup) * 2, line_labels=(0, 1)))
    return pygsti.circuits.Circuit(gg.layertup[len(g.layertup):], line_labels=(0, 1))


def _gauge_tangent(model, step=1e-6):
    """Tangent space of the gauge orbit of a gates-only model with 'full' gates (G -> S^-1 G S, S = 1 + eps E_ij gives
    dG = G E_ij - E_ij G; the parameters of a full gate are its matrix entries). Checked once against a finite difference."""
    from pygsti.models.gaugegroup import FullGaugeGroup
    d = model.dim
    ops = [(l, np.real(op.to_dense()), op.gpindices_as_array()) for l, op in model.operations.items()]
    T = np.zeros((d * d, model.num_params))
    for k in range(d * d):
        E = np.zeros((d, d)); E.flat[k] = 1.0
        for _, G, idx in ops:
            T[k, idx] = (G @ E - E @ G).ravel()
    gg = FullGaugeGroup(model.state_space, model.basis)               # finite-difference check of one generator
    e = np.zeros(gg.num_params); e[d + 2] = step
    m2 = model.copy(); m2.transform_inplace(gg.compute_element(gg.initial_params + e))
    fd = (m2.to_vector() - model.to_vector()) / step
    k = int(np.argmax(np.abs(e)))
    if not np.allclose(fd, T[k], atol=1e-4) and not np.allclose(fd, -T[k], atol=1e-4):
        raise RuntimeError("gauge tangent layout check failed (parameter order of the full gates differs)")
    u, s, _ = np.linalg.svd(T.T, full_matrices=False)
    return u[:, s > s[0] * 1e-6]


def _germ_check(S, phi_zz, ctx, threshold):
    """pyGSTi germ amplification (test_germ_set_infl, score 'all'), plus the gates that hold the un-amplified non-gauge directions."""
    from pygsti.algorithms import germselection as gsel
    from pygsti.algorithms import scoring
    m = R.build_model(S.theta_p, phi_zz, simulator="matrix", idle=S.D["idle"])
    if ctx:
        m.operations[ISW2] = m.operations[ISW].copy()
    germs = [_effective_germ(g, ctx) for g in S.germs]
    ok, spec = gsel.test_germ_set_infl(m, germs, return_spectrum=True, threshold=threshold)
    mm = gsel._remove_spam_vectors(m)
    obs = np.sort(np.real(spec))[mm.num_gauge_params:]
    out = {"germ_ok": bool(ok), "germ_score": float(scoring.list_score(obs, "all")), "threshold": float(threshold),
           "weakest_amplified": float(obs[obs >= 1.0 / threshold].min()) if np.any(obs >= 1.0 / threshold) else 0.0}
    D = np.real(sum(gsel._compute_twirled_ddd(mm, g, 1.0 / threshold) for g in germs))
    Q = _gauge_tangent(mm)                                          # orthonormal basis of the gauge directions
    w, V = np.linalg.eigh(D + (np.abs(D).max() + 1.0) * (Q @ Q.T))  # lift the gauge directions; small eigenvalues left = non-gauge
    weak = V[:, w < 1.0 / threshold]
    per = {}
    for i, lab in enumerate(mm.parameter_labels):
        per[str(lab[0])] = per.get(str(lab[0]), 0.0) + float(np.sum(weak[i] ** 2))
    out["n_unamplified"] = int(weak.shape[1])
    out["unamplified_by_gate"] = {k: round(v, 2) for k, v in sorted(per.items(), key=lambda kv: -kv[1]) if v > 0.05}
    return out


def _jacobian_check(S, phi_zz, ctx, rank_tol):
    """Rank of d(probabilities)/d(parameters) over the ACQUIRED circuits (L <= 4 list) for the full-TP model at the target: with
    full rank every non-gauge parameter is identifiable from this design, fiducial-pair reduction included."""
    mj = R.build_model(S.theta_p, phi_zz, idle=S.D["idle"])
    if ctx:
        mj.operations[ISW2] = mj.operations[ISW].copy()
    mj.set_all_parameterizations("full TP")
    L = [context_relabel(c) for c in S.lists[-1]] if ctx else S.lists[-1]
    dp = mj.sim.bulk_dprobs(L)
    sv = np.linalg.svd(np.array([dp[c][o] for c in L for o in dp[c].keys()]), compute_uv=False)
    rank, n_ng = int(np.sum(sv > sv[0] * rank_tol)), mj.num_params - mj.num_gauge_params
    return {"jacobian_rank": rank, "n_nongauge": int(n_ng), "rank_deficiency": int(max(0, n_ng - rank)),
            "conditioning": float(sv[n_ng - 1] / sv[0]), "n_circuits": len(L)}


def check_design(theta_p=None, phi_zz=None, design_json=DESIGN, idle=None, gst_dir=GST_DIR, pad=False, context=True,
                 threshold=1e6, rank_tol=1e-6, strict_context=False, verbose=False):
    """Is the GST design complete for the actual target gate (theta_p, phi_zz)? Three checks, for the standard model and (context=True)
    the context model (Gisw2 = copy of Giswap):
      germs     pyGSTi test_germ_set_infl, score 'all' (sum of 1/eigenvalue over the non-gauge directions) < threshold;
                n_unamplified and unamplified_by_gate name the gates whose parameters no germ amplifies;
      fiducials pyGSTi test_fiducial_list for the prep and the meas fiducials (informational completeness);
      jacobian  rank of the probability Jacobian over the acquired circuits = number of non-gauge parameters (identifiability).
    ok = standard germs, fiducials and both Jacobians complete. The context model's germ amplification is reported but only required
    with strict_context=True: this design repeats the later pulse only through the lone-Giswap germ, so most Gisw2 directions are
    identifiable (full Jacobian rank) but not amplified. theta_p and idle default to the design's values. ~25 s.
    Returns {"ok", "design", "theta_p", "phi_zz", "idle", "pad", "standard": {...}, "context": {...}, "warnings": [...]}."""
    if phi_zz is None:
        raise ValueError("phi_zz is required")
    design_json, gst_dir = _des(design_json), _g(gst_dir)
    S = setup(phi_zz, design=design_json, gst_dir=gst_dir, pad=pad)
    if theta_p is not None:
        S.theta_p = S.D["theta_p"] = float(theta_p)
    if idle is not None:
        S.D["idle"] = idle
    key = (os.path.abspath(os.path.join(gst_dir, design_json)), S.theta_p, round(float(phi_zz), 6), S.D["idle"], bool(pad), context,
           threshold, rank_tol, strict_context)
    if key in _DESIGN_CHECKS:
        return _DESIGN_CHECKS[key]
    from pygsti.algorithms import fiducialselection as fsel
    t0 = time.time()
    out = {"design": design_json, "theta_p": S.theta_p, "phi_zz": float(phi_zz), "idle": S.D["idle"], "pad": bool(pad), "warnings": []}
    for name, ctx in (("standard", False), ("context", True)) if context else (("standard", False),):
        r = _germ_check(S, float(phi_zz), ctx, threshold)
        m = R.build_model(S.theta_p, float(phi_zz), simulator="matrix", idle=S.D["idle"])
        r["fiducial_prep_ok"] = bool(fsel.test_fiducial_list(m, S.prep, "prep", threshold=threshold))
        r["fiducial_meas_ok"] = bool(fsel.test_fiducial_list(m, S.meas, "meas", threshold=threshold))
        r.update(_jacobian_check(S, float(phi_zz), ctx, rank_tol))
        out[name] = r
    st = out["standard"]
    ok = st["germ_ok"] and st["fiducial_prep_ok"] and st["fiducial_meas_ok"] and st["rank_deficiency"] == 0
    if context:
        cx = out["context"]
        ok = ok and cx["rank_deficiency"] == 0
        if not cx["germ_ok"]:
            msg = "context model: %d non-gauge directions not amplified by any germ (%s); identifiable at L <= 4 (Jacobian rank %d of %d)" % (
                cx["n_unamplified"], ", ".join("%s %.0f" % kv for kv in cx["unamplified_by_gate"].items()), cx["jacobian_rank"], cx["n_nongauge"])
            out["warnings"].append(msg)
            ok = ok and not strict_context
    out["ok"], out["seconds"] = bool(ok), round(time.time() - t0, 1)
    _DESIGN_CHECKS[key] = out
    if verbose:
        print_design_check(out)
    return out


def require_complete_design(phi_zz, design=DESIGN, gst_dir=GST_DIR, pad=False, context=True, allow_incomplete=False, verbose=True):
    """check_design before a fit: raises DesignIncomplete if incomplete, unless allow_incomplete (then a warning). Returns the check."""
    dc = check_design(None, phi_zz, design, gst_dir=gst_dir, pad=pad, context=context, verbose=verbose)
    if not dc["ok"]:
        if not allow_incomplete:
            if not verbose:
                print_design_check(dc)
            raise DesignIncomplete("design %s is incomplete for phi_zz %.1f (see the design check above); pass allow_incomplete=True "
                                   "(--allow-incomplete) to fit anyway" % (design, float(phi_zz)))
        print("WARNING: fitting with an incomplete design (allow_incomplete)", flush=True)
    return dc


def print_design_check(c):
    print("design check %s at theta_p %.1f, phi_zz %.1f (idle %s%s): %s (%.0f s)" % (c["design"], c["theta_p"], c["phi_zz"], c["idle"],
          ", padded" if c["pad"] else "", "COMPLETE" if c["ok"] else "INCOMPLETE", c["seconds"]))
    for name in ("standard", "context"):
        r = c.get(name)
        if r:
            print("  %-8s germs %s (score %.3g, threshold %.0e, %d un-amplified%s) | fiducials prep %s meas %s | Jacobian rank %d of %d "
                  "(deficiency %d, conditioning %.2e, %d circuits)" % (
                      name, "ok" if r["germ_ok"] else "INCOMPLETE", r["germ_score"], r["threshold"], r["n_unamplified"],
                      (": " + ", ".join("%s %.0f" % kv for kv in r["unamplified_by_gate"].items())) if r["n_unamplified"] else "",
                      r["fiducial_prep_ok"], r["fiducial_meas_ok"], r["jacobian_rank"], r["n_nongauge"], r["rank_deficiency"], r["conditioning"],
                      r["n_circuits"]))
    for w in c["warnings"]:
        print("  note:", w)
    print(flush=True)


def analyze(tuids, phi_zz, pad=False, gap_ns=None, ctx=True, pooled=True, design=DESIGN, gst_dir=GST_DIR, datadir=DATA_DIR,
            out_dir=None, verbose=True, allow_incomplete=False, model_table=ZZ_MODEL_TABLE):
    """Standard (+ context) fit per tuid, and pooled over all of them when there are several. Writes the json unless out_dir is False.
    Returns the list of results ({"base", "ctx", "LR", "extra_params", "p", "meta"} per tuid set).
    First checks that the design is complete for this target (check_design); raises DesignIncomplete unless allow_incomplete."""
    tuids = [str(t) for t in tuids]
    design, gst_dir, datadir = _des(design), _g(gst_dir), _d(datadir)
    phi_zz, phi_src = resolve_for(tuids, phi_zz, gst_dir=gst_dir, datadir=datadir, model_table=model_table)
    if verbose and phi_src != "given":
        print("target phi_zz %.2f deg from %s" % (phi_zz, phi_src), flush=True)
    dc = require_complete_design(phi_zz, design, gst_dir, pad, ctx, allow_incomplete, verbose)
    S = setup(phi_zz, design=design, gst_dir=gst_dir, pad=pad)
    infos = {t: run_info(t, gst_dir) for t in tuids}
    for t, i in infos.items():
        if "padded" in i and i["padded"] != S.pad:
            print("WARNING: %s is labelled %s in the run log but pad=%s" % (t[:15], "padded" if i["padded"] else "unpadded", S.pad), flush=True)
    if gap_ns is None:
        gaps = {i.get("gap_ns") for i in infos.values()} - {None}
        gap_tag = None
    else:
        gaps, gap_tag = {float(gap_ns)}, float(gap_ns)
    sets = [[t] for t in tuids] + ([tuids] if (pooled and len(tuids) > 1) else [])
    results = []
    for s in sets:
        t0 = time.time()
        counts = load_counts(S, s, datadir)
        r = {"base": fit(S, s, False, counts=counts)}
        if ctx:
            r["ctx"] = fit(S, s, True, counts=counts)
            r["LR"], r["extra_params"], r["p"] = likelihood_ratio(r["base"], r["ctx"])
        r["meta"] = {"phi_zz": S.phi_zz, "phi_zz_source": phi_src, "design": design, "pad": S.pad, "gap_ns": sorted(gaps) if gaps else None,
                     "design_check": {k: dc[k] for k in ("ok", "warnings")},
                     "runs": {t[:15]: infos[t] for t in s}, "analysed": time.strftime("%Y-%m-%dT%H:%M:%S")}
        results.append(r)
        if verbose:
            print("\n=== %s (%d runs) phi_zz %.1f%s%s, %.0f s" % (",".join(x[:15] for x in s), len(s), S.phi_zz, ", padded" if S.pad else "",
                  (", gap %s ns" % sorted(gaps)) if gaps else "", time.time() - t0))
            print_result(r)
    if out_dir is not False:
        od = out_dir or os.path.join(_g(gst_dir), "context_fits")
        os.makedirs(od, exist_ok=True)
        path = os.path.join(od, output_name(tuids, S.phi_zz, S.pad, gap_tag))
        json.dump(results, open(path, "w"), indent=1, default=float)
        if verbose:
            print("written", path.replace("\\", "/"))
    return results


def html_report(tuid, phi_zz, out_dir=None, tag="", design=DESIGN, gst_dir=GST_DIR, datadir=DATA_DIR):
    """pyGSTi standard HTML report of one unpadded run (run_long_sequence_gst over the full germ x L design, circuits that the hybrid
    design did not acquire dropped, LGST off). Writes <out_dir>/<tuid>_2Q_iSWAP_hyb_zz<phi><tag>/main.html + gst_results/."""
    design, gst_dir = _des(design), _g(gst_dir)
    S = setup(phi_zz, design=design, gst_dir=gst_dir)
    ds = make_dataset(load_counts(S, [tuid], datadir))
    m0 = S.model.copy(); m0.set_all_parameterizations("full TP")
    res = pygsti.run_long_sequence_gst(ds, m0, S.prep, S.meas, S.germs, [1, 2, 4],
                                       advanced_options=dict(FIT_OPTIONS, include_lgst=False), verbosity=1, disable_checkpointing=True)
    out = os.path.join(out_dir or os.path.join(_g(gst_dir), "GST_reports"), "%s_2Q_iSWAP_hyb_zz%.0f%s" % (tuid, S.phi_zz, ("_" + tag) if tag else "")).replace("\\", "/")
    pygsti.report.construct_standard_report(res, title="Q1Q2 iSWAP hybrid GST (%s, %s, phi_zz %.0f)" % (tuid, S.D["name"], S.phi_zz),
                                            verbosity=1).write_html(out, auto_open=False, verbosity=1)
    print("REPORT %s/main.html" % out, flush=True)
    try:
        res.write(out + "/gst_results")                      # loadable results; pyGSTi nests deep folders
    except OSError as err:                                      # Windows 260-character path limit in a deep out_dir
        print("gst_results not written (%s); use a shorter out_dir to keep them" % err.__class__.__name__, flush=True)
    return out


def _cli(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("tuids", nargs="*")
    p.add_argument("--check-design", action="store_true", help="only check that the design is complete for --phi-zz (no tuid needed)")
    p.add_argument("--allow-incomplete", action="store_true", help="fit even if the design check fails (warns)")
    p.add_argument("--strict-context", action="store_true", help="with --check-design: also require germ amplification of the context model")
    p.add_argument("--phi-zz", type=_phi_arg, required=True,
                   help="target phi_ZZ of U(pi/2, 0, 0, phi_ZZ) (deg), or edge / model / auto (resolve_phi_zz, per run)")
    p.add_argument("--model-table", default=None, help="Floquet points for --phi-zz model / auto")
    p.add_argument("--pad", action="store_true", help="padded design (Gi:0 . iSWAP run . Gi:0)")
    p.add_argument("--gap-ns", type=float, default=None, help="DG645 train gap (metadata + file tag; default: from the run log, no tag)")
    p.add_argument("--standard-only", action="store_true", help="skip the context fit")
    p.add_argument("--no-pool", action="store_true", help="no pooled fit over several tuids")
    p.add_argument("--design", default=None, help="design json (default: the device's)")
    p.add_argument("--device", default=None, help="device.yaml: paths, design (configure_from_device)")
    p.add_argument("--gst-dir", default=None)
    p.add_argument("--datadir", default=None)
    p.add_argument("--out-dir", default=None, help="default <gst-dir>/context_fits")
    p.add_argument("--report", action="store_true", help="also write the pyGSTi HTML report of each tuid (unpadded only)")
    a = p.parse_args(argv)
    if a.device:
        configure_from_device(a.device)
    configure(gst_dir=a.gst_dir, datadir=a.datadir, model_table=a.model_table)
    if isinstance(a.phi_zz, str):
        if not a.tuids:
            p.error("--phi-zz %s needs a tuid to resolve from" % a.phi_zz)
        v, src = resolve_for(a.tuids, a.phi_zz, gst_dir=a.gst_dir, datadir=a.datadir, model_table=a.model_table)
        print("target phi_zz %.2f deg from %s" % (v, src), flush=True)
        a.phi_zz = v
    if a.check_design:
        c = check_design(None, a.phi_zz, a.design, gst_dir=a.gst_dir, pad=a.pad, context=not a.standard_only,
                         strict_context=a.strict_context, verbose=True)
        sys.exit(0 if c["ok"] else 1)
    if not a.tuids:
        p.error("give tuids, or --check-design")
    analyze(a.tuids, a.phi_zz, pad=a.pad, gap_ns=a.gap_ns, ctx=not a.standard_only, pooled=not a.no_pool, design=a.design,
            gst_dir=a.gst_dir, datadir=a.datadir, out_dir=a.out_dir, allow_incomplete=a.allow_incomplete)
    if a.report:
        if a.pad:
            sys.exit("--report covers unpadded runs only")
        for t in a.tuids:
            html_report(t, a.phi_zz, design=a.design, gst_dir=a.gst_dir, datadir=a.datadir)


if __name__ == "__main__":
    _cli()
