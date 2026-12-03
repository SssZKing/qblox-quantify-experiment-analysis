"""Gauge-invariant numbers of a GST iSWAP fit; the fits come from qqea.tomography.gst.analysis.

composite (context fit): P_k = [Gi] . G_first . G_later^(k-1) . [Gi] for k = 1, 2, 4 (pads only for the padded design) vs the same
    target product: eigenvalue non-unitary average gate infidelity and eigenvalue entanglement infidelity (gauge invariant). The k = 1
    number is the cost of an isolated iSWAP; also the first / later non-unitary F and Gi alone.
budget (standard fit): iSWAP and 1Q F vs own target (stdgaugeopt), eigenvalue F (gauge-invariant, includes coherent eigenphase
    errors), eigenvalue non-unitary F (incoherent only); closest unitary vs target, before and after the best 4 local Z rotations
    (virtual Z); the same numbers in a gauge with the iSWAP weighted 100x (how much of the gap to the target is gauge).
transfer (standard fit): population transfer T[j, i] = <j| Lambda(|i><i|) |j> of the iSWAP in the standard and iSWAP-weighted gauges,
    error per input (|00> stays, |01> <-> |10>, |11> stays).

Library use:
    from qqea.tomography.gst import analysis as ga, composite as gc
    S = ga.setup(-45); est_ctx = ga.fit_estimate(S, [tuid], ctx=True)[0]; gc.composite(est_ctx)
    est = ga.fit_estimate(S, [tuid], ctx=False)[0]; gc.budget(est, -45); gc.transfer(est)
    gc.analyze(tuid, -45, pad=False, what=("composite", "budget", "transfer"))
CLI:
    python -m qqea.tomography.gst.composite <tuid> --phi-zz -45 [--pad] [--what composite,budget,transfer] [--gst-dir D] [--datadir D] [--out-dir D]
    Output: <out-dir>/gst_comp_<tuid[:15]>_zz<phi>[_pad].json (default out-dir: <gst-dir>/context_fits).
"""
import argparse
import json
import os
import time

import numpy as np

from . import analysis as ga
from pygsti.algorithms import gaugeopt_to_target  
from pygsti.tools import change_basis  
from scipy.optimize import minimize  

rp, ISW, ISW2, GI = ga.rp, ga.ISW, ga.ISW2, ga.GI
WHAT = ("composite", "budget", "transfer")


def _dense(mm, l):
    return np.real(mm.operations[l].to_dense())


def composite(est, ks=(1, 2, 4), padded=False):
    """Run composites of a CONTEXT-fit estimate (needs Giswap and Gisw2)."""
    m, t = est.models["stdgaugeopt"], est.models["target"]
    out = {"padded": bool(padded)}
    for nm, l in (("first", ISW), ("later", ISW2)):
        out[nm + "_nonunitary_F"] = 1 - float(rp.eigenvalue_nonunitary_avg_gate_infidelity(m.operations[l], t.operations[l], m.basis))
    for k in ks:
        def prod(mm):
            P = _dense(mm, ISW)
            for _ in range(k - 1):
                P = _dense(mm, ISW2) @ P
            if padded:
                P = _dense(mm, GI) @ P @ _dense(mm, GI)
            return P
        P, Pt = prod(m), prod(t)
        out["k%d" % k] = {"nonunitary_avg_infid": float(rp.eigenvalue_nonunitary_avg_gate_infidelity(P, Pt, m.basis)),
                          "eig_entanglement_infid": float(rp.eigenvalue_entanglement_infidelity(P, Pt, m.basis))}
    out["Gi_nonunitary"] = float(rp.eigenvalue_nonunitary_avg_gate_infidelity(_dense(m, GI), _dense(t, GI), m.basis))
    return out


def iswap_weighted_gauge(est, weight=100.0):
    return gaugeopt_to_target(est.models["final iteration estimate"], est.models["target"],
                              item_weights={"gates": 1.0, "spam": 0.001, ISW: weight})


def _metrics(mm, tgt, lbl):
    op, top = mm.operations[lbl], tgt.operations[lbl]
    return dict(F_tgt=1 - float(rp.avg_gate_infidelity(op, top, mm.basis)), F_eig=1 - float(rp.eigenvalue_avg_gate_infidelity(op, top, mm.basis)),
                F_nonunit=1 - float(rp.eigenvalue_nonunitary_avg_gate_infidelity(op, top, mm.basis)))


def budget(est, phi_zz, theta_p=90, weighted=None):
    """Gauge-dependent vs gauge-invariant iSWAP and 1Q numbers of a STANDARD-fit estimate."""
    m, tgt = est.models["stdgaugeopt"], est.models["target"]
    oneq = lambda mm: {str(l): _metrics(mm, tgt, l) for l in mm.operations if l.name in ga.ONEQ}
    r = {"iswap": _metrics(m, tgt, ISW), "oneq": oneq(m)}
    gi = ga.gate_info(m.operations[ISW], tgt.operations[ISW], m, theta_p)
    U = gi["U"].full(); V = ga.R.iSWAP_RPE((np.deg2rad(theta_p), 0, 0, 0, np.deg2rad(phi_zz))).full()
    Fu = lambda A, B: (abs(np.trace(A.conj().T @ B)) ** 2 + 4) / 20
    Z = lambda a, b: np.kron(np.diag([1, np.exp(1j * a)]), np.diag([1, np.exp(1j * b)]))
    best = minimize(lambda x: -Fu(Z(x[2], x[3]) @ U @ Z(x[0], x[1]), V), np.zeros(4), method="Nelder-Mead",
                    options=dict(xatol=1e-6, fatol=1e-10, maxiter=4000))
    r["U"] = dict(F_U=float(Fu(U, V)), F_U_localZ=float(-best.fun), localZ_deg=[float(x) for x in np.degrees(best.x)], angles=gi["angles"])
    mw = weighted if weighted is not None else iswap_weighted_gauge(est)
    r["iswap_weighted_gauge"] = _metrics(mw, tgt, ISW)
    r["oneq_weighted_gauge"] = oneq(mw)
    return r


def transfer(est, weighted=None):
    """Computational-basis population transfer of the iSWAP of a STANDARD-fit estimate, in the std and iSWAP-weighted gauges."""
    out = {}
    mw = weighted if weighted is not None else iswap_weighted_gauge(est)
    ideal = {0: 0, 1: 2, 2: 1, 3: 3}
    for gname, mm in (("std", est.models["stdgaugeopt"]), ("isw", mw)):
        S = change_basis(mm.operations[ISW].to_dense(), "pp", "std")       # superoperator on vec(rho) in pygsti's std basis
        T = np.zeros((4, 4))
        for i in range(4):
            rho = np.zeros((4, 4), complex); rho[i, i] = 1
            T[:, i] = np.real(np.diag((S @ rho.flatten()).reshape(4, 4)))
        out[gname] = dict(T=T.tolist(), err=[float(1 - T[ideal[i], i]) for i in range(4)])
    return out


def analyze(tuid, phi_zz, pad=False, what=WHAT, design=ga.DESIGN, gst_dir=ga.GST_DIR, datadir=ga.DATA_DIR, out_dir=None, verbose=True,
            allow_incomplete=False):
    what = tuple(what)
    phi_zz, phi_src = ga.resolve_phi_zz(tuid, phi_zz, gst_dir=gst_dir, datadir=datadir)
    if verbose and phi_src != "given":
        print("target phi_zz %.2f deg from %s" % (phi_zz, phi_src), flush=True)
    dc = ga.require_complete_design(phi_zz, design, gst_dir, pad, "composite" in what, allow_incomplete, verbose)
    S = ga.setup(phi_zz, design=design, gst_dir=gst_dir, pad=pad)
    t0 = time.time()
    counts = ga.load_counts(S, [tuid], datadir)
    out = {"tuid": tuid, "phi_zz": S.phi_zz, "phi_zz_source": phi_src, "padded": S.pad, "run": ga.run_info(tuid, gst_dir),
           "design_check": {k: dc[k] for k in ("ok", "warnings")}}
    if "composite" in what:
        est = ga.fit_estimate(S, [tuid], True, counts=counts)[0]
        c = out["composite"] = composite(est, padded=S.pad)
        if verbose:
            print("first pulse non-unitary F %.4f | later pulse non-unitary F %.4f | Gi alone non-unitary infid %.4f" % (
                c["first_nonunitary_F"], c["later_nonunitary_F"], c["Gi_nonunitary"]))
            for k in (1, 2, 4):
                v = c["k%d" % k]
                print("k=%d run%s: non-unitary avg infidelity %.4f (per pulse %.4f) | eigenvalue entanglement infidelity %.4f" % (
                    k, " incl. pads" if S.pad else "", v["nonunitary_avg_infid"], v["nonunitary_avg_infid"] / k, v["eig_entanglement_infid"]))
    if "budget" in what or "transfer" in what:
        est = ga.fit_estimate(S, [tuid], False, counts=counts)[0]
        mw = iswap_weighted_gauge(est)
        if "budget" in what:
            b = out["budget"] = budget(est, S.phi_zz, S.theta_p, weighted=mw)
            if verbose:
                i, w = b["iswap"], b["iswap_weighted_gauge"]
                print("iSWAP: F vs target %.4f | F eigenvalue (gauge-inv.) %.4f | F non-unitary %.4f | closest unitary vs target %.4f -> after local Z %.4f (Z %s deg)" % (
                    i["F_tgt"], i["F_eig"], i["F_nonunit"], b["U"]["F_U"], b["U"]["F_U_localZ"], [round(x, 1) for x in b["U"]["localZ_deg"]]))
                print("  iSWAP-weighted gauge: F vs target %.4f | 1Q F vs target %s" % (w["F_tgt"], {k: round(v["F_tgt"], 4) for k, v in b["oneq_weighted_gauge"].items()}))
                print("  1Q std gauge: F vs target %s | F eigenvalue %s" % ({k: round(v["F_tgt"], 4) for k, v in b["oneq"].items()},
                      {k: round(v["F_eig"], 4) for k, v in b["oneq"].items()}))
        if "transfer" in what:
            tr = out["transfer"] = transfer(est, weighted=mw)
            if verbose:
                for g, v in tr.items():
                    T = np.array(v["T"])
                    print("%s gauge | P(right output | input): 00 %.4f, 01->10 %.4f, 10->01 %.4f, 11 %.4f | error %s %% | 11 -> 00/01/10: %.3f/%.3f/%.3f" % (
                        g, T[0, 0], T[2, 1], T[1, 2], T[3, 3], [round(100 * e, 2) for e in v["err"]], T[0, 3], T[1, 3], T[2, 3]))
    if verbose:
        print("(%.0f s)" % (time.time() - t0), flush=True)
    if out_dir is not False:
        od = out_dir or os.path.join(ga._g(gst_dir), "context_fits")
        os.makedirs(od, exist_ok=True)
        path = os.path.join(od, "gst_comp_%s_zz%.0f%s.json" % (tuid[:15], S.phi_zz, "_pad" if S.pad else ""))
        json.dump(out, open(path, "w"), indent=1, default=float)
        if verbose:
            print("written", path.replace("\\", "/"))
    return out


def _cli(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("tuid")
    p.add_argument("--phi-zz", type=ga._phi_arg, required=True, help="deg, or edge / model / auto (gst_analysis.resolve_phi_zz)")
    p.add_argument("--pad", action="store_true")
    p.add_argument("--allow-incomplete", action="store_true", help="fit even if the design check fails (warns)")
    p.add_argument("--what", default=",".join(WHAT), help="comma list of composite, budget, transfer")
    p.add_argument("--design", default=None)
    p.add_argument("--device", default=None, help="device.yaml (gst_analysis.configure_from_device)")
    p.add_argument("--gst-dir", default=None)
    p.add_argument("--datadir", default=None)
    p.add_argument("--out-dir", default=None)
    a = p.parse_args(argv)
    if a.device:
        ga.configure_from_device(a.device)
    what = [w.strip() for w in a.what.split(",") if w.strip()]
    bad = set(what) - set(WHAT)
    if bad:
        p.error("unknown --what %s" % sorted(bad))
    analyze(a.tuid, a.phi_zz, pad=a.pad, what=what, design=a.design, gst_dir=a.gst_dir, datadir=a.datadir, out_dir=a.out_dir,
            allow_incomplete=a.allow_incomplete)


if __name__ == "__main__":
    _cli()
