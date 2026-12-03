"""Reported QPT fidelity from pooled runs: the command-line entry point.

Two independent choices (qqea.tomography.qpt.design.analyze does the work):
  --method  how counts + reference become a process map
      usc   equal-split linear SPAM correction (Maurya et al. appendix form; DEFAULT, the reported map)
      wopt  the same with the split that minimises the Choi negativity
      ebpt  EBPT Eq. 11 (rank-16 reference)
      raw   linear inversion with the ideal SPAM, no correction (a lower bound)
      mle   readout-aware CPTP maximum likelihood, each run's readout calibration in the forward model (optionally ZZ-aware)
      mle0  the same MLE with ideal readout
  --metric  how one number is read off the map
      target     F_avg to U(90, 0, 0, phi_ZZ) of Eq. 15, phi_ZZ fitted (DEFAULT), or to --target-rxy; split-dependent
      dressed    F_avg to the --target-rxy gate dressed with static ZZ (--dress-zz-mhz, --dress-ns on each side; design.dressed)
      eq15       F_avg of the full Eq. 15 fit over (theta_p, theta_1, theta_2, phi_ZZ)
      own        F_avg to the map's own closest unitary; split-dependent
      invariant  non-unitary F from the PTM eigenvalue magnitudes; gauge-independent, no coherent error
      eigen      eigenvalue F to U(90, 0, 0, phi_ZZ) (pyGSTi); gauge-independent
Values are raw (no shot-noise bias correction). --boot B gives the +- from a bootstrap over runs (B = 200 for reported values; slow
for mle). --gate idle: the target is the map's own closest unitary. Angles are in the reconstruction frame (see design.U_target).
Inputs: quantify tuids (data directory from --datadir or the environment variable QQEA_DATADIR) or pooled-P(00) .npz files (design.run_from_npz).
The MLE options --zz-edge-mhz (static ZZ, edge convention: the measured or model value of the operating point, never a fitted one), --pre-ns,
--post-ns (idle pads around the reconstructed block) and --envelope apply to mle / mle0 only. --target-rxy T1,P1,T2,P2 (deg) sets a
general target Rxy(T1, P1) on Q1 x Rxy(T2, P2) on Q2 instead of the iSWAP family.

usage: python -m qqea.tomography.qpt.fidelity [--method usc] [--metric target] [--outcomes 00|all] [--phi DEG] [--boot 0]
       [--gate iswap|idle] [--datadir DIR] [--zz-edge-mhz 0] [--pre-ns 0] [--post-ns 0] [--envelope square]
       [--target-rxy T1,P1,T2,P2] [--dress-zz-mhz Z --dress-ns T] [--all] inputs...
"""
import argparse
import os
import sys

import numpy as np

from . import design as qd


def load(inputs, datadir=None, outcomes=None, readout=False):
    """Runs from tuids or npz files."""
    npz = [x for x in inputs if str(x).endswith(".npz")]
    if npz:
        if len(npz) != len(inputs):
            raise ValueError("give either tuids or npz files, not both")
        return [qd.run_from_npz(f, outcomes or "00") for f in npz]
    datadir = datadir or os.environ.get("QQEA_DATADIR")
    if datadir:
        from quantify_core.data.handling import set_datadir
        set_datadir(datadir)
    return qd.load_runs(inputs, outcomes=outcomes, readout=readout)


def report_line(res, method, metric):
    sd = res.get("sd", {})
    if metric == "eq15":
        val, err = res["eq15"], sd.get("eq15")
        a = res["eq15_angles"]
        extra = " (theta_p %.2f, theta_1 %+.2f, theta_2 %+.2f, phi_ZZ %+.2f deg)" % (a["theta_p"], a["theta_1"], a["theta_2"], a["phi_zz"])
    else:
        val, err = res[metric], sd.get(metric)
        extra = ""
        if metric == "target" and "phi_zz" in res:
            extra = " (phi_ZZ %+.1f deg)" % res["phi_zz"]
        elif metric == "eigen" and "phi_zz_eigen" in res:
            extra = " (phi_ZZ %+.1f deg)" % res["phi_zz_eigen"]
    w = "" if res.get("w") in (None, 0.5) else ", w %.3f" % res["w"]
    return "QPTFID method %-5s metric %-9s | F_avg %.4f%s%s | %d runs, %d shots per setting%s%s" % (
        method, metric, val, (" +- %.4f" % err) if err is not None else "", extra, res["runs"], res["shots"], w,
        "  [default]" if (method, metric) == ("usc", "target") else "")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--method", default="usc", choices=qd.METHODS)
    ap.add_argument("--metric", default="target", choices=qd.METRICS)
    ap.add_argument("--outcomes", default=None, choices=["00", "all"])
    ap.add_argument("--phi", type=float, default=None, help="fix phi_ZZ (deg) instead of fitting it")
    ap.add_argument("--boot", type=int, default=0)
    ap.add_argument("--gate", default="iswap", choices=["iswap", "idle"])
    ap.add_argument("--datadir", default=None)
    ap.add_argument("--zz-edge-mhz", type=float, default=0.0)
    ap.add_argument("--pre-ns", type=float, default=0.0)
    ap.add_argument("--post-ns", type=float, default=0.0)
    ap.add_argument("--envelope", default="square", choices=["square", "gauss"])
    ap.add_argument("--target-rxy", default=None, help="general target: T1,P1,T2,P2 (deg), Rxy on Q1 x Rxy on Q2")
    ap.add_argument("--dress-zz-mhz", type=float, default=None, help="static ZZ (edge convention) for the dressed target")
    ap.add_argument("--dress-ns", type=float, default=None, help="ZZ time on each side of the dressed target")
    ap.add_argument("--all", action="store_true", help="every method x metric")
    a = ap.parse_args(argv)
    U = None
    if a.target_rxy:
        t1, p1, t2, p2 = map(float, a.target_rxy.split(","))
        U = np.kron(qd.rxy(t1, p1), qd.rxy(t2, p2))
    dress = (a.dress_zz_mhz * 1e6, a.dress_ns * 1e-9) if (U is not None and a.dress_zz_mhz is not None and a.dress_ns is not None) else None
    methods = qd.METHODS if a.all else (a.method,)
    metrics = qd.METRICS if a.all else (a.metric,)
    runs = load(a.inputs, a.datadir, a.outcomes, readout=any(m == "mle" for m in methods) and not a.inputs[0].endswith(".npz"))
    mle_kw = dict(zz_edge_hz=a.zz_edge_mhz * 1e6, pre=a.pre_ns * 1e-9, post=a.post_ns * 1e-9, envelope=a.envelope)
    if a.all and any(r.readout is None for r in runs):
        methods = tuple(m for m in methods if m != "mle")
        print("QPTFID note: method mle skipped (no readout for some runs)", flush=True)
    for m in methods:
        res = qd.analyze(runs, method=m, outcomes=a.outcomes, gate=a.gate, boot=a.boot, phi=a.phi,
                         eigen="eigen" in metrics and (a.gate == "iswap" or U is not None),
                         eq15="eq15" in metrics and a.gate == "iswap" and U is None, U_target=U, dress=dress,
                         **(mle_kw if m in ("mle", "mle0") else {}))
        for k in metrics:
            if k not in res or (a.gate == "idle" and U is None and k in ("target", "eigen")):
                continue
            print(report_line(res, m, k), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
