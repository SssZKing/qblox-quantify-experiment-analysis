"""Readout-aware, SPAM-corrected QPT of the iSWAP from per-run npz files: pooled over the runs + one fit per run.

Core:
qqea.tomography.process (reconstruct, forward_matrix with the measured readout) and qpt.analysis (summarize).

Each npz (one QPT run, written by the acquisition) holds p00 (circuits), ref_p00 (identity reference = SPAM
map), readout (2 x 2: Fg, Fe per qubit from that run's RO cal), shots, tuid, null [, post_null]. The pooled fit uses the stack of
each run's readout in the forward model (exact for pooled data; rule: RO cal before every run, analysis readout-aware, pooled).
Per fit: F_pro to the gate's own closest unitary (SPAM-corrected), average gate F, F_ref of the identity reference, F vs iSWAP and
vs U(pi/2, 0, 0, phi_ZZ) with phi_ZZ fitted (paper Eq. 15), angles; --raw adds the readout-aware fit without SPAM correction.

Library use:
    from qqea.tomography.qpt import driver as qd
    runs = qd.load_runs(r"...\\process_tomography\\fgx_qpt_1117", "qptfgx_*_D_run*.npz", shots=3000)
    out = qd.analyze(runs)                 # {"pooled": {...}, "run 1": {...}, ..., "meta": {...}}
CLI:
    python -m qqea.tomography.qpt.driver --dir <npz folder> [--pattern "qptfgx_*_D_run*.npz"] [--shots 3000] [--raw] [--no-per-run] [--out file.json]
    Output: --out, default <dir>/qpt_an_<pattern stem>_<shots>.json next to the data.
"""
import argparse
import glob
import json
import os
import re

import numpy as np

from . import analysis as qa
from ..process import proc_fid_to_unitary

U_iswap_zz = qa.U_iswap_zz


def load_runs(directory, pattern="*.npz", shots=None, verbose=True):
    """npz runs in a folder, sorted by name; shots: keep only runs with this many shots per setting (needed when they differ)."""
    files = sorted(glob.glob(os.path.join(directory, pattern)))
    if not files:
        raise FileNotFoundError("no %s in %s" % (pattern, directory))
    runs = []
    for f in files:
        z = np.load(f, allow_pickle=True)
        r = {k: z[k] for k in z.files}; r["file"] = os.path.basename(f)
        runs.append(r)
    if shots is not None:
        runs = [r for r in runs if int(r["shots"]) == int(shots)]
        if not runs:
            raise ValueError("no run with %d shots" % shots)
    elif len({int(r["shots"]) for r in runs}) > 1:
        raise ValueError("runs with different shot numbers %s: pass shots=" % sorted({int(r["shots"]) for r in runs}))
    if verbose:
        print("%d runs x %d shots/setting from %s" % (len(runs), int(runs[0]["shots"]), directory.replace("\\", "/")))
        for r in runs:
            print("  %s %s | readout Q1 Fg %.3f Fe %.3f Q2 Fg %.3f Fe %.3f | null %s | post %s" % (
                r["file"], str(r.get("tuid", ""))[:15], *np.asarray(r["readout"]).ravel(), str(r.get("null")), str(r.get("post_null", "-"))))
    return runs


def fit_one(p00, ref, n_shots, readout, raw=False):
    """One readout-aware reconstruction -> (summary dict, reconstruction)."""
    rec = qa.reconstruct(p00, ref, n_shots, raw=True, forward=qa.forward_matrix(readout))
    s = qa.summarize(rec); ang = s["angles_deg"]
    r = dict(F_pro=float(s["F_corr"]), F_avg=float(qa.avg_gate_fidelity(s["F_corr"])), F_ref=float(s["F_ref"]),
             F_iswap=float(proc_fid_to_unitary(rec["corr"], qa.U_ISWAP)), F_zz=float(proc_fid_to_unitary(rec["corr"], U_iswap_zz(ang.get("phi_zz", 0.0)))),
             angles={k: float(v) for k, v in ang.items()})
    if raw:
        U_raw = qa.closest_unitary(rec["raw"])[0]
        r["raw"] = dict(F_pro=float(proc_fid_to_unitary(rec["raw"], U_raw)),
                        angles={k: float(np.degrees(v)) for k, v in qa.extract_angles(qa.as_unitary(U_raw), phi_p=0.0).items()})
    return r, rec


def _print(label, r):
    print("%-8s F_pro %.4f (avg gate %.4f) | F_ref %.4f | F vs iSWAP %.4f | F vs U(pi/2,0,0,phi_ZZ) %.4f | angles %s" % (
        label, r["F_pro"], r["F_avg"], r["F_ref"], r["F_iswap"], r["F_zz"], {k: round(v, 2) for k, v in r["angles"].items()}), flush=True)
    if "raw" in r:
        print("%-8s   raw (readout-aware, no SPAM corr.): F_pro %.4f | angles %s" % ("", r["raw"]["F_pro"], {k: round(v, 2) for k, v in r["raw"]["angles"].items()}))


def analyze(runs, per_run=True, raw=False, verbose=True):
    P = np.array([r["p00"] for r in runs]); Rf = np.array([r["ref_p00"] for r in runs]); RO = np.array([r["readout"] for r in runs])
    shots = int(runs[0]["shots"])
    out = {}
    out["pooled"], _ = fit_one(P.mean(0), Rf.mean(0), shots * len(runs), RO, raw)
    if verbose:
        _print("pooled", out["pooled"])
    if per_run and len(runs) > 1:
        for i in range(len(runs)):
            out["run %d" % (i + 1)], _ = fit_one(P[i], Rf[i], shots, RO[i], raw)
            if verbose:
                _print("run %d" % (i + 1), out["run %d" % (i + 1)])
    out["meta"] = {"files": [r["file"] for r in runs], "tuids": [str(r.get("tuid", "")) for r in runs], "shots": shots}
    return out


def default_out(directory, pattern, shots):
    stem = re.sub(r"[^A-Za-z0-9]+", "_", pattern.replace(".npz", "")).strip("_") or "all"
    return os.path.join(directory, "qpt_an_%s_%s.json" % (stem, shots if shots is not None else "all"))


def _cli(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", required=True, help="folder with the npz runs")
    p.add_argument("--pattern", default="*.npz")
    p.add_argument("--shots", type=int, default=None, help="pool only runs with this many shots per setting")
    p.add_argument("--raw", action="store_true", help="also the readout-aware fit without SPAM correction")
    p.add_argument("--no-per-run", action="store_true")
    p.add_argument("--out", default=None, help="json path (default: next to the data)")
    a = p.parse_args(argv)
    runs = load_runs(a.dir, a.pattern, a.shots)
    out = analyze(runs, per_run=not a.no_per_run, raw=a.raw)
    path = a.out or default_out(a.dir, a.pattern, a.shots)
    json.dump(out, open(path, "w"), indent=1)
    print("written", path.replace("\\", "/"))


if __name__ == "__main__":
    _cli()
