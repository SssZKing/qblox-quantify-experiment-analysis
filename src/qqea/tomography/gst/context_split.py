"""Where the extra error of the first iSWAP of a run sits: first-vs-later error and the neighbour split.

split = "first-later" (context fit of qqea.tomography.gst.analysis): E = G_first . G_later^-1 in the stdgaugeopt gauge; Pauli-twirled probabilities
    of E from its PTM diagonal, its eigenvalues (gauge-invariant), off-diagonal norm (coherent part).
split = "pre" | "post": the first pulse of every iSWAP run is labelled by its neighbour on one side (pre: the layer just before the
    run, post: the layer just after it): GiswA (Q1 = qubit 0 pulsed), GiswB (Q2 pulsed), GiswI (Gi or circuit edge); later pulses
    Gisw2. Per label: eigenvalue non-unitary F and the Pauli probabilities of E = G_label . G_later^-1. In the padded design every
    neighbour is Gi, so the split is trivial there. Post-labelled fits are less well identified than pre.

Library use:
    from qqea.tomography.gst import analysis as ga, context_split as cs
    cs.analyze(tuid, -45, split="pre")             # or cs.first_vs_later(est_ctx) / cs.neighbour_fit(S, counts, "pre")
CLI:
    python -m qqea.tomography.gst.context_split <tuid> --phi-zz -45 --split first-later|pre|post [--pad] [--gst-dir D] [--datadir D] [--out-dir D]
    Output: <out-dir>/gst_split_<tuid[:15]>_<split>_zz<phi>[_pad].json (default out-dir: <gst-dir>/context_fits).
"""
import argparse
import itertools
import json
import os
import time

import numpy as np

from . import analysis as ga

pygsti, rp, Label, ISW, ISW2 = ga.pygsti, ga.rp, ga.Label, ga.ISW, ga.ISW2
NEIGHBOUR_LABELS = {k: Label(n, (0, 1)) for k, n in (("A", "GiswA"), ("B", "GiswB"), ("I", "GiswI"))}
NEIGHBOUR_NAMES = {"A": "Q1 pulsed", "B": "Q2 pulsed", "I": "idle/edge"}
PAULI = ["".join(p) for p in itertools.product("IXYZ", repeat=2)]    # pp basis order of the 2-qubit model (II, IX, ..., ZZ)
_anti = lambda a, b: sum(1 for x, y in zip(a, b) if x != "I" and y != "I" and x != y) % 2
_H = np.array([[(-1) ** _anti(P, Q) for Q in PAULI] for P in PAULI], float)


def pauli_probs(E):
    """Pauli probabilities of the Pauli twirl of the PTM E (from its diagonal)."""
    return _H.T @ np.diag(E) / 16


def extra_error(G, G_ref):
    """E = G . G_ref^-1 and its summary: Pauli probabilities, infidelity 1 - p_II, eigenvalues, off-diagonal norm."""
    E = G @ np.linalg.inv(G_ref)
    p, ev = pauli_probs(E), np.linalg.eigvals(E)
    return E, {"pauli_probs": {l: float(x) for l, x in zip(PAULI, p)}, "ptm_diag": {l: float(x) for l, x in zip(PAULI, np.diag(E))},
               "infidelity_extra": float(1 - p[0]), "eig_abs": sorted(float(abs(x)) for x in ev),
               "eig_phase_deg": sorted(float(np.degrees(np.angle(x))) for x in ev), "offdiag_norm": float(np.linalg.norm(E - np.diag(np.diag(E))))}


def first_vs_later(est):
    """Extra error of the first pulse of a run, from a CONTEXT-fit estimate (Giswap = first, Gisw2 = later)."""
    m, t = est.models["stdgaugeopt"], est.models["target"]
    _, out = extra_error(np.real(m.operations[ISW].to_dense()), np.real(m.operations[ISW2].to_dense()))
    for nm, l in (("first", ISW), ("later", ISW2)):
        out[nm + "_nonunitary_F"] = 1 - float(rp.eigenvalue_nonunitary_avg_gate_infidelity(m.operations[l], t.operations[l], m.basis))
    out["basis"] = str(m.basis).split(":")[0]
    return out


def _neighbour_class(l):
    if l is None or l.name == "Gi":
        return "I"
    return "A" if tuple(l.sslbls) == (0,) else "B"


def neighbour_relabel(side):
    assert side in ("pre", "post"), side

    def relabel(c):
        lay = list(c.layertup); out = list(lay); n = len(lay); i = 0
        while i < n:
            if lay[i] == ISW:
                j = i
                while j < n and lay[j] == ISW:
                    j += 1
                nb = (lay[i - 1] if i > 0 else None) if side == "pre" else (lay[j] if j < n else None)
                out[i] = NEIGHBOUR_LABELS[_neighbour_class(nb)]
                for q in range(i + 1, j):
                    out[q] = ISW2
                i = j
            else:
                i += 1
        return pygsti.circuits.Circuit(out, line_labels=(0, 1))
    return relabel


def neighbour_fit(S, counts, side):
    """Fit with the first pulse split by its neighbour on one side -> summary dict."""
    relabel = neighbour_relabel(side)
    used = {}
    for c in S.lists[-1]:
        for l in relabel(c).layertup:
            if l.name.startswith("Gisw"):
                used[l.name] = used.get(l.name, 0) + 1
    est, ds, L = ga.run_fit(S, counts, relabel=relabel, new_labels=list(NEIGHBOUR_LABELS.values()) + [ISW2], drop_iswap=True)
    m, t = est.models["stdgaugeopt"], est.models["target"]
    tt, dof = ga.goodness(m, ds, L[-1])
    G2 = np.real(m.operations[ISW2].to_dense())
    out = {"side": side, "counts": used, "N_sigma": float((tt.sum() - dof) / np.sqrt(2 * dof)),
           "later_nonunitary_F": 1 - float(rp.eigenvalue_nonunitary_avg_gate_infidelity(m.operations[ISW2], t.operations[ISW2], m.basis))}
    for k, L3 in NEIGHBOUR_LABELS.items():
        if L3.name not in used:                    # label never occurs (e.g. padded design): its gate stays at the target
            continue
        _, e = extra_error(np.real(m.operations[L3].to_dense()), G2)
        out[k] = {"nonunitary_F": 1 - float(rp.eigenvalue_nonunitary_avg_gate_infidelity(m.operations[L3], t.operations[L3], m.basis)),
                  "extra_infid": e["infidelity_extra"], "pauli": e["pauli_probs"]}
    return out


def analyze(tuid, phi_zz, split="first-later", pad=False, design=ga.DESIGN, gst_dir=ga.GST_DIR, datadir=ga.DATA_DIR, out_dir=None, verbose=True,
            allow_incomplete=False):
    phi_zz, phi_src = ga.resolve_phi_zz(tuid, phi_zz, gst_dir=gst_dir, datadir=datadir)
    if verbose and phi_src != "given":
        print("target phi_zz %.2f deg from %s" % (phi_zz, phi_src), flush=True)
    dc = ga.require_complete_design(phi_zz, design, gst_dir, pad, True, allow_incomplete, verbose)
    S = ga.setup(phi_zz, design=design, gst_dir=gst_dir, pad=pad)
    t0 = time.time()
    counts = ga.load_counts(S, [tuid], datadir)
    if split == "first-later":
        out = first_vs_later(ga.fit_estimate(S, [tuid], True, counts=counts)[0])
        if verbose:
            print("first non-unitary F %.4f | later %.4f | extra error of the first pulse: process infidelity %.4f" % (
                out["first_nonunitary_F"], out["later_nonunitary_F"], out["infidelity_extra"]))
            print("Pauli probabilities (sorted):", ", ".join("%s %.4f" % kv for kv in sorted(out["pauli_probs"].items(), key=lambda kv: -kv[1]) if kv[0] != "II"))
            print("|eigenvalues|:", [round(x, 4) for x in out["eig_abs"]], "| eigenphases (deg):", [round(x, 2) for x in out["eig_phase_deg"]])
            print("off-diagonal norm of E (coherent part): %.4f" % out["offdiag_norm"])
    elif split in ("pre", "post"):
        out = neighbour_fit(S, counts, split)
        if verbose:
            print("label counts in the last L list:", out["counts"], "| N_sigma %.1f" % out["N_sigma"])
            print("later pulses: non-unitary F %.4f" % out["later_nonunitary_F"])
            for k in NEIGHBOUR_LABELS:
                if k in out:
                    top = sorted(((l, v) for l, v in out[k]["pauli"].items() if l != "II"), key=lambda kv: -kv[1])[:5]
                    print("%s neighbour %s (%s): first-pulse non-unitary F %.4f | extra error infid %.4f | top Pauli %s" % (
                        split, k, NEIGHBOUR_NAMES[k], out[k]["nonunitary_F"], out[k]["extra_infid"], ", ".join("%s %.4f" % kv for kv in top)))
    else:
        raise ValueError("split must be first-later, pre or post")
    out.update(tuid=tuid, split=split, phi_zz=S.phi_zz, phi_zz_source=phi_src, padded=S.pad, design_check={k: dc[k] for k in ("ok", "warnings")})
    if verbose:
        print("(%.0f s)" % (time.time() - t0), flush=True)
    if out_dir is not False:
        od = out_dir or os.path.join(ga._g(gst_dir), "context_fits")
        os.makedirs(od, exist_ok=True)
        path = os.path.join(od, "gst_split_%s_%s_zz%.0f%s.json" % (tuid[:15], split, S.phi_zz, "_pad" if S.pad else ""))
        json.dump(out, open(path, "w"), indent=1, default=float)
        if verbose:
            print("written", path.replace("\\", "/"))
    return out


def _cli(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("tuid")
    p.add_argument("--phi-zz", type=ga._phi_arg, required=True, help="deg, or edge / model / auto (gst_analysis.resolve_phi_zz)")
    p.add_argument("--split", choices=("first-later", "pre", "post"), default="first-later")
    p.add_argument("--pad", action="store_true")
    p.add_argument("--allow-incomplete", action="store_true", help="fit even if the design check fails (warns)")
    p.add_argument("--design", default=None)
    p.add_argument("--device", default=None, help="device.yaml (gst_analysis.configure_from_device)")
    p.add_argument("--gst-dir", default=None)
    p.add_argument("--datadir", default=None)
    p.add_argument("--out-dir", default=None)
    a = p.parse_args(argv)
    if a.device:
        ga.configure_from_device(a.device)
    analyze(a.tuid, a.phi_zz, split=a.split, pad=a.pad, design=a.design, gst_dir=a.gst_dir, datadir=a.datadir, out_dir=a.out_dir,
            allow_incomplete=a.allow_incomplete)


if __name__ == "__main__":
    _cli()
