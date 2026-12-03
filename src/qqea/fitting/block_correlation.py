"""Block-correlation Ramsey: SPAM-free PTM eigenvalue magnitudes of a two-qubit idle block against block length.

The experiment replaces process tomography of an idle block by 28 short circuits per centre-to-centre spacing tau,
all read jointly per shot (outcome s = +1 for |0>, -1 for |1>):

- ``both`` (16): X90 on both qubits, then Rxy(90, a) on qubit 1 and Rxy(90, b) on qubit 2 after tau,
  a, b in {0, 90, 180, 270} deg -> the |00><11| and |01><10| coherences C+ and C- from <s1 s2>.
- ``q1`` / ``q2`` (4 + 4): one qubit X90 ... Rxy(90, p), the other in |0> -> the single-qubit coherences C1, C2.
- ``t1`` (4): X180 on none / qubit 1 / qubit 2 / both, read after tau -> population retention p1, p2 and p12.

Each record holds, per setting index (:data:`SETTINGS` order), the three moments [<s1>, <s2>, <s1 s2>].
:func:`quantities` turns one record into (C1, C2, C+, C-, p1, p2, p12). Dividing by the same quantities at a
reference spacing tau0 acquired in the same schedule removes state preparation and readout (SPAM): the ratios are
the PTM eigenvalue magnitudes of the extra idle time tau - tau0. :func:`invariant_fidelity` maps the 15 magnitudes to
the gauge-invariant non-unitary fidelity used for QPT and GST (u = mean |lambda|^2, 1 - F = 3/4 (1 - sqrt u)).

- :func:`analyze`: records of one tag -> per-tau ratios, their standard errors and 1 - F with its error.
- :func:`conditional_coherence`: single-qubit coherences conditioned on the other qubit reading |0>.
- :func:`markov_model`: the ratios from T1 and T2 echo alone; ``phases`` adds a sampled noise phase (for example a
  measured noise spectrum) to the coherences.
- :func:`load_records`: one JSON record per line, filtered by tag.

Times are in seconds. Nothing device-specific is built in: the reference spacing, the data file and the coherence
times are arguments.
"""

import json

import numpy as np

PHASES = np.radians([0.0, 90.0, 180.0, 270.0])
#: The 28 settings in acquisition-index order: (kind, a, b); a, b are phase indices into PHASES (or X180 flags for t1).
SETTINGS = ([("both", a, b) for a in range(4) for b in range(4)] + [("q1", a, None) for a in range(4)]
            + [("q2", None, b) for b in range(4)] + [("t1", x, y) for x in (0, 1) for y in (0, 1)])
NAMES = ("c1", "c2", "c+", "c-", "p1", "p2", "p12")


def _moments(rec):
    E = {int(k): v for k, v in rec.items()}
    missing = [i for i in range(len(SETTINGS)) if i not in E]
    if missing:
        raise ValueError("record lacks settings %s" % missing)
    return E


def quantities(rec):
    """(C1, C2, C+, C-, p1, p2, p12) of one record {setting index: [<s1>, <s2>, <s1 s2>]}."""
    E = _moments(rec)
    both = [(SETTINGS[i][1], SETTINGS[i][2], E[i][2]) for i in range(16)]
    cp = abs(sum(e * np.exp(-1j * (PHASES[a] + PHASES[b])) for a, b, e in both)) / 4
    cm = abs(sum(e * np.exp(-1j * (PHASES[a] - PHASES[b])) for a, b, e in both)) / 4
    c1 = abs(sum(E[16 + a][0] * np.exp(-1j * PHASES[a]) for a in range(4))) / 2
    c2 = abs(sum(E[20 + b][1] * np.exp(-1j * PHASES[b]) for b in range(4))) / 2
    t = {(SETTINGS[i][1], SETTINGS[i][2]): E[i] for i in range(24, 28)}
    p1 = ((t[(0, 0)][0] + t[(0, 1)][0]) - (t[(1, 0)][0] + t[(1, 1)][0])) / 4
    p2 = ((t[(0, 0)][1] + t[(1, 0)][1]) - (t[(0, 1)][1] + t[(1, 1)][1])) / 4
    p12 = (t[(0, 0)][2] - t[(0, 1)][2] - t[(1, 0)][2] + t[(1, 1)][2]) / 4
    return np.array([c1, c2, cp, cm, p1, p2, p12])


def conditional_coherence(rec):
    """(C1, C2), each conditioned on the OTHER qubit reading |0> at the end: <s1 | s2 = +1> = (E1 + E12) / (1 + E2).
    Removes the mixture of static ZZ with the other qubit's resting excited population."""
    E = _moments(rec)
    m1 = [(E[16 + a][0] + E[16 + a][2]) / (1 + E[16 + a][1]) for a in range(4)]
    m2 = [(E[20 + b][1] + E[20 + b][2]) / (1 + E[20 + b][0]) for b in range(4)]
    return np.array([abs(sum(m * np.exp(-1j * PHASES[a]) for a, m in enumerate(m1))) / 2,
                     abs(sum(m * np.exp(-1j * PHASES[b]) for b, m in enumerate(m2))) / 2])


def eigenvalue_magnitudes(r):
    """The 15 non-trivial PTM eigenvalue magnitudes of the block from (c1, c2, c+, c-, p1, p2, p12):
    XI, YI c1 | IX, IY c2 | ZI p1 | IZ p2 | ZZ p12 | XX-block c+, c+, c-, c- | XZ, YZ c1 p2 | ZX, ZY p1 c2."""
    c1, c2, cp, cm, p1, p2, p12 = r
    return np.array([c1, c1, c2, c2, p1, p2, p12, cp, cp, cm, cm, c1 * p2, c1 * p2, p1 * c2, p1 * c2])


def invariant_fidelity(r):
    """Gauge-invariant non-unitary average fidelity of the block: 1 - 3/4 (1 - sqrt(mean |lambda|^2))."""
    u = np.mean(np.square(eigenvalue_magnitudes(r)))
    return 1 - 0.75 * (1 - np.sqrt(u))


def load_records(path, tag=None):
    """Records (one JSON object per line with keys tau, batch, res, ...) of one tag, or all when tag is None."""
    with open(path) as fh:
        R = [json.loads(line) for line in fh if line.strip()]
    return [r for r in R if tag is None or r.get("tag") == tag]


def _key(tau, resolution):
    return int(round(tau / resolution))


def analyze(records, tau0=None, resolution=1e-9, tol=4e-9):
    """Per-tau SPAM-free ratios of one tag.

    records: dicts with ``tau`` (s), ``batch`` (schedule id: every batch carries its own tau0 point) and ``res``.
    tau0: reference spacing (s); default the smallest tau. Each record is divided by the tau0 point of its own batch
    (SPAM drift between schedules), then by the mean tau0 value.
    Returns a list of dicts sorted by tau: tau, T = tau - tau0, rounds, ratio (7,), sem (7,), infidelity (1 - F of the
    mean ratios), err (standard error of 1 - F over the rounds), conditional (C1, C2 | other qubit 0) and its sem;
    and the reference quantities at tau0 under key ``reference`` of the first row.
    """
    if not records:
        raise ValueError("no records")
    keys = sorted({_key(r["tau"], resolution) for r in records})
    k0 = min(keys) if tau0 is None else min(keys, key=lambda k: abs(k * resolution - tau0))
    if tau0 is not None and abs(k0 * resolution - tau0) > tol:
        raise ValueError("no tau0 = %.0f ns point in the records" % (tau0 * 1e9))
    ref_b = {r["batch"]: quantities(r["res"]) for r in records if _key(r["tau"], resolution) == k0}
    cref_b = {r["batch"]: conditional_coherence(r["res"]) for r in records if _key(r["tau"], resolution) == k0}
    ref = np.mean(list(ref_b.values()), 0)
    rows = []
    for k in keys:
        sel = [r for r in records if _key(r["tau"], resolution) == k and r["batch"] in ref_b]
        q = np.array([quantities(r["res"]) / ref_b[r["batch"]] for r in sel])
        cc = np.array([conditional_coherence(r["res"]) / cref_b[r["batch"]] for r in sel])
        n = len(q)
        sem = q.std(0, ddof=1) / np.sqrt(n) if n > 1 else np.full(7, np.nan)
        F = [invariant_fidelity(x) for x in q]
        rows.append(dict(tau=k * resolution, T=(k - k0) * resolution, rounds=n, ratio=q.mean(0), sem=sem,
                         infidelity=1 - invariant_fidelity(q.mean(0)),
                         err=float(np.std(F, ddof=1) / np.sqrt(n)) if n > 1 else float("nan"),
                         conditional=cc.mean(0), conditional_sem=cc.std(0, ddof=1) / np.sqrt(n) if n > 1 else np.full(2, np.nan)))
    rows[0]["reference"] = ref
    return rows


def markov_model(taus, tau0, t1, t2e, phases=None):
    """Model ratios (7,) per tau from T1 = (T1_q1, T1_q2) and T2 echo = (T2E_q1, T2E_q2) (s), relative to tau0.

    phases: optional callable tau -> (a, b), arrays of sampled noise phases (rad) of the two qubits accumulated over
    a block of spacing tau (for example from a measured noise spectrum). Their coherences enter relative to tau0,
    multiplied by the Markov T2 echo decay. Returns a list of (model ratios, noise-only ratios)."""
    out = []
    ref = None
    if phases is not None:
        a0, b0 = phases(tau0)
        ref = [abs(np.mean(np.exp(1j * x))) for x in (a0, b0, a0 + b0, a0 - b0)]
    for tau in taus:
        dt = tau - tau0
        m1, m2 = np.exp(-dt / t2e[0]), np.exp(-dt / t2e[1])
        p1, p2 = np.exp(-dt / t1[0]), np.exp(-dt / t1[1])
        if phases is None:
            noise = [1.0, 1.0, 1.0, 1.0]
        else:
            a, b = phases(tau)
            noise = [abs(np.mean(np.exp(1j * x))) / r for x, r in zip((a, b, a + b, a - b), ref)]
        c = [noise[0] * m1, noise[1] * m2, noise[2] * m1 * m2, noise[3] * m1 * m2]
        out.append((np.array(c + [p1, p2, p1 * p2]), np.array(noise + [1.0, 1.0, 1.0])))
    return out
