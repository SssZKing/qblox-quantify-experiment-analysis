"""Tomography designs as explicit rotation sets, for the process-tomography builders.

The legacy builders pick their preparation and measurement rotations through two-qubit Clifford indices (the 36 x 36
"cardinal" set of qua-libs / Maurya et al., read out as P(00)). A :class:`TomoDesign` instead lists, per qubit, the
rotations ``Rxy(theta, phi)`` (degrees; ``Rxy(theta, phi) = exp(-i theta/2 (cos phi X + sin phi Y))``, quantify's
``Rxy``) used to prepare from ``|0>`` and to rotate before the Z readout. It allows designs that are not made of
Cliffords, e.g. the tetrahedral (SIC) preparation ``|0>, Rxy(109.47, 0 / 120 / 240)|0>``.

Why these presets (known-truth simulation at equal total shots with realistic readout, thermal-preparation and pulse
errors): tetrahedral preparation x the 3 Pauli bases, all four outcomes, readout flips cycled over runs and an
interleaved identity reference estimate F_avg more accurately with 144 + 144 circuits per run than the 36 x 36 P(00)
design with 1296 + 1296. Any P(00)-only minimal set is poorly conditioned; one-sided {0, 1, +, +i} preparation is
biased by pulse errors.

Readout flip: per qubit the measurement set ``pauli3`` = {I, Y90, mX90} is replaced by ``pauli3_flip`` = {X180, mY90,
X90}, which measures the same bases with the projectors exchanged. Cycle the four (Q1, Q2) flip patterns over runs.
Analysis builds the effects from the rotations actually played (no bit un-flipping).

The design is written to the dataset as the attribute ``tomo_design`` (JSON, see :meth:`TomoDesign.record`), the
format agreed with ``qqea.tomography.qpt.design`` (v1).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

TETRA_THETA = math.degrees(math.acos(-1.0 / 3.0))     # 109.4712 deg

PRESETS: dict[str, tuple[tuple[float, float], ...]] = {
    # the legacy cardinal set, in the order of the Clifford-index builders: I, X180, Y90, mY90, mX90, X90
    "cardinal6": ((0.0, 0.0), (180.0, 0.0), (90.0, 90.0), (-90.0, 90.0), (-90.0, 0.0), (90.0, 0.0)),
    # tetrahedral (SIC) states: |0> and three states at polar angle 109.47 deg, axes 120 deg apart
    "tetra4": ((0.0, 0.0), (TETRA_THETA, 0.0), (TETRA_THETA, 120.0), (TETRA_THETA, 240.0)),
    # Pauli bases Z, X, Y (basis change before the Z readout) and the same bases with the projectors exchanged
    "pauli3": ((0.0, 0.0), (90.0, 90.0), (-90.0, 0.0)),
    "pauli3_flip": ((180.0, 0.0), (-90.0, 90.0), (90.0, 0.0)),
}


def _as_sets(spec, n_qubits):
    """A preset name, one rotation list for every qubit, or one list per qubit -> tuple of per-qubit tuples."""
    if isinstance(spec, str):
        return tuple(PRESETS[spec] for _ in range(n_qubits))
    spec = list(spec)
    if spec and isinstance(spec[0], (tuple, list)) and spec[0] and isinstance(spec[0][0], (int, float)):
        spec = [spec] * n_qubits                      # one list of (theta, phi) for all qubits
    if len(spec) != n_qubits:
        raise ValueError(f"expected {n_qubits} rotation lists, got {len(spec)}")
    return tuple(tuple((float(t), float(p)) for t, p in (PRESETS[s] if isinstance(s, str) else s)) for s in spec)


@dataclass(frozen=True)
class TomoDesign:
    """Per-qubit preparation and measurement rotation lists (qubit order = the builder's qubit order).

    Setting order is prep-major and Q1-major, as the legacy builders: experiment index
    ``e = prep_idx * n_meas_settings + meas_idx`` with ``prep_idx = ((a_1 * n_2) + a_2)`` over the per-qubit rotation
    indices (first qubit slowest), and the same for ``meas_idx``.
    """

    prep: tuple
    meas: tuple
    outcomes: str = "all"                 # "all" (both qubits' bits kept) or "00" (analysis uses P(00) only)
    flip: tuple = ()                      # per-qubit readout-flip flag of this run (informational)
    preset: str | None = None
    reference: str = "interleaved"        # "interleaved" (identity_reference=True) or "none"
    meta: dict = field(default_factory=dict, compare=False)

    @classmethod
    def from_presets(cls, prep="tetra4", meas="pauli3", n_qubits=2, flip=None, outcomes="all", reference="interleaved"):
        """``meas="pauli3"`` with ``flip=(f1, f2)`` uses ``pauli3_flip`` on the qubits with f = 1."""
        flip = tuple(int(f) for f in (flip if flip is not None else (0,) * n_qubits))
        if len(flip) != n_qubits:
            raise ValueError("flip needs one entry per qubit")
        if isinstance(meas, str) and meas == "pauli3":
            meas_sets = tuple(PRESETS["pauli3_flip" if f else "pauli3"] for f in flip)
        else:
            if any(flip):
                raise ValueError("flip applies to meas='pauli3' only; pass explicit per-qubit sets otherwise")
            meas_sets = _as_sets(meas, n_qubits)
        name = f"{prep if isinstance(prep, str) else 'custom'}x{meas if isinstance(meas, str) else 'custom'}"
        return cls(prep=_as_sets(prep, n_qubits), meas=meas_sets, outcomes=outcomes, flip=flip, preset=name,
                   reference=reference)

    @classmethod
    def legacy(cls, n_qubits=2, outcomes="00"):
        """The design the Clifford-index builders play: cardinal6 on both sides."""
        return cls(prep=_as_sets("cardinal6", n_qubits), meas=_as_sets("cardinal6", n_qubits), outcomes=outcomes,
                   flip=(0,) * n_qubits, preset="cardinal6", reference="interleaved")

    @property
    def n_qubits(self):
        return len(self.prep)

    @staticmethod
    def _count(sets):
        return math.prod(len(s) for s in sets)

    @property
    def n_prep_settings(self):
        return self._count(self.prep)

    @property
    def n_meas_settings(self):
        return self._count(self.meas)

    @property
    def n_settings(self):
        return self.n_prep_settings * self.n_meas_settings

    @staticmethod
    def _angles(sets, idx):
        out = []
        for s in reversed(sets):                       # last qubit fastest
            out.append(s[idx % len(s)])
            idx //= len(s)
        if idx:
            raise IndexError("setting index out of range")
        return tuple(reversed(out))

    def prep_angles(self, idx):
        """Per-qubit (theta, phi) of preparation setting ``idx``."""
        return self._angles(self.prep, idx)

    def meas_angles(self, idx):
        """Per-qubit (theta, phi) of measurement setting ``idx``."""
        return self._angles(self.meas, idx)

    def split(self, experiment_idx):
        """experiment index -> (prep_idx, meas_idx)."""
        return divmod(int(experiment_idx), self.n_meas_settings)

    def record(self, qubit_names, kind="qpt") -> str:
        """JSON string for the dataset attribute ``tomo_design`` (v1)."""
        if len(qubit_names) != self.n_qubits:
            raise ValueError("one qubit name per rotation list")
        rec = {
            "version": 1, "kind": kind, "qubits": list(qubit_names),
            "prep": {q: [list(r) for r in s] for q, s in zip(qubit_names, self.prep)},
            "meas": {q: [list(r) for r in s] for q, s in zip(qubit_names, self.meas)},
            "outcomes": self.outcomes,
            "flip": {q: int(f) for q, f in zip(qubit_names, self.flip or (0,) * self.n_qubits)},
            "order": "prep_major", "reference": self.reference, "preset": self.preset,
        }
        return json.dumps(rec)

    @classmethod
    def from_record(cls, rec):
        rec = json.loads(rec) if isinstance(rec, str) else rec
        if rec.get("version") != 1:
            raise ValueError(f"unsupported tomo_design version {rec.get('version')}")
        qs = rec["qubits"]
        return cls(prep=tuple(tuple(tuple(r) for r in rec["prep"][q]) for q in qs),
                   meas=tuple(tuple(tuple(r) for r in rec["meas"][q]) for q in qs), outcomes=rec["outcomes"],
                   flip=tuple(rec["flip"][q] for q in qs), preset=rec.get("preset"), reference=rec["reference"])
