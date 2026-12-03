"""Offline quantum device for the schedule tests.

The device fixture is a trimmed quantify dataset snapshot of a lab device (two transmons, the iSWAP edge, the Qblox
hardware compilation config). Schedules compile all the way to Q1ASM with it; no instrument is contacted. Device
parameters are not kept in this repository: the file lives with the device and is found
through ``QQEA_DEVICE_SNAPSHOT`` (no default: device files are not named in this package). Without it the schedule
tests are skipped.
"""

from __future__ import annotations

import json
import math
import os
import types
from pathlib import Path

import pytest

FIXTURE = Path(os.environ["QQEA_DEVICE_SNAPSHOT"]) if os.environ.get("QQEA_DEVICE_SNAPSHOT") else None
EDGE_PARAMS = ("pulse_frequency", "pulse_amp", "pulse_duration", "ac_stark_phase_q1", "ac_stark_phase_q2")


def build_device(name: str = "qd_offline"):
    """QuantumDevice with the fixture's elements, iSWAP edge and hardware config. Returns (device, [elements], edge)."""
    from qcodes.instrument import Instrument, find_or_create_instrument
    from quantify_scheduler import QuantumDevice
    from quantify_scheduler.device_under_test.transmon_element import BasicTransmonElement

    from qqea.schedules.edges import CompositeiSWAPEdge

    if FIXTURE is None or not FIXTURE.exists():
        pytest.skip(f"device snapshot not available ({FIXTURE}); set QQEA_DEVICE_SNAPSHOT")
    fx = json.loads(FIXTURE.read_text())
    qd = find_or_create_instrument(QuantumDevice, recreate=True, name=name)
    elements = []
    for el_name, subs in fx["elements"].items():
        q = find_or_create_instrument(BasicTransmonElement, recreate=True, name=el_name)
        for sub, params in subs.items():
            if sub == "ports":
                continue
            for par, value in params.items():
                if isinstance(value, list) or (isinstance(value, float) and math.isnan(value)):
                    continue
                getattr(getattr(q, sub), par)(value)
        qd.add_element(q)
        elements.append(q)
    e = fx["edge"]
    if Instrument.exist(e["name"]):
        Instrument.find_instrument(e["name"]).close()
    edge = CompositeiSWAPEdge(parent_element_name=e["parent"], child_element_name=e["child"],
                              iswap={k: v for k, v in e["iswap"].items() if k in EDGE_PARAMS})
    qd.add_edge(edge)
    qd.hardware_config(fx["hardware_config"])
    qd.cfg_sched_repetitions(fx["quantum_device"]["cfg_sched_repetitions"])
    qd.keep_original_schedule(fx["quantum_device"]["keep_original_schedule"])
    return qd, elements, edge


@pytest.fixture(scope="module")
def device():
    """(quantum_device, qubit1, qubit2, edge) built from the fixture; closed after the test module."""
    qd, (q1, q2), edge = build_device()
    yield types.SimpleNamespace(qd=qd, q1=q1, q2=q2, edge=edge)
    for inst in (edge, q1, q2, qd):
        try:
            inst.close()
        except Exception:  # noqa: BLE001 - already closed by another test's close_all()
            pass


@pytest.fixture(autouse=True)
def _reset_settings():
    """Every test starts and ends with the default knobs."""
    from qqea.schedules import settings

    settings.reset()
    yield
    settings.reset()
