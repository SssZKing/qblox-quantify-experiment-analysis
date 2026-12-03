"""Compatibility modules: old lab import paths on top of the qqea package.

``qqea.compat.rb_utils`` replaces ``pycqed_randomized_benchmarking.utils``; see its docstring for how knob assignments
(``_gu.ACTIVE_RESET = ...``) and patches (``_gu._gst_setup = ...``) are forwarded.
"""

from __future__ import annotations

import importlib
import sys
import types

__all__ = ["install_pycqed_utils"]


def install_pycqed_utils(name: str = "pycqed_randomized_benchmarking.utils"):
    """Make ``import pycqed_randomized_benchmarking.utils`` (and its ``from ... import``) load ``qqea.compat.rb_utils``.

    Registers the compat module under ``name`` in ``sys.modules`` and as the ``utils`` attribute of the parent package.
    If the parent package cannot be imported (the old ``Python-Packages`` folder is not on ``sys.path``), a stub package
    is registered instead whose ``clifford_group`` and ``randomized_benchmarking`` submodules are the qqea copies.
    Call it before the first ``import pycqed_randomized_benchmarking.utils`` of the session; a module object imported
    earlier keeps pointing at the old code. Returns the compat module.
    """
    from qqea.compat import rb_utils

    parent_name, _, child = name.rpartition(".")
    if parent_name:
        try:
            parent = importlib.import_module(parent_name)
        except ImportError:
            from qqea.schedules.clifford import clifford_group, randomized_benchmarking

            parent = types.ModuleType(parent_name, "Stub of the old lab package, served by qqea.compat.")
            parent.__path__ = []
            sys.modules[parent_name] = parent
            for sub_name, sub in (("clifford_group", clifford_group), ("randomized_benchmarking", randomized_benchmarking)):
                sys.modules[f"{parent_name}.{sub_name}"] = sub
                setattr(parent, sub_name, sub)
        setattr(parent, child, rb_utils)
    sys.modules[name] = rb_utils
    return rb_utils
