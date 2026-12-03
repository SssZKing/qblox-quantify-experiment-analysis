"""Gate set tomography: pyGSTi datasets from quantify data, the iSWAP target model, and the analysis of the iSWAP GST runs.

Modules:
    dataset        quantify GST datasets -> pyGSTi datasets (this namespace re-exports them, as the old ``gst`` module)
    model          the iSWAP_RPE two-qubit target model (build_model) and the germ sets per theta_p
    analysis       standard + context fit, design check (check_design), target conditional phase (resolve_phi_zz)
    composite      gauge-invariant numbers: k = 1 / 2 / 4 run composites, budget, population transfer
    context_split  first-vs-later extra error and the first-pulse split by neighbouring qubit

Importing this package does not import pyGSTi; the model / analysis modules do.
"""
from .dataset import (  # noqa: F401
    ds_from_dataset_txt, gst_ds_datasets_homogeneity, concat_gst_datasets, gst_ds_to_pygsti_dataset_txt, _gst_ds_counts,
)

__all__ = ["ds_from_dataset_txt", "gst_ds_datasets_homogeneity", "concat_gst_datasets", "gst_ds_to_pygsti_dataset_txt"]
