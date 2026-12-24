"""Rebuild the compact reference from the preserved P3 official result."""

from pathlib import Path
import numpy as np
import zarr
from papyron_core.portable import assess
from papyron_core.workunits import CAT

root = Path("outputs/p3/reference")
x = zarr.open(str(root / "final.zarr"), mode="r")[0]
raw = zarr.open(str(root / "parts/logits_part_0.zarr"), mode="r")
result = assess(x, raw)
if not result["final_identical"] or not result["patch_logits_identical"]:
    raise ValueError("Reference mismatch")
np.savez_compressed(CAT / "prediction.npz", prediction=x)
