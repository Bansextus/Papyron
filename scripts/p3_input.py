"""Prepare an independent, hash-checked CPU reference crop from the P2 caches."""

import hashlib
from pathlib import Path
import zarr
import numpy as np
from papyron_core.workunits import build, validate
from papyron_core.storage import scan, ROOT
from papyron.inference.recto import verify_model

ROOT.mkdir(mode=0o700, exist_ok=True)
verify_model(Path("models"))
jobs = [validate(build(i)) for i in (0, 1)]
a, b = [scan(w, dict(hits=0, download_bytes=0)) for w in jobs]
crop = np.concatenate([a, b[96:]])
if (
    not np.array_equal(a[96:], b[:96])
    or hashlib.sha256(crop.tobytes()).hexdigest() != jobs[0]["crop_sha256"]
):
    raise ValueError("Reference context failed verification")
path = Path("outputs/p3/reference/input.zarr")
path.parent.mkdir(exist_ok=True, parents=True)
if not path.exists():
    zarr.open(str(path), mode="w-", shape=crop.shape, chunks=(64,) * 3, dtype="u1")[
        :
    ] = crop
if not np.array_equal(zarr.open(str(path), mode="r")[:], crop):
    raise ValueError("Reference Zarr does not match verified crops")
