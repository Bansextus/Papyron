"""Run in the pinned Villa environment."""

import json
from pathlib import Path
import numpy as np
from vesuvius.data.vc_dataset import VCDataset

stats = json.loads(Path("models/plans.json").read_text())[
    "foreground_intensity_properties_per_channel"
]["0"]
ds = VCDataset(
    input_path="outputs/p21/single.zarr",
    patch_size=(192,) * 3,
    return_as_type="np.float32",
    normalization_scheme="ct",
    intensity_props=stats,
)
a = np.load("data/scan.npy")
raw = np.asarray(ds.reader[:, :, :])
assert np.array_equal(raw, a)
actual = ds[0]["data"].numpy()[0]
expected = (
    np.clip(a.astype("f4"), stats["percentile_00_5"], stats["percentile_99_5"])
    - stats["mean"]
) / stats["std"]
report = {
    "raw_equal": True,
    "max_abs": float(np.max(abs(actual - expected))),
    "mean_abs": float(np.mean(abs(actual - expected))),
    "expected_range": [float(expected.min()), float(expected.max())],
    "actual_range": [float(actual.min()), float(actual.max())],
}
Path("benchmarks/p21/normalized-input.json").write_text(json.dumps(report, indent=2))
np.save("outputs/p21/villa-normalized.npy", actual)
