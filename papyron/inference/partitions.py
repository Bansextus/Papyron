"""Versioned work units for the bounded Paris 4 experiment."""

from papyron.datasets.paris import BASE, DATASET
from papyron.inference.recto import HASHES, MODEL, REV

VILLA = "ecd2c46e6d4c97efb8f18b3b1e0af4cb5f66e3ce"
ORIGIN = (9472, 4096, 4096)
PATCH = (192, 192, 192)
SHAPE = (288, 192, 192)


def starts(depth, patch, stride):
    """Villa sliding window starts for a finite, self-contained input crop."""
    import math

    if not (0 < stride <= patch <= depth):
        raise ValueError("Invalid grid")
    intervals = math.ceil((depth - patch) / stride)
    return (
        [round(i * (depth - patch) / intervals) for i in range(intervals + 1)]
        if intervals
        else [0]
    )


def unit(part, manifests, crop_hash, device, native=True):
    if part not in (0, 1) or device not in ("cpu", "mps"):
        raise ValueError("Invalid part or backend")
    z = starts(SHAPE[0], PATCH[0], 96)[part]
    return dict(
        protocol="papyron.work/2.1",
        dataset=DATASET,
        source=BASE,
        dataset_revision=[m["scan_sha256"] for m in manifests],
        crop_sha256=crop_hash,
        chunks={k: v for m in manifests for k, v in m["chunks"].items()},
        level=2,
        axes="zyx",
        voxel_um=9.6,
        crop_origin=list(ORIGIN),
        crop_shape=list(SHAPE),
        origin_global=[ORIGIN[0] + z, *ORIGIN[1:]],
        context_shape=list(PATCH),
        partition=dict(num_parts=2, part_id=part),
        model=MODEL,
        model_revision=REV,
        model_files=HASHES,
        villa_revision=VILLA,
        device=device,
        tta=False,
        native_conv3d=native,
        precision="float32",
        stored_logits="float16",
        input_store="multi.zarr",
        input_dtype="uint8",
        model_source="https://huggingface.co/" + MODEL + "/tree/" + REV,
        preprocessing=dict(
            name="CTNormalization",
            clip=[44, 236],
            mean=129.09779357910156,
            std=42.188316345214844,
        ),
        aggregation=dict(
            mode="binary", weights="Villa Gaussian", sigma_scale=8, overlap=0.5
        ),
        artifacts=[f"logits_part_{part}.zarr", f"coordinates_part_{part}.zarr"],
        validation="Verify all checksums, coordinate coverage, finite two-channel logits and bitwise reconstructed output.",
    )


def validate_unit(record, manifests, crop_hash, device, native=True):
    if record != unit(
        record["partition"]["part_id"], manifests, crop_hash, device, native
    ):
        raise ValueError("Work unit differs from the pinned experiment")


def coverage(coords, shape=SHAPE, patch=PATCH):
    import numpy as np

    expected = {(z, 0, 0) for z in starts(shape[0], patch[0], patch[0] // 2)}
    coords = [tuple(c) for c in coords]
    if len(coords) != len(expected) or set(coords) != expected:
        raise ValueError("Missing, unexpected or duplicate coordinates")
    count = np.zeros(shape, dtype=np.uint8)
    for c in coords:
        count[tuple(slice(a, a + n) for a, n in zip(c, patch))] += 1
    if count.min() == 0:
        raise ValueError("Incomplete volume")
    return count
