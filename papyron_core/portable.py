"""Portable two-patch CPU reference and offline exchange."""

import hashlib
import numpy as np
from .workunits import CAT, encode, validate, read
from .execution import manifest
from papyron.diagnostics.equivalence import compare
from papyron.inference.partitions import SHAPE, PATCH, coverage, ORIGIN

REFERENCE = "54bf21915045cda8f7d5c300f97f82845e5c0af8a1fc805c9abecc7f63cb9d49"


def sha(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def blend(arrays):
    """Villa binary blend, fixed 192³ contexts, stride 96, no threshold."""
    from scipy.ndimage import gaussian_filter

    impulse = np.zeros(PATCH, np.float32)
    impulse[tuple(n // 2 for n in PATCH)] = 1
    w = gaussian_filter(impulse, tuple(n / 8 for n in PATCH), mode="constant")
    w /= w.max()
    logits = np.zeros((2, *SHAPE), np.float32)
    weights = np.zeros(SHAPE, np.float32)
    for i in range(2):
        start = i * PATCH[0] // 2
        z = slice(start, start + PATCH[0])
        logits[:, z] += arrays[i].astype(np.float32) * w
        weights[z] += w
    logits /= weights + 1e-8
    d = logits[1] - logits[0]
    other = np.exp(-np.abs(d))
    p = np.where(d >= 0, 1 / (1 + other), other / (1 + other))
    p[np.all(logits == 0, axis=0)] = 0
    return (p * 255).astype(np.uint8)


def assess(x, arrays):
    hashes = read(CAT / "hashes.json")
    return dict(
        sha256=REFERENCE,
        final_identical=sha(x) == REFERENCE,
        patch_logits_identical=[sha(a) for a in arrays] == hashes,
    )


def exchange(paths, target):
    arrays = {}
    coords = []
    records = []
    for path in paths:
        record = read(path / "result.json")
        w = validate(record["work"])
        file = path / "logits.npy"
        if manifest(w, file) != record:
            raise ValueError("Invalid partition digest or coordinates")
        coords.append(tuple(np.subtract(record["coordinates"], ORIGIN)))
        arrays[w["partition"]["part_id"]] = np.load(file, allow_pickle=False)
        records.append(record)
    counts = coverage(coords)
    ordered = [arrays[i] for i in range(2)]
    x = blend(ordered)
    target.mkdir(parents=True, exist_ok=False)
    np.save(target / "prediction.npy", x)
    result = assess(x, ordered)
    result.update(
        actual_sha256=sha(x), covered=int((counts > 0).sum()), partitions=records
    )
    ref = CAT / "prediction.npz"
    if ref.exists():
        with np.load(ref, allow_pickle=False) as data:
            y = data["prediction"]
        if sha(y) != REFERENCE:
            raise ValueError("Damaged reference")
        compare(x.astype("f4") / 255, y.astype("f4") / 255, target)
        result["differing"] = int((x != y).sum())
    (target / "comparison.json").write_text(encode(result))
    if not result["final_identical"] or not result["patch_logits_identical"]:
        raise ValueError("Scientific mismatch, see comparison.json")
    return result
