"""Bounded reader for the published, uncompressed Zarr v2 Paris 4 scan."""

import hashlib
import itertools
import json
import time
from pathlib import Path
from urllib.request import urlopen

import numpy as np

VOLUME = "20260411134726-2.400um-0.2m-78keV-masked.zarr"
DATASET = "PHercParis4/" + VOLUME
BASE = (
    "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHercParis4/volumes/"
    + VOLUME
)
REGION = "9472:9664,4096:4288,4096:4288"


def bounds(region, shape):
    pairs = [tuple(map(int, axis.split(":"))) for axis in region.split(",")]
    if len(pairs) != 3 or any(
        len(p) != 2 or p[0] < 0 or p[1] > n or p[1] - p[0] != 192
        for p, n in zip(pairs, shape)
    ):
        raise ValueError(
            "Expected one in-bounds 192-cubed patch in level-2 Z,Y,X coordinates"
        )
    return pairs


def read_object(key, limit):
    with urlopen(BASE + "/" + key, timeout=60) as response:
        data = response.read(limit + 1)
        if len(data) > limit:
            raise ValueError("Unexpected object size for " + key)
        return data, response.headers.get("ETag")


def check_metadata(attrs, meta):
    ms = attrs["multiscales"][0]
    ds = next(d for d in ms["datasets"] if d["path"] == "2")
    expected = {
        "chunks": [128] * 3,
        "dtype": "|u1",
        "order": "C",
        "compressor": None,
        "filters": None,
        "dimension_separator": "/",
        "zarr_format": 2,
    }
    if (
        [a["name"] for a in ms["axes"]] != ["z", "y", "x"]
        or ds["coordinateTransformations"] != [{"type": "scale", "scale": [4] * 3}]
        or any(meta[k] != v for k, v in expected.items())
    ):
        raise ValueError("Unsupported scan metadata")


def fetch(region, target):
    start = time.perf_counter()
    attrs, _ = read_object(".zattrs", 65536)
    metadata, _ = read_object("2/.zarray", 65536)
    meta = json.loads(metadata)
    check_metadata(json.loads(attrs), meta)
    pairs = bounds(region, meta["shape"])
    patch = np.empty((192,) * 3, dtype=np.uint8)
    chunks = {}
    for index in itertools.product(
        *(range(a // 128, (b - 1) // 128 + 1) for a, b in pairs)
    ):
        key = "2/" + "/".join(map(str, index))
        raw, etag = read_object(key, 128**3)
        block = np.frombuffer(raw, np.uint8).reshape((128,) * 3)
        source, dest = [], []
        for (a, b), i in zip(pairs, index):
            lo, hi = max(a, i * 128), min(b, (i + 1) * 128)
            source.append(slice(lo - i * 128, hi - i * 128))
            dest.append(slice(lo - a, hi - a))
        patch[tuple(dest)] = block[tuple(source)]
        chunks[key] = {"etag": etag, "sha256": hashlib.sha256(raw).hexdigest()}
    if patch.min() == patch.max():
        raise ValueError("Scan ROI is homogeneous")
    target.mkdir(parents=True, exist_ok=True)
    np.save(target / "scan.npy", patch)
    record = dict(
        dataset=DATASET,
        source=BASE,
        metadata=meta,
        multiscales=json.loads(attrs),
        region=region,
        level=2,
        voxel_um=9.6,
        chunks=chunks,
        scan_sha256=hashlib.sha256(patch.tobytes()).hexdigest(),
        download_seconds=time.perf_counter() - start,
        download_bytes=len(attrs) + len(metadata) + len(chunks) * 128**3,
    )
    (target / "scan.json").write_text(json.dumps(record, indent=2))
    return record


def cached_scan(region, root=Path("data")):
    """Publish a complete crop atomically, including for concurrent downloads."""
    import tempfile

    # Bounds from the selected immutable experiment manifest, rechecked against live metadata.
    bounds(region, [18946, 8174, 8174])
    key = hashlib.sha256((DATASET + "|2|" + region).encode()).hexdigest()
    folder = root / key
    # Read the original baseline cache if it matches.
    legacy = root / "scan.json"
    if legacy.is_file() and json.loads(legacy.read_text()).get("region") == region:
        folder = root
    downloaded = False
    if not folder.exists():
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as staging:
            candidate = Path(staging) / key
            fetch(region, candidate)
            try:
                candidate.rename(folder)
                downloaded = True
            except OSError:
                if not (folder / "scan.json").is_file():
                    raise
    record = json.loads((folder / "scan.json").read_text())
    check_metadata(record["multiscales"], record["metadata"])
    bounds(region, record["metadata"]["shape"])
    if (record["dataset"], record["region"], record["level"]) != (DATASET, region, 2):
        raise ValueError("Cached scan identity mismatch")
    scan = np.load(folder / "scan.npy", allow_pickle=False)
    checksum = hashlib.sha256(scan.tobytes()).hexdigest()
    if checksum != record["scan_sha256"] or (
        region == REGION
        and checksum
        != "b303c39ffd62a4e1026c6cfcbe664e7f1ed0019823750511fe3c42205fa538aa"
    ):
        raise ValueError("Scan checksum mismatch")
    return scan, record, downloaded
