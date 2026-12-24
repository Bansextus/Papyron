"""Closed, canonical protocol for the Paris 4 pilot."""

import hashlib, json
from pathlib import Path
from papyron.inference.partitions import unit
from papyron.datasets.paris import REGION

CAMPAIGN = "paris4-cpu-v3"
REGIONS = [REGION, "9568:9760,4096:4288,4096:4288"]
CAT = Path(__file__).resolve().parent / "reference"


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def fingerprint(obj):
    return hashlib.sha256(encode(obj).encode()).hexdigest()


def build(i):
    if type(i) != int or i not in (0, 1):
        raise ValueError("Unknown partition")
    inputs = [json.loads((CAT / f"{n}.json").read_text()) for n in "ab"]
    crop = json.loads((CAT / "work-0.json").read_text())["crop_sha256"]
    w = unit(i, inputs, crop, "cpu")
    w.update(
        protocol="papyron.work/3",
        campaign=CAMPAIGN,
        id=f"{CAMPAIGN}-{i}",
        region=REGIONS[i],
        input_store="scan.npy",
        input_sha256=inputs[i]["scan_sha256"],
        chunks=inputs[i]["chunks"],
        native_conv3d=False,
        execution="slab64MiB",
        resources={"ram_mib": 4608, "disk_mib": 1024},
        dependencies={"torch": "2.14.1", "dynamic-network-architectures": "0.4.5"},
        provenance=[
            "work",
            "input_sha256",
            "model_files",
            "logits_sha256",
            "coordinates",
            "device",
        ],
        artifacts=["logits.npy", "result.json"],
    )
    return w


APPROVED = (
    "dc6f65cfa6081a5066e327c2b4967d202a3ee392db5109388306691779ab84dc",
    "49531e25e2ea3692e1cf8cadc55a3d2a454cea067e2ca7b283c88a1fdca08c64",
)


def validate(w):
    try:
        expected = build(w["partition"]["part_id"])
    except (KeyError, TypeError) as exc:
        raise ValueError("Missing partition") from exc
    if (
        encode(w) != encode(expected)
        or fingerprint(w) != APPROVED[w["partition"]["part_id"]]
    ):
        raise ValueError("Work unit differs from the approved version 3 campaign")
    return w


def read(path):
    def unique(pairs):
        d = dict(pairs)
        if len(d) != len(pairs):
            raise ValueError("Duplicate JSON field")
        return d

    raw = Path(path).read_bytes()
    if len(raw) > 65536:
        raise ValueError("Oversized manifest")
    return json.loads(raw, object_pairs_hook=unique)


def migrate(w):
    if w.get("protocol") == "papyron.work/2.1":
        i = w["partition"]["part_id"]
        new = build(i)
        if encode(w) != encode(read(CAT / f"work-{i}.json")):
            raise ValueError("Unknown legacy manifest")
        return new
    return validate(w)
