"""Verified acquisition and immutable outputs."""

import hashlib, os, shutil, time, json
from pathlib import Path
from urllib.request import urlopen
import fasteners
import numpy as np
from papyron.datasets.paris import bounds, read_object
from papyron.inference.recto import digest, MODEL, REV, HASHES

ROOT = Path(".papyron")
CACHE = ROOT / "cache"


def total(root):
    size = 0
    for p in root.rglob("*"):
        try:
            if p.is_file() and not p.is_symlink():
                size += p.stat().st_size
        except FileNotFoundError:
            continue
    return size


def acquire(key, source, metrics):
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / key
    with fasteners.InterProcessLock(str(CACHE / (key + ".lock"))):
        if path.is_file() and digest(path) == key:
            metrics["hits"] += 1
            return path
        tmp = path.with_suffix(".partial")
        try:
            source(tmp)
            t = time.perf_counter()
            actual = digest(tmp)
            if tmp.stat().st_size > 100000000:
                metrics["checkpoint_verification_s"] = time.perf_counter() - t
            if actual != key:
                raise ValueError("Source checksum mismatch")
            metrics["download_bytes"] += tmp.stat().st_size
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    return path


def models(metrics):
    directory = CACHE / "models"
    directory.mkdir(parents=True, exist_ok=True)
    for name, key in HASHES.items():
        dest = directory / name
        original = Path("models") / name
        if dest.exists() and digest(dest) == key:
            metrics["hits"] += 1
            continue
        if original.is_file() and digest(original) == key:
            metrics["hits"] += 1
            source = original
        else:

            def download(tmp):
                with (
                    urlopen(
                        f"https://huggingface.co/{MODEL}/resolve/{REV}/{name}",
                        timeout=120,
                    ) as r,
                    tmp.open("wb") as f,
                ):
                    shutil.copyfileobj(r, f)

            source = acquire(key, download, metrics)
        with fasteners.InterProcessLock(str(CACHE / "model.lock")):
            tmp = dest.with_suffix(".partial")
            tmp.unlink(missing_ok=True)
            try:
                os.link(source, tmp)
            except OSError:
                shutil.copyfile(source, tmp)
            tmp.replace(dest)
    return directory


def scan(w, metrics):
    key = w["input_sha256"]
    region = w["region"]
    for path in [CACHE / key, Path("data/scan.npy"), *Path("data").glob("*/scan.npy")]:
        if path.is_file():
            try:
                x = np.load(path, allow_pickle=False)
            except (ValueError, EOFError, OSError):
                continue
            if (
                x.shape == (192,) * 3
                and x.dtype == np.uint8
                and hashlib.sha256(x.tobytes()).hexdigest() == key
            ):
                metrics["hits"] += 1
                return x
    from papyron.datasets.paris import check_metadata

    t = time.perf_counter()
    meta = []
    for name in (".zattrs", "2/.zarray"):
        payload, _ = read_object(name, 65536)
        metrics["download_bytes"] += len(payload)
        meta.append(json.loads(payload))
    check_metadata(*meta)
    metrics["metadata_s"] = time.perf_counter() - t
    pairs = bounds(region, (18946, 8174, 8174))
    x = np.zeros((192,) * 3, dtype=np.uint8)
    for name, meta in w["chunks"].items():
        block = acquire(
            meta["sha256"],
            lambda p: p.write_bytes(read_object(name, 128**3)[0]),
            metrics,
        )
        src, dst = [], []
        for (a, b), i in zip(pairs, map(int, name.split("/")[1:])):
            start = i * 128
            lo, hi = max(a, start), min(b, start + 128)
            src.append(slice(lo - start, hi - start))
            dst.append(slice(lo - a, hi - a))
        x[tuple(dst)] = np.fromfile(block, dtype=np.uint8).reshape((128,) * 3)[
            tuple(src)
        ]
    if hashlib.sha256(x.tobytes()).hexdigest() != key:
        raise ValueError("Invalid assembled scan")
    with fasteners.InterProcessLock(str(CACHE / (key + ".lock"))):
        tmp = CACHE / (key + ".partial")
        with tmp.open("wb") as f:
            np.save(f, x)
        tmp.replace(CACHE / key)
    return x
