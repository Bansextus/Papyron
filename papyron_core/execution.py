"""Isolated single-attempt worker. Only the supervisor accepts results."""

import json, time, sys
import numpy as np
import torch
from .models import REGISTRY
from .state import task, connect, transition
from .workunits import validate, encode, fingerprint
from .storage import ROOT, scan, models, digest


def manifest(w, path):
    data = np.load(path, allow_pickle=False)
    if (
        data.shape != (2, 192, 192, 192)
        or data.dtype != np.float16
        or not np.isfinite(data).all()
        or not data.any()
    ):
        raise ValueError("Invalid logits")
    return dict(
        work=w,
        fingerprint=fingerprint(w),
        coordinates=w["origin_global"],
        logits_sha256=digest(path),
        dtype="float16",
        shape=list(data.shape),
    )


def verify(row):
    w = validate(json.loads(row["work"]))
    folder = ROOT / row["id"]
    result = manifest(w, folder / "logits.npy")
    if (
        encode(result) != (folder / "result.json").read_text()
        or fingerprint(result) != row["result"]
    ):
        raise ValueError("Result integrity failure")
    return result


def execute(key, attempt, threads):
    db = connect()

    def stage(name):
        with db:
            db.execute("BEGIN IMMEDIATE")
            row = task(db, key)
            if (
                row["cancel"]
                or row["attempt"] != attempt
                or row["state"] in ("CANCELLED", "INTERRUPTED", "QUEUED")
            ):
                raise InterruptedError()
            transition(db, key, name)

    w = validate(json.loads(task(db, key)["work"]))
    torch.set_num_threads(threads)
    adapter = REGISTRY[w["model"]]()
    if w["device"] not in adapter.devices:
        raise ValueError("Unsupported device")
    metrics = dict(
        hits=0, download_bytes=0, threads=threads, torch=str(torch.__version__)
    )
    stage("DOWNLOADING")
    t = time.perf_counter()
    folder = models(metrics)
    metrics["model_s"] = time.perf_counter() - t
    metrics["model_bytes"] = metrics["download_bytes"]
    x = scan(w, metrics)
    metrics["acquisition_s"] = time.perf_counter() - t
    stage("READY")
    t = time.perf_counter()
    adapter.prepare(folder)
    metrics["initialization_s"] = time.perf_counter() - t
    logits = adapter.infer(x, metrics, stage)
    stage("VALIDATING")
    start = time.perf_counter()
    tmp = ROOT / f"{key}.{attempt}.partial"
    tmp.mkdir()
    np.save(tmp / "logits.npy", logits)
    result = manifest(w, tmp / "logits.npy")
    (tmp / "result.json").write_text(encode(result))
    metrics["validation_s"] = time.perf_counter() - start
    (tmp / "metrics.json").write_text(encode(metrics))


if __name__ == "__main__":
    execute(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
