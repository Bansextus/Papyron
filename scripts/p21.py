"""Run each P2.1 phase independently from the repository root."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import psutil
import zarr

from papyron.datasets.paris import REGION, cached_scan
from papyron.inference.partitions import SHAPE, PATCH, unit, validate_unit, coverage
from papyron.inference.recto import HASHES, digest
from papyron.diagnostics.equivalence import compare, from_logits

ROOT = Path(os.getenv("P21_ROOT", "outputs/p21"))
REPORT = Path(os.getenv("P21_REPORT", "benchmarks/p21"))


NATIVE = (
    os.getenv("VESUVIUS_MPS_NATIVE_CONV3D", "1" if ROOT.name == "native" else "0")
    == "1"
)


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False))


def checksum(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def prepare(device):
    ROOT.mkdir(parents=True, exist_ok=True)
    a, ma, _ = cached_scan(REGION)
    b, mb, _ = cached_scan("9568:9760,4096:4288,4096:4288")
    if not np.array_equal(a[96:], b[:96]):
        raise ValueError("Conflicting input context")
    y = np.concatenate([a, b[96:]])
    for name, arr in [("single", a), ("multi", y)]:
        path = ROOT / (name + ".zarr")
        if not path.exists():
            zarr.open(
                str(path), mode="w-", shape=arr.shape, chunks=(64,) * 3, dtype="u1"
            )[:] = arr
        if not np.array_equal(zarr.open(str(path), mode="r")[:], arr):
            raise ValueError("Existing input store does not match scan")
    for name, m in [("a", ma), ("b", mb)]:
        write(REPORT / (name + ".json"), m)
    for part in (0, 1):
        write(
            REPORT / f"work-{part}.json",
            unit(part, [ma, mb], checksum(y), device, NATIVE),
        )


def run(command, name, folder):
    folder.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    peak = 0
    env = dict(
        os.environ,
        VESUVIUS_MPS_NATIVE_CONV3D=str(int(NATIVE)),
        OMP_NUM_THREADS="4",
        VECLIB_MAXIMUM_THREADS="4",
        PYTORCH_ENABLE_MPS_FALLBACK="0",
        PYTHONUNBUFFERED="1",
    )
    with (folder / "process.log").open("w") as log:
        proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            parent = psutil.Process(proc.pid)
            while proc.poll() is None:
                try:
                    live = [parent] + parent.children(recursive=True)
                    peak = max(
                        peak, sum(p.memory_info().rss for p in live if p.is_running())
                    )
                except psutil.NoSuchProcess:
                    pass
                time.sleep(0.1)
        except BaseException:
            proc.terminate()
            proc.wait()
            raise
    write(
        folder / "timing.json",
        dict(
            command=list(map(str, command)),
            wall_seconds=time.perf_counter() - start,
            sampled_peak_tree_rss_bytes=peak,
            returncode=proc.returncode,
            phase=name,
            storage_bytes=sum(
                p.stat().st_size for p in folder.rglob("*") if p.is_file()
            ),
        ),
    )
    if proc.returncode:
        raise RuntimeError(f"See {folder}/process.log")


def predict(phase, bin_dir, device, part):
    for name, hashval in HASHES.items():
        if digest(Path("models") / name) != hashval:
            raise ValueError("Checkpoint or metadata mismatch")
    single = phase == "single"
    path = ROOT / ("single.zarr" if single else "multi.zarr")
    manifests = [json.loads((REPORT / (n + ".json")).read_text()) for n in ("a", "b")]
    scan = zarr.open(str(path), mode="r")[:]
    # Verify the actual patch bytes against the acquisition manifest.
    if checksum(scan[:192]) != manifests[0]["scan_sha256"] or (
        not single and checksum(scan[96:]) != manifests[1]["scan_sha256"]
    ):
        raise ValueError("Scientific input changed")
    if phase == "worker":
        record = json.loads((REPORT / f"work-{part}.json").read_text())
        validate_unit(record, manifests, checksum(scan), device, NATIVE)
    folder = ROOT / (
        f"worker-{part}"
        if phase == "worker"
        else phase + "-" + device + os.getenv("P21_SUFFIX", "")
    )
    cmd = [
        bin_dir / "vesuvius.predict",
        "--model_path",
        Path("models").resolve(),
        "--model_type",
        "nnunet",
        "--input_dir",
        path.resolve(),
        "--output_dir",
        (folder / "parts").resolve(),
        "--device",
        device,
        "--num_workers",
        "0",
        "--disable_tta",
        "--overlap",
        "0.5",
        "--batch_size",
        "1",
    ]
    if phase == "worker":
        cmd.extend(["--num_parts", "2", "--part_id", str(part)])
    run(cmd, phase, folder)
    if phase == "worker":
        write(folder / "work.json", record)


def parts(folder, ids):
    result = {}
    for part in ids:
        pos = np.asarray(
            zarr.open(str(folder / f"coordinates_part_{part}.zarr"), mode="r")
        )
        logits = zarr.open(str(folder / f"logits_part_{part}.zarr"), mode="r")
        if (
            pos.dtype != np.int32
            or pos.shape != (len(logits), 3)
            or logits.shape[1:] != (2, *PATCH)
            or logits.dtype != np.float16
        ):
            raise ValueError("Unexpected Villa artifact layout")
        for i, c in enumerate(pos):
            key = tuple(map(int, c))
            if key in result:
                raise ValueError("Duplicate patch")
            result[key] = logits[i]
            if not np.isfinite(result[key]).all() or not np.any(result[key]):
                raise ValueError("Invalid or missing logit payload")
    return result


def aggregate(bin_dir, device):
    single = ROOT / f"multi-{device}" / "parts"
    joined = ROOT / "assembled"
    joined.mkdir(exist_ok=True)
    for i in (0, 1):
        src = ROOT / f"worker-{i}" / "parts"
        for kind in ("logits", "coordinates"):
            p = src / f"{kind}_part_{i}.zarr"
            if (joined / p.name).exists() and (
                joined / p.name
            ).resolve() != p.resolve():
                raise ValueError("Unexpected source for worker artifacts")
            if not (joined / p.name).exists():
                (joined / p.name).symlink_to(p.resolve(), target_is_directory=True)
        expected = tuple(
            np.subtract(
                json.loads((REPORT / f"work-{i}.json").read_text())["origin_global"],
                [9472, 4096, 4096],
            )
        )
        if set(parts(src, [i])) != {expected}:
            raise ValueError("Worker coordinates do not match global work unit")
    base, split = parts(single, [0]), parts(joined, [0, 1])
    counts = coverage(base)
    coverage(split)
    identical = all(np.array_equal(base[k], split[k]) for k in base)
    write(
        REPORT / "coverage.json",
        dict(
            patch_logits_identical=identical,
            voxels=counts.size,
            covered=int((counts > 0).sum()),
            overlap_voxels=int((counts == 2).sum()),
            patch_voxels=int(counts.sum()),
        ),
    )
    if not identical:
        raise ValueError("Stored logits differ by partition")
    for name, parent in [("baseline", single), ("reconstructed", joined)]:
        folder = ROOT / name
        run(
            [
                bin_dir / "vesuvius.blend_and_finalize",
                parent,
                folder / "final.zarr",
                "--num_workers",
                "1",
                "--mode",
                "binary",
            ],
            name,
            folder,
        )


def finalized(path):
    a = zarr.open(str(path), mode="r")
    if not hasattr(a, "shape"):
        a = a["0"]
    if a.dtype != np.uint8 or a.shape != (1, *SHAPE):
        raise ValueError(f"Unexpected finalized volume: {a.shape}, {a.dtype}")
    return a[0]


def inspect(device, phase):
    cpu = np.load("outputs/run1/foreground.npy")
    if phase == "compare":
        only = parts(
            ROOT / (f"single-{device}" + os.getenv("P21_SUFFIX", "")) / "parts", [0]
        )
        if set(only) != {(0, 0, 0)}:
            raise ValueError("Unexpected reference coordinate")
        probability, lo, hi = from_logits(only[(0, 0, 0)])
        np.save(
            ROOT / ("reference-" + device + os.getenv("P21_SUFFIX", "") + ".npy"),
            probability,
        )
        folder = REPORT / ("cpu-villa-" + device + os.getenv("P21_SUFFIX", ""))
        compare(cpu, probability, folder)
        ulp = np.spacing(cpu)
        outside = (cpu < lo - ulp) | (cpu > hi + ulp)
        write(
            folder / "quantization.json",
            dict(
                outside_half_logit_interval=int(outside.sum()),
                uint8_mismatches=int(
                    np.count_nonzero(
                        (cpu * 255).astype("u1") != (probability * 255).astype("u1")
                    )
                ),
            ),
        )
    else:
        a, b = (
            finalized(ROOT / k / "final.zarr") for k in ("reconstructed", "baseline")
        )
        compare(a.astype("f4") / 255, b.astype("f4") / 255, REPORT / "partition")
        if not np.array_equal(a, b):
            raise ValueError("Reconstruction differs")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "phase",
        choices=[
            "prepare",
            "single",
            "compare",
            "multi",
            "worker",
            "aggregate",
            "verify",
        ],
    )
    p.add_argument("--device", choices=["cpu", "mps"], default="mps")
    p.add_argument(
        "--bin", type=Path, default=Path("/tmp/papyron-villa-p2/vesuvius/.venv/bin")
    )
    p.add_argument("--part", type=int, choices=(0, 1), default=0)
    a = p.parse_args()
    if a.phase == "prepare":
        prepare(a.device)
    elif a.phase == "aggregate":
        aggregate(a.bin, a.device)
    elif a.phase in ("compare", "verify"):
        inspect(a.device, a.phase)
    else:
        predict(a.phase, a.bin, a.device, a.part)
