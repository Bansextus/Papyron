"""Package verified CPU partitions for the pinned Villa finalizer."""

import os, subprocess, time, shutil, tempfile, hashlib
from pathlib import Path
import numpy as np
import zarr
from .execution import verify
from .state import task, put
from .storage import ROOT
from .workunits import build, encode, CAMPAIGN
from papyron.inference.partitions import coverage, SHAPE, PATCH, ORIGIN


def final(path):
    a = zarr.open(str(path), mode="r")
    if a.shape != (1, *SHAPE) or a.dtype != np.uint8:
        raise ValueError("Unexpected output schema")
    x = a[0]
    if x.max() == x.min():
        raise ValueError("Empty result")
    return x


def combine(db):
    start = time.perf_counter()
    exe = shutil.which("vesuvius.blend_and_finalize", path=os.getenv("VILLA_BIN"))
    from .portable import blend, assess

    parent = ROOT / "campaigns"
    parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
        folder = Path(tmp)
        parts = folder / "parts"
        parts.mkdir()
        coords = []
        manifests = []
        for i in range(2):
            w = build(i)
            row = task(db, w["id"])
            if row["state"] != "COMPLETED":
                raise ValueError("Incomplete campaign")
            result = verify(row)
            manifests.append(result)
            coord = [a - b for a, b in zip(result["coordinates"], ORIGIN)]
            coords.append(coord)
            array = np.load(ROOT / w["id"] / "logits.npy")
            for kind, data in [
                ("coordinates", np.array([coord], dtype="i4")),
                ("logits", array[None]),
            ]:
                store = zarr.open(
                    str(parts / f"{kind}_part_{i}.zarr"),
                    mode="w",
                    shape=data.shape,
                    dtype=data.dtype,
                    chunks=data.shape,
                )
                store[:] = data
                store.attrs.update(num_parts=2, part_id=i)
                if kind == "logits":
                    store.attrs.update(
                        original_volume_shape=list(SHAPE),
                        patch_size=list(PATCH),
                        overlap=0.5,
                        tta=False,
                    )
                else:
                    store.attrs["bbox"] = {
                        axis + "_" + side: v + offset
                        for axis, v in zip("zyx", coord)
                        for side, offset in [("min", 0), ("max", 192)]
                    }
        counts = coverage(coords)
        out = folder / "final.zarr"
        arrays = [np.load(ROOT / build(i)["id"] / "logits.npy") for i in range(2)]
        if not os.getenv("VILLA_BIN"):
            store = zarr.open(
                str(out), mode="w", shape=(1, *SHAPE), dtype="u1", chunks=(1, *PATCH)
            )
            store[0] = blend(arrays)
        elif not exe:
            raise ValueError("Check VILLA_BIN")
        else:
            with (folder / "blend.log").open("w") as log:
                subprocess.run(
                    [exe, parts, out, "--num_workers", "1", "--mode", "binary"],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
        x = final(out)
        report = dict(
            campaign=CAMPAIGN,
            partitions=manifests,
            covered=int((counts > 0).sum()),
            overlap=int((counts > 1).sum()),
            sha256=hashlib.sha256(x.tobytes()).hexdigest(),
            aggregation_s=time.perf_counter() - start,
        )
        if not Path("outputs/p3/reference/final.zarr").exists():
            report["cpu"] = assess(x, arrays)
            if not report["cpu"]["final_identical"]:
                raise ValueError(
                    "Final prediction checksum mismatch. Use compare to inspect."
                )
            report["cpu"]["differing"] = 0
        for label, path in [
            ("cpu", Path("outputs/p3/reference")),
            ("metal", Path("outputs/p21/native/baseline")),
        ]:
            if (path / "final.zarr").exists():
                ref = final(path / "final.zarr")
                report[label] = dict(
                    differing=int((ref != x).sum()),
                    sha256=hashlib.sha256(ref.tobytes()).hexdigest(),
                )
                if label == "cpu":
                    raw = zarr.open(str(path / "parts/logits_part_0.zarr"), mode="r")
                    report[label]["patch_logits_identical"] = all(
                        np.array_equal(
                            raw[i], np.load(ROOT / build(i)["id"] / "logits.npy")
                        )
                        for i in range(2)
                    )
        if "cpu" in report and (
            report["cpu"]["differing"] or not report["cpu"]["patch_logits_identical"]
        ):
            raise ValueError("CPU reference mismatch, aggregate rejected")
        (folder / "report.json").write_text(encode(report))
        dest = parent / (CAMPAIGN + "-" + report["sha256"])
        if not dest.exists():
            folder.rename(dest)
        elif not np.array_equal(final(dest / "final.zarr"), x):
            raise ValueError("Damaged aggregate")
        with db:
            put(db, "campaign", report)
        return report
