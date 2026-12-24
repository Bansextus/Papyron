"""Collect timings and compare the full-precision CPU control with P2."""

from pathlib import Path
import json
import numpy as np
import torch
from papyron.diagnostics.equivalence import compare, from_logits
from scripts.p21 import parts, write, checksum

out = Path("outputs/p21")
report = Path("benchmarks/p21")
torch.set_num_threads(4)
cpu = np.load("outputs/run1/foreground.npy")
assert (
    checksum(cpu)
    == json.loads(Path("benchmarks/run1.json").read_text())["prediction_sha256"]
)
a, b = [out / ("layers-" + name) for name in ("papyron", "villa")]
write(
    report / "cpu-layers.json",
    dict(
        weight_digests_equal=json.loads((a / "weights.json").read_text())
        == json.loads((b / "weights.json").read_text()),
        max_abs_logits_64=float(
            np.max(abs(np.load(a / "logits.npy") - np.load(b / "logits.npy")))
        ),
    ),
)
control = np.load(out / "cpu-control/float32.npy")
prob = torch.from_numpy(control[None]).softmax(1)[0, 1].numpy()
compare(cpu, prob, report / "cpu-control")
stored = parts(out / "cpu-control/parts", [0])[(0, 0, 0)]
assert np.array_equal(stored, control.astype("f2"))
reference, lo, hi = from_logits(stored)
compare(cpu, reference, report / "cpu-rounded")
write(
    report / "cpu-rounded/quantization.json",
    dict(
        outside_half_logit_interval=int(
            ((cpu < lo - np.spacing(cpu)) | (cpu > hi + np.spacing(cpu))).sum()
        )
    ),
)
compare(np.load(out / "mps.npy"), cpu, report / "mps")
for folder in (out, out / "native"):
    timings = {}
    for path in sorted(folder.glob("*/timing.json")):
        value = json.loads(path.read_text())
        value["artifact_bytes"] = sum(
            f.stat().st_size
            for f in path.parent.rglob("*")
            if f.is_file() and f.name not in ("timing.json", "process.log", "work.json")
        )
        timings[path.parent.name] = value
    write(report / folder.relative_to(out) / "timings.json", timings)
