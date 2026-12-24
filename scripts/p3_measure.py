"""Measure fresh interpreter startup and canonical validation latency."""

import subprocess, sys, time, json
from pathlib import Path
from papyron_core.workunits import build, validate

w = build(0)
start = time.perf_counter()
for _ in range(100):
    validate(w)
latency = (time.perf_counter() - start) / 100
start = time.perf_counter()
subprocess.run(
    [sys.executable, "-m", "papyron", "status"], check=True, stdout=subprocess.DEVNULL
)
Path("benchmarks/p3/latency.json").write_text(
    json.dumps(
        dict(startup_s=time.perf_counter() - start, validation_mean_s=latency), indent=2
    )
)
