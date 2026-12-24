"""Warm an empty portable cache and measure verified acquisition per stage."""

import json, time
from papyron_core.storage import models, scan, ROOT
from papyron_core.workunits import build, validate

start = time.perf_counter()
ROOT.mkdir(exist_ok=True, mode=0o700)
metrics = dict(download_bytes=0, hits=0)
models(metrics)
metrics["model_s"] = time.perf_counter() - start
metrics["model_bytes"] = metrics["download_bytes"]
inputs = []
for i in range(2):
    step = dict(download_bytes=0, hits=0)
    t = time.perf_counter()
    scan(validate(build(i)), step)
    step["seconds"] = time.perf_counter() - t
    inputs.append(step)
metrics.update(scans=inputs, total_s=time.perf_counter() - start)
print(json.dumps(metrics, indent=2))
