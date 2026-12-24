"""Run the P2 model on Metal with operator fallback disabled by the caller."""

import json
import os
import resource
from pathlib import Path

import numpy as np
import torch
from papyron.datasets.paris import REGION, cached_scan
from papyron.inference.recto import predict

if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "0":
    raise SystemExit("Set PYTORCH_ENABLE_MPS_FALLBACK=0 before starting Python")
output = Path("outputs/p21")
report = {"backend": "mps", "fallback": False}
try:
    scan, _, _ = cached_scan(REGION)
    pred = predict(scan, Path("models"), "mps", report)
    np.save(output / "mps.npy", pred)
    report["driver_allocated_after_forward"] = torch.mps.driver_allocated_memory()
except RuntimeError as error:
    report["error"] = str(error)
finally:
    report["peak_process_rss_bytes"] = resource.getrusage(
        resource.RUSAGE_SELF
    ).ru_maxrss
    (output / "mps.json").write_text(json.dumps(report, indent=2))
