"""Experimental GPU check using the pinned weights, no training or fallback."""

import json
from pathlib import Path
import torch
import numpy as np
from papyron_core.storage import models, scan, ROOT
from papyron_core.workunits import validate, build
from papyron.inference.recto import predict
from papyron.diagnostics.equivalence import compare

if not torch.cuda.is_available():
    raise SystemExit("No CUDA device exposed by this PyTorch build")
ROOT.mkdir(exist_ok=True, mode=0o700)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
report = dict(
    gpu=torch.cuda.get_device_name(),
    cuda=torch.version.cuda,
    torch=str(torch.__version__),
    hits=0,
    download_bytes=0,
)
w = validate(build(0))
x = scan(w, report)
folder = models(report)
torch.cuda.reset_peak_memory_stats()
p = predict(x, folder, "cuda", report)
report.update(peak_bytes=torch.cuda.max_memory_allocated(), work=w)
out = Path("cuda-experiment")
out.mkdir()
np.save(out / "prediction.npy", p)
(out / "report.json").write_text(json.dumps(report, indent=2))
cpu = predict(x, folder, "cpu", {})
compare(p, cpu, out)
