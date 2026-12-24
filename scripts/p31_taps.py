"""Instrument operator inputs only in this diagnostic process."""

from unittest.mock import patch
import json, torch
from torch.nn import functional as F
from vesuvius.models.utilities.mps_conv3d import conv3d_as_conv2d

torch.manual_seed(31)
original = F.conv2d
results = []
with torch.inference_mode():
    for n in (16, 96):
        x = torch.randn(1, 32, n, n, n)
        model = torch.nn.Conv3d(32, 8, 3, padding=1)
        cpu = model(x)
        gpu = x.to("mps")
        model.to("mps")
        for mode in ["unchanged", "input", "weight", "both"]:

            def observe(a, w, *args):
                if mode in ("input", "both"):
                    a = a.clone(memory_format=torch.contiguous_format)
                if mode in ("weight", "both"):
                    w = w.clone(memory_format=torch.contiguous_format)
                return original(a, w, *args)

            with patch.object(F, "conv2d", observe):
                y = (
                    conv3d_as_conv2d(model, gpu, 0)
                    if n == 16
                    else conv3d_as_conv2d(model, gpu)
                )
            diff = (y.cpu() - cpu).abs()
            results.append(
                dict(
                    mode=mode,
                    n=n,
                    max_abs=diff.max().item(),
                    interior=diff[:, :, 1:-1, 1:-1, 1:-1].max().item(),
                )
            )
print(json.dumps(results, indent=2))
