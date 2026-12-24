"""Small operator controls in the isolated, pinned Villa environment."""

import json
import torch
from vesuvius.models.utilities.mps_conv3d import (
    conv3d_as_conv2d,
    conv_transpose3d_by_blocks,
)

torch.manual_seed(31)
assert torch.backends.mps.is_available()
results = []
with torch.inference_mode():
    for n in (16, 33, 64):
        for channels in (4, 32):
            x = torch.randn(1, channels, n, n, n)
            for stride in (1, 2):
                layer = torch.nn.Conv3d(channels, 8, 3, stride=stride, padding=1)
                cpu = layer(x)
                layer.to("mps")
                metal = x.to("mps")
                for name, y in [
                    ("native", layer(metal)),
                    ("stacked", conv3d_as_conv2d(layer, metal, 2**30)),
                    ("taps", conv3d_as_conv2d(layer, metal, 0)),
                ]:
                    diff = (cpu - y.cpu()).abs()
                    results.append(
                        dict(
                            n=n,
                            channels=channels,
                            stride=stride,
                            op=name,
                            max_abs=diff.max().item(),
                            mean_abs=diff.mean().item(),
                        )
                    )
            layer = torch.nn.ConvTranspose3d(channels, 4, 2, stride=2)
            cpu = layer(x)
            layer.to("mps")
            for name, y in [
                ("native_transpose", layer(metal)),
                ("einsum", conv_transpose3d_by_blocks(layer, metal)),
            ]:
                diff = (cpu - y.cpu()).abs()
                results.append(
                    dict(
                        n=n,
                        channels=channels,
                        op=name,
                        max_abs=diff.max().item(),
                        mean_abs=diff.mean().item(),
                    )
                )
print(json.dumps(results, indent=2))
