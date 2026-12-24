import unittest
from pathlib import Path

import torch
from papyron.datasets.paris import cached_scan, REGION
from papyron.inference.cpu import slab_forward
from papyron.inference.recto import load_network
from functools import partial


class ModelEquivalence(unittest.TestCase):
    def test_native_vs_slab_full_model(self):
        net, _, stats = load_network(Path("models"), "cpu")
        scan, _, _ = cached_scan(REGION)
        x = torch.tensor(scan[:64, :64, :64].copy(), dtype=torch.float32)[None, None]
        x.clamp_(stats["percentile_00_5"], stats["percentile_99_5"]).sub_(
            stats["mean"]
        ).div_(stats["std"])
        torch.set_num_threads(4)
        with torch.inference_mode():
            expected = net(x)
            for layer in net.modules():
                if isinstance(layer, torch.nn.Conv3d) and layer.kernel_size != (
                    1,
                    1,
                    1,
                ):
                    layer.forward = partial(slab_forward, layer, workspace_bytes=2**20)
            actual = net(x)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1.3e-6)
