import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import zarr

from papyron.diagnostics.equivalence import compare, from_logits
from papyron.inference.cpu import bound_workspace, slab_forward
from papyron.inference.partitions import coverage, starts, unit, validate_unit
from scripts.p21 import parts


class ComparisonTests(unittest.TestCase):
    def test_softmax_and_interval(self):
        x = np.zeros((2, 3, 3, 3), np.float16)
        x[1] = 1.234
        prob, lo, hi = from_logits(x)
        self.assertTrue(np.all((lo <= prob) & (prob <= hi)))
        with self.assertRaises(ValueError):
            from_logits(x.astype("f4"))
        with tempfile.TemporaryDirectory() as d:
            metrics = compare(prob, prob, Path(d))
            self.assertEqual(metrics["all"]["differing"], 0)
            self.assertEqual(metrics["binary"]["0.5"]["iou"], 1)
            self.assertEqual(metrics["boundary"]["count"], 26)

    def test_grid_coverage(self):
        self.assertEqual(starts(288, 192, 96), [0, 96])
        self.assertEqual(starts(7, 4, 2), [0, 2, 3])
        expected = [(0, 0, 0), (2, 0, 0)]
        counts = coverage(expected, (6, 4, 4), (4, 4, 4))
        self.assertEqual((counts == 2).sum(), 32)
        for bad in [expected[:1], expected + expected[:1], [(1, 0, 0), (2, 0, 0)]]:
            with self.assertRaises(ValueError):
                coverage(bad, (6, 4, 4), (4, 4, 4))

    def test_unit_roundtrip_and_origin(self):
        manifests = [dict(scan_sha256="a", chunks={}), dict(scan_sha256="b", chunks={})]
        u = unit(1, manifests, "crop", "mps")
        self.assertEqual(u["origin_global"], [9568, 4096, 4096])
        validate_unit(json.loads(json.dumps(u)), manifests, "crop", "mps")
        for key in ["origin_global", "model_revision", "preprocessing", "crop_sha256"]:
            damaged = copy.deepcopy(u)
            damaged[key] = None
            with self.assertRaises(ValueError):
                validate_unit(damaged, manifests, "crop", "mps")

    def test_artifact_parser(self):
        with tempfile.TemporaryDirectory() as d, patch("scripts.p21.PATCH", (4, 4, 4)):
            root = Path(d)
            zarr.save(
                str(root / "coordinates_part_0.zarr"), np.array([[1, 2, 3]], dtype="i4")
            )
            zarr.save(
                str(root / "logits_part_0.zarr"), np.ones((1, 2, 4, 4, 4), dtype="f2")
            )
            self.assertEqual(set(parts(root, [0])), {(1, 2, 3)})
            with self.assertRaises(ValueError):
                parts(root, [0, 0])

    def test_slabs(self):
        torch.manual_seed(118)
        x = torch.randn(1, 4, 11, 13, 15)
        with torch.inference_mode():
            for stride in [1, 2]:
                for padding in [0, 1, 2]:
                    conv = torch.nn.Conv3d(
                        4, 6, 3, stride=stride, padding=padding, groups=2
                    )
                    norm = torch.nn.InstanceNorm3d(6)
                    ref = conv(x)
                    for budget in [1, 2 * 4 * 4 * 13 * 15 * 27, 2**30]:
                        y = slab_forward(conv, x, workspace_bytes=budget)
                        torch.testing.assert_close(y, ref)
                        torch.testing.assert_close(norm(y), norm(ref))
            dilated = torch.nn.Conv3d(4, 6, 3, dilation=2)
            ref = dilated(x)
            bound_workspace(dilated)
            self.assertNotIn("forward", dilated.__dict__)
            torch.testing.assert_close(dilated(x), ref)
