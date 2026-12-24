"""Tests use completed Villa artifacts, including both independent partitions."""

import unittest
import numpy as np
from scripts.p21 import ROOT, parts, finalized
from papyron.inference.partitions import coverage


class OfficialArtifacts(unittest.TestCase):
    def test_partition_reproduction(self):
        reference = parts(ROOT / "multi-mps" / "parts", [0])
        split = parts(ROOT / "assembled", [0, 1])
        for patches in (reference, split):
            self.assertEqual(coverage(patches).min(), 1)
        for coord in reference:
            self.assertTrue(np.isfinite(reference[coord]).all())
            np.testing.assert_array_equal(reference[coord], split[coord])
        base = finalized(ROOT / "baseline" / "final.zarr")
        self.assertGreater(base.max(), base.min())
        np.testing.assert_array_equal(
            base, finalized(ROOT / "reconstructed" / "final.zarr")
        )

    def test_patch_repeated_in_multi(self):
        first = parts(ROOT / "single-mps" / "parts", [0])
        multi = parts(ROOT / "multi-mps" / "parts", [0])
        np.testing.assert_array_equal(first[(0, 0, 0)], multi[(0, 0, 0)])

    def test_native_partition_and_global_origins(self):
        import json
        from scripts.p21 import REPORT

        root = ROOT / "native"
        reference = parts(root / "multi-mps" / "parts", [0])
        self.assertEqual(coverage(reference).size, 10616832)
        original = parts(ROOT / "single-mps-native" / "parts", [0])
        np.testing.assert_array_equal(reference[(0,0,0)], original[(0,0,0)])
        for i in range(2):
            job = json.loads((REPORT / "native" / f"work-{i}.json").read_text())
            coord = tuple(np.subtract(job["origin_global"], job["crop_origin"]))
            worker = parts(root / f"worker-{i}" / "parts", [i])
            self.assertEqual(set(worker), {coord})
            np.testing.assert_array_equal(reference[coord], worker[coord])
        np.testing.assert_array_equal(
            finalized(root / "baseline" / "final.zarr"),
            finalized(root / "reconstructed" / "final.zarr"),
        )

    def test_float32_cpu_control(self):
        import torch

        torch.set_num_threads(4)
        logits = torch.from_numpy(np.load(ROOT / "cpu-control" / "float32.npy"))
        expected = np.load("outputs/run1/foreground.npy")
        np.testing.assert_array_equal(logits[None].softmax(1)[0, 1].numpy(), expected)
