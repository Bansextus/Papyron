import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from papyron.datasets.paris import bounds, REGION, check_metadata
from papyron.hardware import discover
from papyron.diagnostics.report import validate, write_report
from papyron.inference.recto import predict
from papyron.cli import main


class EngineTests(unittest.TestCase):
    def test_bounds(self):
        self.assertEqual(bounds(REGION, [20000] * 3)[0], (9472, 9664))
        for bad in ("1:2", "0:191,0:192,0:192", "-1:191,0:192,0:192"):
            with self.assertRaises(ValueError):
                bounds(bad, [20000] * 3)

    def test_metadata(self):
        with self.assertRaises((ValueError, KeyError)):
            check_metadata(
                {"multiscales": [{"axes": [], "datasets": [{"path": "2"}]}]}, {}
            )

    def test_hardware(self):
        with patch("papyron.hardware.torch.cuda.is_available", return_value=False):
            info = discover()
        self.assertTrue(info["torch_cpu"])
        self.assertFalse(info["cuda"])
        self.assertGreater(info["ram_bytes"], 0)

    def test_model_integrity(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            (path / "checkpoint_final.pth").write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "checksum"):
                predict(None, path, "cpu", {})

    def test_command(self):
        with (
            patch(
                "sys.argv", ["papyron", "run", "--output", "unused", "--device", "cuda"]
            ),
            patch("papyron.cli.discover", return_value={"cuda": False}),
            patch("papyron.cli.cached_scan") as fetch,
        ):
            self.assertEqual(main(), 1)
            fetch.assert_not_called()

    def test_invalid_output(self):
        with self.assertRaises(ValueError):
            validate(np.array([float("nan")]))

    def test_report(self):
        with tempfile.TemporaryDirectory() as d:
            write_report(Path(d), {"voxels": 42})
            self.assertEqual(
                json.loads((Path(d) / "benchmark.json").read_text()), {"voxels": 42}
            )
            self.assertIn("42", (Path(d) / "benchmark.md").read_text())

    def test_reference_command(self):
        from scripts.villa_reference import command

        argv = command(Path("roi.zarr"), Path("job"), "cpu")
        self.assertEqual(argv[0], "vesuvius.predict")
        self.assertEqual(argv[argv.index("--device") + 1], "cpu")
        self.assertEqual(
            argv[argv.index("--blend_in_memory") + 1],
            str(Path("job") / "prediction.zarr"),
        )

    def test_slab_convolution_matches_native(self):
        import torch
        from papyron.inference.cpu import slab_forward

        torch.manual_seed(17)
        x = torch.rand(1, 32, 11, 96, 96)
        with torch.no_grad():
            for stride in (1, 2):
                layer = torch.nn.Conv3d(32, 4, 3, padding=1, stride=stride)
                torch.testing.assert_close(layer(x), slab_forward(layer, x))
