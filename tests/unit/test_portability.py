import tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from papyron_core.platforms import memory_available
from papyron_core.workunits import build, validate, CAT
from papyron_core.portable import REFERENCE, sha, blend
from papyron_core.execution import manifest


class Portable(unittest.TestCase):
    @patch("sys.platform", "linux")
    def test_container_memory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "memory.max").write_text("2048")
            (root / "memory.current").write_text("1024")
            self.assertEqual(memory_available(8000, root), 1024)
            (root / "memory.max").write_text("max")
            self.assertEqual(memory_available(8000, root), 8000)

    def test_package(self):
        for i in range(2):
            validate(build(i))
        if (CAT / "prediction.npz").exists():
            with np.load(CAT / "prediction.npz") as ref:
                self.assertEqual(sha(ref["prediction"]), REFERENCE)

    def test_missing_or_short_payload(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "logits.npy"
            with self.assertRaises(FileNotFoundError):
                manifest(build(0), p)
            np.save(p, np.zeros((2, 4, 4, 4), dtype="f2"))
            with self.assertRaises(ValueError):
                manifest(build(0), p)

    def test_synthetic_overlap(self):
        with (
            patch("papyron_core.portable.PATCH", (8, 8, 8)),
            patch("papyron_core.portable.SHAPE", (12, 8, 8)),
        ):
            a = np.zeros((2, 8, 8, 8), dtype="f2")
            a[1] = 2
            out = blend([a, -a])
            self.assertGreater(out[4, 4, 4], out[7, 4, 4])
            self.assertEqual(out[4, 4, 4], out[4, 4, 4].astype("u1"))
